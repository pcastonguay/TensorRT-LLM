# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TLLM_MOE_A2A_COMBINE_EAGER_PULL / TLLM_MOE_A2A_COMBINE_EARLY_TRIGGER (fence combine) are bitwise the standard one.

Four fresh 4-rank MPI pools (switches are read once per process) run the same dispatch + combine rounds with the
switches (off, off), (eager, off), (off, early), (eager, early), fold-prepare on and combine block 512 as on the GB300
hybrid. Every combine output must be torch.equal to the reference pool's. Rounds cover uneven / zero token counts,
payload in and out of the workspace, 1 / 2 / 3 vector passes (hidden 2048 / 8192 / 12288 BF16) and a refused shape
(hidden 20480 = 5 passes -> standard kernel), and a skewed rank (torch.cuda._sleep before its combine, so the other
ranks' eager blocks pull from the ready peers while waiting for the late one), plus CUDA-graph replay with the skew
captured. A profiled round checks which combine kernel ran.
"""
import os
import pickle
import sys
import traceback

import cloudpickle
import pytest
import torch
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor

import tensorrt_llm

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

pytestmark = pytest.mark.threadleak(enabled=False)

WORLD = 4
TOP_K = 8
NUM_EXPERTS = 256
MAX_TOKENS = 64
FP4_BYTES = 4096
SF_BYTES = 512
INVALID = -1
SLEEP = 3_000_000  # cycles (~1.5 ms): the late rank
# (tokens per rank, payload in workspace, combine hidden, late rank or None)
ROUNDS = (
    ((4, 4, 4, 4), True, 8192, None),
    ((16, 16, 16, 16), True, 8192, 2),
    ((1, 3, 0, 2), True, 8192, 0),
    ((0, 0, 0, 0), True, 8192, None),
    ((64, 17, 33, 5), False, 8192, 3),
    ((8, 8, 8, 8), True, 2048, 1),
    ((8, 0, 8, 8), True, 12288, 1),
    ((8, 8, 8, 8), True, 20480, 2),
    ((32, 32, 32, 32), True, 8192, 0),
    ((64, 64, 64, 64), True, 8192, 1),
)
GRAPH_TOKENS = 16
GRAPH_REPLAYS = 3
POOLS = ((False, False), (True, False), (False, True), (True, True))


def _inputs(rank, seed, n, device="cuda"):
    g = torch.Generator(device="cpu").manual_seed(1000 * seed + rank)
    experts = torch.rand(n, NUM_EXPERTS, generator=g).argsort(dim=1)[:, :TOP_K].to(torch.int32)
    p0 = torch.randint(0, 256, (n, FP4_BYTES), generator=g, dtype=torch.uint8)
    p1 = torch.randint(0, 256, (n, SF_BYTES), generator=g, dtype=torch.uint8)
    p3 = torch.rand(n, TOP_K, generator=g, dtype=torch.float32)
    return [t.to(device) for t in (experts, p0, p1, p3)]


def _fake_moe(recv, rank, hidden):
    """Deterministic per-rank BF16 [ep, max_tokens, hidden] function of the received rows (non-trivial values)."""
    hs = recv[0].to(torch.bfloat16) - 127.0
    reps = (hidden + hs.shape[-1] - 1) // hs.shape[-1]
    out = hs.repeat(1, 1, reps)[..., :hidden] * recv[3][..., :1].to(torch.bfloat16)
    return out * (0.01 * (rank + 1)) + (rank + 1)


def _round(a2a, rank, experts, payload, n_all, in_ws, hidden, late):
    rt = max(max(n_all), 1)
    recv = a2a.dispatch(experts, payload, rt, invalid_token_expert_id=INVALID, expert_id_payload_index=1)
    moe = _fake_moe([recv[0], recv[1], recv[2], recv[3]], rank, hidden)
    if late is not None and rank == late:
        torch.cuda._sleep(SLEEP)
    if in_ws:
        ws = a2a.get_combine_payload_tensor_in_workspace(rt, hidden, torch.bfloat16)
        ws.copy_(moe.view(-1, hidden))
        out = a2a.combine(ws.view(WORLD, rt, hidden), rt, payload_in_workspace=True)
    else:
        out = a2a.combine(moe, rt)
    return out


def run_rank(world, eager, early):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        # Read once per process by the C++ op: set before the first op.
        os.environ["TLLM_MOE_A2A_COMBINE_EAGER_PULL"] = "1" if eager else "0"
        os.environ["TLLM_MOE_A2A_COMBINE_EARLY_TRIGGER"] = "1" if early else "0"
        os.environ["TLLM_MOE_A2A_FOLD_PREPARE"] = "1"
        os.environ["TLLM_MOE_A2A_COMBINE_BLOCK_SIZE"] = "512"
        os.environ.setdefault("TRTLLM_ENABLE_PDL", "1")
        from tensorrt_llm._torch.moe.fused_moe.communication.moe_alltoall import MoeAlltoAll
        from tensorrt_llm.mapping import Mapping

        mapping = Mapping(rank=rank, tp_size=world, moe_ep_size=world, world_size=world)
        a2a = MoeAlltoAll(mapping=mapping, max_num_tokens=MAX_TOKENS, top_k=TOP_K, num_slots=NUM_EXPERTS,
                          workspace_size_per_rank=512 * 1024 * 1024)
        assert not a2a.can_use_cft_counted_writes or not a2a.use_cft_for_dispatch(MAX_TOKENS), \
            "this test covers the fence path only"
        res = []
        for i, (n_all, in_ws, hidden, late) in enumerate(ROUNDS):
            experts, p0, p1, p3 = _inputs(rank, i, n_all[rank])
            out = _round(a2a, rank, experts, [p0, experts, p1, p3], n_all, in_ws, hidden, late)
            torch.cuda.synchronize()
            res.append(("round", i, out.cpu()))

        # Profiled rounds: which combine kernel launches (eligible 8192 and refused 20480).
        names = {}
        for hidden in (8192, 20480):
            n_all = (4, 4, 4, 4)
            experts, p0, p1, p3 = _inputs(rank, 99, 4)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                out = _round(a2a, rank, experts, [p0, experts, p1, p3], n_all, True, hidden, None)
                torch.cuda.synchronize()
            names[hidden] = sorted({e.name for e in prof.events() if "moeA2A" in e.name})
            res.append(("prof", hidden, out.cpu()))

        # CUDA graph: capture one skewed round, replay with new inputs.
        n_all = (GRAPH_TOKENS,) * world
        experts, p0, p1, p3 = _inputs(rank, 200, GRAPH_TOKENS)
        static = [p0, experts, p1, p3]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _round(a2a, rank, experts, static, n_all, True, 8192, 1)  # warm
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out = _round(a2a, rank, experts, static, n_all, True, 8192, 1)
        for r in range(GRAPH_REPLAYS):
            e2, q0, q1, q3 = _inputs(rank, 300 + r, GRAPH_TOKENS)
            for dst, src in zip(static, (q0, e2, q1, q3)):
                dst.copy_(src)
            graph.replay()
            torch.cuda.synchronize()
            res.append(("graph", r, g_out.cpu()))
        del graph
        torch.cuda.synchronize()
        return {"rank": rank, "eager": eager, "early": early, "names": names, "res": res}
    except Exception as exc:
        traceback.print_exc()
        raise RuntimeError(f"rank {rank}: {exc!r}\n{traceback.format_exc()}") from None


def _pool(eager, early):
    with MPIPoolExecutor(max_workers=WORLD) as ex:
        return sorted(ex.map(run_rank, [WORLD] * WORLD, [eager] * WORLD, [early] * WORLD), key=lambda o: o["rank"])


@pytest.mark.skipif(torch.cuda.device_count() < WORLD, reason=f"needs {WORLD} GPUs")
def test_combine_eager_pull_and_early_trigger_are_bitwise():
    pools = {cfg: _pool(*cfg) for cfg in POOLS}
    ref = pools[(False, False)]
    n_res = len(ROUNDS) + 2 + GRAPH_REPLAYS
    checked = 0
    for cfg, runs in pools.items():
        for r_ref, r in zip(ref, runs):
            rank = r_ref["rank"]
            assert len(r_ref["res"]) == len(r["res"]) == n_res
            for (kind, i, out_a), (kind_b, i_b, out_b) in zip(r_ref["res"], r["res"]):
                assert (kind, i) == (kind_b, i_b)
                assert torch.isfinite(out_a.float()).all(), (rank, kind, i)
                assert torch.equal(out_a, out_b), f"{cfg} rank {rank} {kind} {i}: combine output differs"
                checked += 1
            eager = cfg[0]
            n8, n20 = r["names"][8192], r["names"][20480]
            assert any("moeA2ACombineEagerKernel" in n for n in n8) == eager, (cfg, rank, n8)
            assert not any("moeA2ACombineEagerKernel" in n for n in n20), (cfg, rank, n20)
            assert any("moeA2ACombineKernel" in n for n in n20), (cfg, rank, n20)
            if not eager:
                assert any("moeA2ACombineKernel" in n for n in n8), (cfg, rank, n8)
        # the reference output must not be trivially zero
        assert any(o.abs().sum() > 0 for _, _, o in ref[0]["res"])
    assert checked == len(POOLS) * WORLD * n_res
