# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TLLM_MOE_A2A_FOLD_PREPARE=1 (fence path) is bitwise the unfolded MoE all-to-all.

Two fresh 4-rank MPI pools run the same sequence of dispatch + combine rounds, one with the fold off and one with it
on (the switch is read once per process, so each pool sets it before its first op). Every received payload buffer
(full [ep, max_tokens, ...] views, incl. the sanitized expert ids) and every combine output must be torch.equal across
the two pools (received rows compared as a per-source set: the slot order is an atomicAdd ticket in both modes).
Rounds cover uneven / zero token counts, payload in and out of the workspace, the FP8 combine (prepare
kernel with payload work but no flag bump) and CUDA-graph replay. A profiled round checks the launches: fold on = no
prepare-dispatch / prepare-combine / sanitize kernels; fold off = all three present.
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
FP4_BYTES = 4096  # NVFP4 hidden 8192
SF_BYTES = 512
OUT_HIDDEN = 8192  # BF16 combine payload, as on the hybrid
INVALID = -1
# (tokens per rank, payload in workspace, FP8 combine)
ROUNDS = (
    ((4, 4, 4, 4), True, False),
    ((1, 3, 0, 2), True, False),
    ((0, 0, 0, 0), True, False),
    ((64, 17, 33, 5), False, False),
    ((8, 0, 8, 0), True, True),
    ((16, 16, 16, 16), True, False),
    ((2, 64, 1, 0), False, False),
    ((32, 32, 32, 32), True, False),
)
GRAPH_TOKENS = 8
GRAPH_REPLAYS = 3


def _inputs(rank, seed, n, device="cuda"):
    g = torch.Generator(device="cpu").manual_seed(1000 * seed + rank)
    experts = torch.rand(n, NUM_EXPERTS, generator=g).argsort(dim=1)[:, :TOP_K].to(torch.int32)
    p0 = torch.randint(0, 256, (n, FP4_BYTES), generator=g, dtype=torch.uint8)
    p1 = torch.randint(0, 256, (n, SF_BYTES), generator=g, dtype=torch.uint8)
    p3 = torch.rand(n, TOP_K, generator=g, dtype=torch.float32)
    return [t.to(device) for t in (experts, p0, p1, p3)]


def _fake_moe(recv, rank):
    """Deterministic per-rank function of the received rows (BF16 [ep, max_tokens, OUT_HIDDEN])."""
    hs = recv[0].to(torch.bfloat16)
    out = torch.cat([hs, hs.flip(-1)], dim=-1) * recv[3][..., :1].to(torch.bfloat16)
    return out + (rank + 1)


def _round(a2a, rank, experts, payload, n_all, in_ws, fp8):
    rt = max(max(n_all), 1)
    recv = a2a.dispatch(experts, payload, rt, invalid_token_expert_id=INVALID, expert_id_payload_index=1)
    # payload order: p0, experts, p1, p3 -> recv[1] = sanitized expert ids
    snap = [r.clone() for r in recv]
    moe = _fake_moe([recv[0], recv[1], recv[2], recv[3]], rank)
    if in_ws:
        ws = a2a.get_combine_payload_tensor_in_workspace(rt, OUT_HIDDEN, torch.bfloat16)
        ws.copy_(moe.view(-1, OUT_HIDDEN))
        out = a2a.combine(ws.view(WORLD, rt, OUT_HIDDEN), rt, payload_in_workspace=True,
                          use_low_precision_combine=fp8)
    else:
        out = a2a.combine(moe, rt, use_low_precision_combine=fp8)
    return snap, out


def run_rank(world, fold):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        # Read once per process by the C++ op (and per call by the Python wrapper): set before the first op.
        os.environ["TLLM_MOE_A2A_FOLD_PREPARE"] = "1" if fold else "0"
        os.environ.setdefault("TRTLLM_ENABLE_PDL", "1")
        from tensorrt_llm._torch.moe.fused_moe.communication.moe_alltoall import MoeAlltoAll
        from tensorrt_llm.mapping import Mapping

        mapping = Mapping(rank=rank, tp_size=world, moe_ep_size=world, world_size=world)
        a2a = MoeAlltoAll(mapping=mapping, max_num_tokens=MAX_TOKENS, top_k=TOP_K, num_slots=NUM_EXPERTS,
                          workspace_size_per_rank=512 * 1024 * 1024)
        assert not a2a.can_use_cft_counted_writes or not a2a.use_cft_for_dispatch(MAX_TOKENS), \
            "this test covers the fence path only"
        res = []
        for i, (n_all, in_ws, fp8) in enumerate(ROUNDS):
            experts, p0, p1, p3 = _inputs(rank, i, n_all[rank])
            snap, out = _round(a2a, rank, experts, [p0, experts, p1, p3], n_all, in_ws, fp8)
            torch.cuda.synchronize()
            res.append(("round", i, [s.cpu() for s in snap], out.cpu()))

        # Profiled round: which a2a kernels launch.
        n_all = (4, 4, 4, 4)
        experts, p0, p1, p3 = _inputs(rank, 99, 4)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            snap, out = _round(a2a, rank, experts, [p0, experts, p1, p3], n_all, True, False)
            torch.cuda.synchronize()
        names = sorted({e.name for e in prof.events() if "moeA2A" in e.name})
        res.append(("prof", 99, [s.cpu() for s in snap], out.cpu()))

        # CUDA graph: capture one round, replay with new inputs.
        n_all = (GRAPH_TOKENS,) * world
        experts, p0, p1, p3 = _inputs(rank, 200, GRAPH_TOKENS)
        static = [p0, experts, p1, p3]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _round(a2a, rank, experts, static, n_all, True, False)  # warm
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_snap, g_out = _round(a2a, rank, experts, static, n_all, True, False)
        for r in range(GRAPH_REPLAYS):
            e2, q0, q1, q3 = _inputs(rank, 300 + r, GRAPH_TOKENS)
            for dst, src in zip(static, (q0, e2, q1, q3)):
                dst.copy_(src)
            graph.replay()
            torch.cuda.synchronize()
            res.append(("graph", r, [x.cpu() for x in g_snap], g_out.cpu()))
        del graph
        torch.cuda.synchronize()
        return {"rank": rank, "fold": fold, "names": names, "res": res}
    except Exception as exc:
        traceback.print_exc()
        raise RuntimeError(f"rank {rank}: {exc!r}\n{traceback.format_exc()}") from None


def _seed(kind, i):
    return i if kind == "round" else (99 if kind == "prof" else 300 + i)


def _expected_recv(dst, kind, i, n_all):
    """Ground truth: per source rank, how many of its tokens have at least one expert on rank dst."""
    per = NUM_EXPERTS // WORLD
    out = []
    for src in range(WORLD):
        if n_all[src] == 0:
            out.append(0)
            continue
        experts = _inputs(src, _seed(kind, i), n_all[src], device="cpu")[0]
        out.append(int(((experts // per) == dst).any(dim=1).sum()))
    return out


def _counts(kind, i):
    if kind == "round":
        return ROUNDS[i][0]
    return (4,) * WORLD if kind == "prof" else (GRAPH_TOKENS,) * WORLD


def _canon(snap, n_all):
    """Per source rank, the valid received rows (all payloads' bytes side by side) in sorted order.

    The slot a token lands in on the receiver is an atomicAdd ticket (send_counters), i.e. run-to-run order is not
    fixed in either mode; the set of rows (and every combine output, compared exactly) is.
    """
    out = []
    for src in range(WORLD):
        n = int(n_all[src])
        if n == 0:
            out.append(torch.empty(0, dtype=torch.uint8))
            continue
        rows = torch.cat([t[src, :n].contiguous().view(torch.uint8).reshape(n, -1) for t in snap], dim=1)
        keys = [bytes(r.tolist()) for r in rows]
        order = sorted(range(n), key=lambda k: keys[k])
        out.append(rows[order])
    return out


def _pool(fold):
    with MPIPoolExecutor(max_workers=WORLD) as ex:
        return sorted(ex.map(run_rank, [WORLD] * WORLD, [fold] * WORLD), key=lambda o: o["rank"])


@pytest.mark.skipif(torch.cuda.device_count() < WORLD, reason=f"needs {WORLD} GPUs")
def test_fold_prepare_is_bitwise_the_unfolded_a2a():
    ref = _pool(False)
    fold = _pool(True)
    checked = 0
    for r_ref, r_fold in zip(ref, fold):
        rank = r_ref["rank"]
        assert len(r_ref["res"]) == len(r_fold["res"]) == len(ROUNDS) + 1 + GRAPH_REPLAYS
        for (kind, i, snap_a, out_a), (kind_b, i_b, snap_b, out_b) in zip(r_ref["res"], r_fold["res"]):
            assert (kind, i) == (kind_b, i_b)
            n_all = _counts(kind, i)
            recv = _expected_recv(rank, kind, i, n_all)
            for snap in (snap_a, snap_b):
                for src in range(WORLD):
                    # rows [0, recv) carry real expert ids, rows past it are sanitized (both pools)
                    assert (snap[1][src, :recv[src]] >= 0).all(), (rank, kind, i, src, recv)
                    assert (snap[1][src, recv[src]:] == INVALID).all(), (rank, kind, i, src, recv)
            ca, cb = _canon(snap_a, recv), _canon(snap_b, recv)
            for src in range(WORLD):
                assert torch.equal(ca[src], cb[src]), f"rank {rank} {kind} {i}: rows from rank {src} differ"
            assert torch.equal(out_a, out_b), f"rank {rank} {kind} {i}: combine output differs"
            checked += 1
        names_ref, names_fold = set(r_ref["names"]), set(r_fold["names"])
        for k in ("moeA2APrepareDispatchKernel", "moeA2APrepareCombineKernel", "moeA2ASanitizeExpertIdsKernel"):
            assert any(k in n for n in names_ref), (rank, k, names_ref)
            assert not any(k in n for n in names_fold), (rank, k, names_fold)
        assert any("moeA2ADispatchKernel" in n for n in names_fold) and any(
            "moeA2ACombineKernel" in n for n in names_fold), names_fold
    assert checked == WORLD * (len(ROUNDS) + 1 + GRAPH_REPLAYS)
