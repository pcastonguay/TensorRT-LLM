# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""In-dispatch NVFP4 quantization (moe_a2a_dispatch(..., fp4_global_scale=s)) is bitwise
fp4_quantize(x, s, 16, False, False) followed by the plain dispatch of [fp4, sf, ...].

One 4-rank MPI pool; every round runs both paths back to back on the same workspace and compares, per source rank,
the set of received rows (all payload bytes side by side; the receive slot is an atomicAdd ticket, so row order is not
fixed) over the ground-truth receive count. Rounds cover uneven / zero token counts, 64 tokens, all-zero rows, huge
and tiny magnitudes (saturating / subnormal SFs) and two global scales.
"""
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
COLS = 8192
ROUNDS = (  # tokens per rank, global scale, magnitude mode
    ((4, 4, 4, 4), 1.0, "normal"),
    ((1, 3, 0, 2), 37.5, "normal"),
    ((64, 17, 33, 5), 448.0 * 6 / 12.0, "mixed"),
    ((0, 0, 0, 0), 1.0, "normal"),
    ((16, 0, 16, 8), 0.0123, "mixed"),
    ((32, 32, 32, 32), 448.0 * 6 / 3.0, "normal"),
)


def _inputs(rank, seed, n, mode, device="cuda"):
    g = torch.Generator(device="cpu").manual_seed(7000 * seed + rank)
    experts = torch.rand(n, NUM_EXPERTS, generator=g).argsort(dim=1)[:, :TOP_K].to(torch.int32)
    x = torch.randn(n, COLS, generator=g)
    if mode == "mixed" and n:
        x[0] = 0.0
        if n > 1:
            x[1] *= 1e4
        if n > 2:
            x[2] *= 1e-6
        x[:, ::97] = 0.0
    fs = torch.rand(n, TOP_K, generator=g, dtype=torch.float32)
    return experts.to(device), x.to(torch.bfloat16).to(device), fs.to(device)


def run_rank(world):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        from tensorrt_llm._torch.moe.fused_moe.communication.moe_alltoall import MoeAlltoAll
        from tensorrt_llm.mapping import Mapping

        mapping = Mapping(rank=rank, tp_size=world, moe_ep_size=world, world_size=world)
        a2a = MoeAlltoAll(mapping=mapping, max_num_tokens=MAX_TOKENS, top_k=TOP_K, num_slots=NUM_EXPERTS,
                          workspace_size_per_rank=512 * 1024 * 1024)

        # getattr: an attribute chain through torch's "ops" in a function cloudpickle ships makes it try to pickle
        # the _Ops object registered in sys.modules
        trtllm_ops = getattr(getattr(torch, "ops"), "trtllm")

        def op(experts, payloads, rt, scale):
            recv, _, _ = trtllm_ops.moe_a2a_dispatch(experts, payloads, a2a.workspace, a2a.metainfo, rt,
                                                           rank, world, TOP_K, NUM_EXPERTS, None, False, None, None,
                                                           False, None, scale)
            snap = [r.clone() for r in recv]
            torch.cuda.synchronize()
            # No combine follows these dispatch-only rounds, so nothing else stops a fast peer's next dispatch from
            # writing this rank's receive buffers before the snapshot is taken.
            tensorrt_llm.mpi_barrier()
            return snap

        res = []
        for i, (n_all, s, mode) in enumerate(ROUNDS):
            n = n_all[rank]
            rt = max(max(n_all), 1)
            experts, x, fs = _inputs(rank, i, n, mode)
            scale = torch.tensor([s], dtype=torch.float32, device="cuda")
            if n:
                fp4, sf = trtllm_ops.fp4_quantize(x, scale, 16, False, False)
                sf = sf.view(n, -1)
            else:
                fp4 = torch.empty(0, COLS // 2, dtype=torch.uint8, device="cuda")
                sf = torch.empty(0, COLS // 16, dtype=torch.uint8, device="cuda")
            ref = op(experts, [fp4, sf, experts, fs], rt, None)
            torch.cuda.synchronize()
            got = op(experts, [x, experts, fs], rt, scale)
            torch.cuda.synchronize()
            assert [t.dtype for t in got] == [t.dtype for t in ref], ([t.dtype for t in got], [t.dtype for t in ref])
            assert [t.shape for t in got] == [t.shape for t in ref]
            res.append((i, [t.cpu() for t in ref], [t.cpu() for t in got]))
        return {"rank": rank, "res": res}
    except Exception as exc:
        traceback.print_exc()
        raise RuntimeError(f"rank {rank}: {exc!r}\n{traceback.format_exc()}") from None


def _recv_counts(dst, i):
    per = NUM_EXPERTS // WORLD
    n_all, _, mode = ROUNDS[i]
    out = []
    for src in range(WORLD):
        if n_all[src] == 0:
            out.append(0)
            continue
        experts = _inputs(src, i, n_all[src], mode, device="cpu")[0]
        out.append(int(((experts // per) == dst).any(dim=1).sum()))
    return out


def _rowset(snap, src, n):
    if n == 0:
        return torch.empty(0, dtype=torch.uint8)
    rows = torch.cat([t[src, :n].contiguous().view(torch.uint8).reshape(n, -1) for t in snap], dim=1)
    keys = [bytes(r.tolist()) for r in rows]
    return rows[sorted(range(n), key=lambda k: keys[k])]


@pytest.mark.skipif(torch.cuda.device_count() < WORLD, reason=f"needs {WORLD} GPUs")
def test_in_dispatch_quant_is_bitwise_fp4_quantize_then_dispatch():
    with MPIPoolExecutor(max_workers=WORLD) as ex:
        out = sorted(ex.map(run_rank, [WORLD] * WORLD), key=lambda o: o["rank"])
    checked = 0
    for o in out:
        rank = o["rank"]
        for i, ref, got in o["res"]:
            recv = _recv_counts(rank, i)
            for src in range(WORLD):
                a, b = _rowset(ref, src, recv[src]), _rowset(got, src, recv[src])
                assert torch.equal(a, b), f"rank {rank} round {i}: rows from rank {src} differ"
                checked += recv[src]
    assert checked > 0
