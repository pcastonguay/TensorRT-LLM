# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attention-DP groups (``TRTLLM_ADPTP_ATTN_TP``): the GPU-only pieces, on one 4-GPU node (MPI, 4 ranks).

The CPU tests (tests/unittest/_torch/executor/test_adptp_*.py) cover the geometry and the control flow with stubbed
collectives. These run the real NCCL collectives over a group (t = 2: two groups of 2 ranks, so a group boundary
falls inside the node; t = 4: one group), eagerly and inside a captured CUDA graph:

* the group all-gather that gives every rank of a group its leader's drafts (``DFlashWorker._group_leader_copy``,
  the same ``allgather`` over the same plain-TP group mapping as the MoE row-slice gather);
* the attention output projection (a ROW-parallel ``Linear`` over the group mapping, as ``Attention`` builds
  ``o_proj``; the drafter backbone uses the same module): every rank of a group gets the full product.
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
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

pytestmark = pytest.mark.threadleak(enabled=False)

WORLD = 4


def run_single_rank(world, func, *args):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        func(world, rank, *args)
    except Exception:
        traceback.print_exc()
        raise
    return True


def _group_mapping(world, rank, t):
    from tensorrt_llm._torch.models.modeling_musespark_open import adp_group_mapping

    adp = Mapping(world_size=world, tp_size=world, moe_ep_size=world, rank=rank, gpus_per_node=4,
                  enable_attention_dp=True)
    return adp_group_mapping(adp, t)


def _rank_inputs(rank, gens=5, K=7, top_k=4):
    g = torch.Generator(device="cuda").manual_seed(100 + rank)
    return (torch.randint(0, 200000, (gens, K), dtype=torch.int32, device="cuda", generator=g),
            torch.rand(gens, K, top_k, device="cuda", generator=g),
            torch.randint(0, 200000, (gens, K, top_k), device="cuda", generator=g))


@torch.inference_mode()
def run_leader_copy(world, rank, t):
    os.environ["TRTLLM_ADPTP_ATTN_TP"] = str(t)
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    w = DFlashWorker.__new__(DFlashWorker)
    torch.nn.Module.__init__(w)
    w._adp_group_mapping = _group_mapping(world, rank, t)
    leader = rank // t * t
    mine, lead = _rank_inputs(rank), _rank_inputs(leader)

    out = w._group_leader_copy(*mine)
    for got, want in zip(out, lead):
        assert torch.equal(got, want), f"rank {rank}: eager copy is not the leader's ({leader})"

    # CUDA graph: capture, then change the inputs in place and replay.
    static = [x.clone() for x in mine]
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            w._group_leader_copy(*static)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = w._group_leader_copy(*static)
    for x in static:
        x.add_(1)
    graph.replay()
    torch.cuda.synchronize()
    for got, want in zip(captured, lead):
        assert torch.equal(got, want + 1), f"rank {rank}: replayed copy is not the leader's ({leader})"


@torch.inference_mode()
def run_group_o_proj(world, rank, t):
    os.environ["TRTLLM_ADPTP_ATTN_TP"] = str(t)
    from tensorrt_llm._torch.modules.linear import Linear, TensorParallelMode
    from tensorrt_llm.functional import AllReduceStrategy

    mapping_o = _group_mapping(world, rank, t)
    group = rank // t
    q_size, hidden, rows = 64 * 64, 1024, 24  # drafter: 64 heads x 64
    g = torch.Generator(device="cuda").manual_seed(7 + group)  # the group's rows: the same on its ranks
    x_full = torch.randn(rows, q_size, device="cuda", generator=g, dtype=torch.bfloat16)
    w_full = torch.randn(hidden, q_size, device="cuda", generator=torch.Generator(device="cuda").manual_seed(3),
                         dtype=torch.bfloat16) / 64
    shard = q_size // t
    cols = slice(mapping_o.tp_rank * shard, (mapping_o.tp_rank + 1) * shard)
    o_proj = Linear(q_size, hidden, bias=False, dtype=torch.bfloat16, mapping=mapping_o,
                    tensor_parallel_mode=TensorParallelMode.ROW, reduce_output=True,
                    allreduce_strategy=AllReduceStrategy.NCCL).cuda()
    o_proj.weight.data.copy_(w_full[:, cols])
    want = (x_full.float() @ w_full.float().t())
    x = x_full[:, cols].contiguous()

    out = o_proj(x)
    torch.testing.assert_close(out.float(), want, rtol=2e-2, atol=2e-2)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            o_proj(x)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = o_proj(x)
    x.mul_(2)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured.float(), 2 * want, rtol=2e-2, atol=4e-2)


def _run(func, t):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"need {WORLD} GPUs, have {torch.cuda.device_count()}")
    with MPIPoolExecutor(max_workers=WORLD) as ex:
        for r in ex.map(run_single_rank, *zip(*[(WORLD, func, t)] * WORLD)):
            assert r is True


@pytest.mark.parametrize("t", [2, 4], ids=lambda t: f"t{t}")
def test_group_leader_copy(t):
    _run(run_leader_copy, t)


@pytest.mark.parametrize("t", [2, 4], ids=lambda t: f"t{t}")
def test_group_o_proj_allreduce(t):
    _run(run_group_o_proj, t)
