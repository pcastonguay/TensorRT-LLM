# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MSO hybrid target S1 on one 4-GPU GB300 or sm107 node (MPI, 4 ranks = one attention-DP group of 4, real transports).

* S1d row-slice unpool boundary (``hyb/unpool_rows.py``): every rank publishes its ``rows / 4`` slice of a branch into
  the row-slice transport, then every rank runs the boundary for all rows. Claimed and checked BITWISE
  (``torch.equal``) against the built-in cluster boundary kernel (``musespark_open_boundary``) on the gathered branch
  at the same geometry, for 4..1024 rows, both norm orderings, with and without the gain, eager and inside CUDA graphs
  (a cycle of layers on the 0/1/../2 buffer sequence, replays with changed inputs and per-rank delays); the transport
  is all sentinels again afterwards and the poll guard never fired. Against the built-in Triton join (above 32 rows)
  the difference is reported (reduction order of the two variance sums) and bounded.
* F4: after ``group_view.prime_workspace_comm`` every workspace on the group view (8-row hop, both multi-request hop
  capacities, the row-slice transport) builds without any ``Split`` of the world communicator.
* S1b: the multi-request hop's 1024-row transport built at load: calls of 520 and 1024 rows on it, and of 64 / 512 rows
  on the served one, are BITWISE the built-in pair's arithmetic (FP32 rank-order sum of the partials rounded to BF16,
  then the built-in cluster boundary at the 4-CTA split).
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
HIDDEN = 8192
HYB = "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb"
TEP = "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep"
ROWS = (4, 8, 12, 16, 32, 64, 256, 512, 1024)
#: The GPUs the hybrid target serves (``engagement.HYB_SMS``; review V5).
SERVED_SMS = ((10, 3), (10, 7))


def run_single_rank(world, func, *args):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        return func(world, rank, *args)
    except Exception as exc:
        traceback.print_exc()
        # Re-raised as plain text: an exception holding an unpicklable object cannot travel back to the parent.
        raise RuntimeError(f"rank {rank}: {exc!r}\n{traceback.format_exc()}") from None


def _view(world, rank):
    import importlib

    os.environ["TRTLLM_ADPTP_ATTN_TP"] = "4"
    group_view = importlib.import_module(f"{HYB}.group_view")
    adp = Mapping(world_size=world, tp_size=world, moe_ep_size=world, rank=rank, gpus_per_node=4,
                  enable_attention_dp=True)
    view = group_view.group_mapping(adp)
    group_view.prime_workspace_comm(view)
    return group_view, view


def _inputs(rows, seed, device, has_gain=True):
    """Deterministic inputs every rank builds alike (the full branch, residual, coefficients, weights)."""
    g = torch.Generator().manual_seed(seed)
    branch = (torch.randn(rows, HIDDEN, generator=g) * 2).to(torch.bfloat16)
    residual = torch.randn(rows, HIDDEN, generator=g) * 4
    gain = (torch.rand(HIDDEN, generator=g) + 0.5).to(torch.bfloat16) if has_gain else None
    alpha = torch.rand(HIDDEN, generator=g) + 0.25
    beta = torch.rand(HIDDEN, generator=g) + 0.25
    weight = (torch.randn(HIDDEN, generator=g) * 0.1).to(torch.bfloat16)
    move = lambda t: None if t is None else t.to(device).contiguous()  # noqa: E731
    return tuple(move(t) for t in (branch, residual, gain, alpha, beta, weight))


def _builtin_cluster(branch, residual, gain, alpha, beta, weight, post_eps, pre_eps, norm_fp32):
    """The built-in cluster boundary kernel at its geometry for ``rows`` (any row count; the built-in join itself
    dispatches it only up to 32 rows)."""
    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass import Float32
    from cutlass.cute.runtime import make_ptr

    from tensorrt_llm._torch.models import musespark_open_boundary as boundary

    rows = residual.shape[0]
    gain_arg = weight if gain is None else gain
    updated, normalized = torch.empty_like(residual), torch.empty_like(branch)
    compiled = boundary._compile_boundary(rows, gain is not None, post_eps, pre_eps, residual.device.index, norm_fp32)
    dtypes = (cutlass.BFloat16, Float32, cutlass.BFloat16, Float32, Float32, cutlass.BFloat16, Float32,
              cutlass.BFloat16)
    args = (branch, residual, gain_arg, alpha, beta, weight, updated, normalized)
    stream = cuda.CUstream(torch.cuda.current_stream(residual.device).cuda_stream)
    compiled(*[make_ptr(dtype, t.data_ptr()) for dtype, t in zip(dtypes, args)], stream)
    return updated, normalized


def _triton_join(branch, residual, gain, alpha, beta, weight, post_eps, pre_eps, norm_fp32):
    """The built-in join's Triton kernel (what the built-in path runs above 32 rows)."""
    import triton

    from tensorrt_llm._torch.models import modeling_musespark_open as mso

    updated, next_input = torch.empty_like(residual), torch.empty_like(branch)
    mso._gated_residual_after_rmsnorm_kernel[(residual.shape[0],)](
        updated, residual, branch, gain if gain is not None else alpha, alpha, beta, post_eps, next_input, weight,
        pre_eps, HIDDEN=HIDDEN, BLOCK_H=triton.next_power_of_2(HIDDEN), HAS_GAIN=gain is not None,
        FUSE_NEXT_NORM=True, NORM_FP32_RESIDUAL=norm_fp32, num_warps=mso._RESIDUAL_NUM_WARPS)
    return updated, next_input


def run_rows_boundary_eager(world, rank):
    import importlib

    rows_mod = importlib.import_module(f"{HYB}.unpool_rows")
    _, view = _view(world, rank)
    device = torch.device("cuda", rank)
    ws = rows_mod.RowSliceUnpoolWorkspace(view, max_rows=1024)
    post_eps, pre_eps = 1e-6, 1e-5
    checked, triton_diff = 0, {}
    buffer = 0
    for has_gain in (True, False):
        for norm_fp32 in (False, True):
            for rows in ROWS:
                branch, residual, gain, alpha, beta, weight = _inputs(rows, 1000 + rows, device, has_gain)
                width = rows // WORLD
                rows_mod.publish_copy(ws.slot(buffer, rows), branch[rank * width:(rank + 1) * width])
                got = rows_mod.row_slice_boundary(ws, buffer, residual, gain, alpha, beta, weight, post_eps, pre_eps,
                                                  norm_fp32)
                want = _builtin_cluster(branch, residual, gain, alpha, beta, weight, post_eps, pre_eps, norm_fp32)
                torch.cuda.synchronize()
                assert torch.equal(got[0], want[0]), (rows, has_gain, norm_fp32, "updated")
                assert torch.equal(got[1], want[1]), (rows, has_gain, norm_fp32, "next_input")
                if rows > 32:
                    tri = _triton_join(branch, residual, gain, alpha, beta, weight, post_eps, pre_eps, norm_fp32)
                    torch.cuda.synchronize()
                    du = (got[0] - tri[0]).abs().max().item()
                    dn = (got[1].float() - tri[1].float()).abs().max().item()
                    triton_diff[f"{rows}/{has_gain}/{norm_fp32}"] = (du, dn)
                    # Reduction order of two FP32 variance sums only: at most a few BF16 ulps of the normalized
                    # branch move (a sanity bound; the exact figure is reported).
                    assert du <= 0.25 and dn <= 0.25, (rows, du, dn)
                checked += 1
                buffer = (buffer + 1) % 3
    assert ws.is_clean(), "the row-slice transport is not all sentinels after the calls"
    assert not ws.guard_fired()
    return {"checked": checked, "triton_max_diff": triton_diff}


def run_rows_boundary_graph(world, rank, rows, layers):
    """A cycle of ``layers`` publish + boundary calls captured into one CUDA graph (buffers 0/1/../2), replayed with
    new inputs and a per-rank delay before every publish; every replay bitwise the built-in cluster boundary."""
    import importlib

    rows_mod = importlib.import_module(f"{HYB}.unpool_rows")
    _, view = _view(world, rank)
    device = torch.device("cuda", rank)
    ws = rows_mod.RowSliceUnpoolWorkspace(view, max_rows=1024)
    post_eps, pre_eps = 1e-6, 1e-5
    buffers = rows_mod.buffer_sequence(layers)
    width = rows // WORLD
    static = [_inputs(rows, 7 * layer, device) for layer in range(layers)]
    residual0 = static[0][1].clone()
    for key in {rows_mod.variant(rows, True, post_eps, pre_eps, False)}:
        ws.kernel(key)  # built before the capture
    delay = 20000 * (rank + 1)

    def step():
        residual = residual0
        outs = []
        for layer, buffer in enumerate(buffers):
            branch, _, gain, alpha, beta, weight = static[layer]
            torch.cuda._sleep(delay if layer % 3 == rank % 3 else 1)
            rows_mod.publish_copy(ws.slot(buffer, rows), branch[rank * width:(rank + 1) * width])
            residual, normed = rows_mod.row_slice_boundary(ws, buffer, residual, gain, alpha, beta, weight, post_eps,
                                                           pre_eps, False)
            outs.append(normed)
        return residual, outs

    def reference():
        residual = residual0
        outs = []
        for layer in range(layers):
            branch, _, gain, alpha, beta, weight = static[layer]
            residual, normed = _builtin_cluster(branch, residual, gain, alpha, beta, weight, post_eps, pre_eps, False)
            outs.append(normed)
        return residual, outs

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()  # eager warm-up call of the cycle (the transport is consumed and reset)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = step()
    replays = 0
    for trial in range(4):
        g = torch.Generator().manual_seed(100 + trial)
        for layer in range(layers):  # new inputs in place
            static[layer][0].copy_((torch.randn(rows, HIDDEN, generator=g) * 2).to(torch.bfloat16))
        residual0.copy_(torch.randn(rows, HIDDEN, generator=g) * 4)
        for _ in range(2):
            graph.replay()
            replays += 1
        torch.cuda.synchronize()
        want = reference()
        torch.cuda.synchronize()
        assert torch.equal(got[0], want[0]), (trial, "residual")
        for layer in range(layers):
            assert torch.equal(got[1][layer], want[1][layer]), (trial, layer)
    assert ws.is_clean() and not ws.guard_fired()
    return {"rows": rows, "layers": layers, "replays": replays}


def run_no_world_split_and_wide_hop(world, rank):
    """F4 + S1b: after priming, every workspace on the view builds with no world Split; the wide hop on its 1024-row
    and 512-row transports is bitwise the built-in pair's arithmetic."""
    import importlib

    # By module name: a code object naming ``ops`` makes cloudpickle ship ``torch.ops`` with the function (it treats
    # every imported ``torch.<name>`` whose name the code mentions as a dependency), which does not pickle.
    dist_ops = importlib.import_module("tensorrt_llm._torch.distributed.ops")
    _, view = _view(world, rank)
    hop = importlib.import_module(f"{TEP}.ops.allreduce.post_attn_hop")
    wide = importlib.import_module(f"{TEP}.ops.allreduce.post_attn_hop_wide")
    rows_mod = importlib.import_module(f"{HYB}.unpool_rows")
    device = torch.device("cuda", rank)
    post_eps, pre_eps = 1e-6, 1e-5
    real = dist_ops.mpi_comm

    def no_world_split():
        raise AssertionError("a world Split after priming")

    dist_ops.mpi_comm = no_world_split
    try:
        hop.shared_workspace(view, variants=[(post_eps, pre_eps, False)])
        common = dict(multicast=wide.SERVED_MULTICAST, variants=[(post_eps, pre_eps, False)],
                      early_launch=wide.SERVED_EARLY_LAUNCH)
        served = wide.shared_wide_workspace(view, **common)
        larger = wide.shared_wide_workspace(view, max_rows=wide.WIDE_MAX_ROWS, **common)
        rows_mod.shared_workspace(view)
    finally:
        dist_ops.mpi_comm = real
    results = {}
    for rows, ws in ((64, served), (512, served), (520, larger), (1024, larger)):
        g = torch.Generator().manual_seed(rows)
        partials = [(torch.randn(rows, HIDDEN, generator=g) * 0.5).to(torch.bfloat16) for _ in range(WORLD)]
        residual = (torch.randn(rows, HIDDEN, generator=g) * 4).to(device)
        alpha = (torch.rand(HIDDEN, generator=g) + 0.25).to(device)
        beta = (torch.rand(HIDDEN, generator=g) + 0.25).to(device)
        weight = (torch.randn(HIDDEN, generator=g) * 0.1).to(torch.bfloat16).to(device)
        partial = partials[rank].to(device).contiguous()
        got = ws.launch(partial, residual, alpha, beta, weight, post_eps, pre_eps, False)
        total = torch.zeros(rows, HIDDEN, dtype=torch.float32)
        for p in partials:  # FP32, rank order, from +0
            total = total + p.float()
        branch = total.to(torch.bfloat16).to(device)
        want = _builtin_cluster(branch, residual, None, alpha, beta, weight, post_eps, pre_eps, False)
        torch.cuda.synchronize()
        results[rows] = (torch.equal(got[0], want[0]), torch.equal(got[1], want[1]))
        assert all(results[rows]), (rows, results[rows])
    return {"bitwise": results}


def _run(func, *args):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"need {WORLD} GPUs, have {torch.cuda.device_count()}")
    capability = tuple(torch.cuda.get_device_capability())
    if capability not in SERVED_SMS:
        pytest.skip(f"sm103 (GB300) or sm107 (VR) only, have {capability}")
    if capability == (10, 7):
        # Review V2/V5: the hybrid runs on sm107 with the built-in fused kernels on (its composition's precondition),
        # so the built-in join at <= 32 rows is the cluster boundary there too; the workers inherit this.
        os.environ["MUSESPARK_OPEN_SM107_FUSED_KERNELS"] = "1"
    with MPIPoolExecutor(max_workers=WORLD) as ex:
        return list(ex.map(run_single_rank, *zip(*[(WORLD, func, *args)] * WORLD)))


def test_row_slice_boundary_is_bitwise_the_builtin_cluster_boundary():
    out = _run(run_rows_boundary_eager)
    assert all(o["checked"] == 4 * len(ROWS) for o in out), out
    print("triton max |diff| (updated, next_input):", out[0]["triton_max_diff"])


@pytest.mark.parametrize("rows,layers", [(8, 7), (64, 7), (256, 61), (1024, 5)])
def test_row_slice_boundary_in_cuda_graphs(rows, layers):
    out = _run(run_rows_boundary_graph, rows, layers)
    assert all(o["replays"] == 8 for o in out), out


def test_no_world_split_after_priming_and_wide_hop_bitwise():
    out = _run(run_no_world_split_and_wide_hop)
    for o in out:
        assert all(all(pair) for pair in o["bitwise"].values()), o
