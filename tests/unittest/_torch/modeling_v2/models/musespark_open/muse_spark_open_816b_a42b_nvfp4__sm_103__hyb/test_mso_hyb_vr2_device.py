# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-GPU device checks of the two GB300 hybrid levers carried to sm_107.

* E9 (``MUSESPARK_OPEN_SMALL_BF16X3_ROUTER``): the built-in MoE's 9..128-row router calls on the TEP target's
  ``router_gemm`` (CuTe BF16x3 split-K). FP32-accurate against the float64 product, a row's logits independent of the
  call's other rows, repeat calls bit-identical, a CUDA graph replays changed inputs and weights, and
  ``MuseSparkOpenMoE.router_logits`` sends exactly the 9..128-row calls to it.
* E2 (``TRTLLM_MSO_ENABLE_HYB_DRAFTER_CONV``): the TEP fused DFlash 2 block convolution is ``torch.equal`` to the
  built-in ``dflash2_grouped_conv`` at the drafter's shapes (hidden 8192, 2 taps, group 16, block 8, BF16), including
  the strided ``delta`` view the drafter passes. The op's catalog ARCHS lists sm_103 only; TEP4 on sm_107 already
  serves ``drafter_block_conv``, and this test is the sm_107 bitwise check.

Skipped without an sm_103 / sm_107 GPU.
"""

import types

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 3), (10, 7)),
    reason="needs an sm_103 / sm_107 GPU",
)

ROWS = (9, 12, 16, 24, 32, 48, 64, 96, 128)
SCALE = 0.75


def _router_inputs(rows, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    hidden = torch.randn(rows, 8192, device="cuda", generator=g).to(torch.bfloat16)
    weight = (torch.randn(256, 8192, device="cuda", generator=g) * 0.02).float().contiguous()
    return hidden, weight


@pytest.fixture
def e9(monkeypatch):
    monkeypatch.setenv("MUSESPARK_OPEN_SMALL_BF16X3_ROUTER", "1")
    from tensorrt_llm._torch.models import modeling_musespark_open as m

    op = m._small_bf16x3_router_op()
    assert op is not None, "the switch is on, the op must resolve on this GPU"
    return m, op


def _reference(hidden, weight):
    return (hidden.double() @ weight.double().t()) * SCALE


def _builtin(m, hidden, weight):
    stub = types.SimpleNamespace(
        router=types.SimpleNamespace(weight=weight),
        metap_multiplier=SCALE,
        _bf16x3_router_enabled=False,
        _small_bf16x3_router=None,
    )
    return m.MuseSparkOpenMoE.router_logits(stub, hidden)


@pytest.mark.parametrize("rows", ROWS)
def test_e9_accuracy(e9, rows):
    m, op = e9
    hidden, weight = _router_inputs(rows, seed=rows)
    out = op(hidden, weight, SCALE)
    torch.cuda.synchronize()
    assert out.shape == (rows, 256) and out.dtype == torch.float32
    ref = _reference(hidden, weight)
    err = (out.double() - ref).abs().max().item()
    # Deterministic bound for FP32 accumulation of exact BF16x3 products: gamma_K * sum |a||b| (K = 8192).
    mag = ((hidden.double().abs() @ weight.double().abs().t()) * SCALE).max().item()
    bound = 8192 * 2.0**-24 * mag
    builtin_err = (_builtin(m, hidden, weight).double() - ref).abs().max().item()
    print(f"E9DEV rows={rows} err={err:.3e} builtin_err={builtin_err:.3e} bound={bound:.3e}")
    assert err <= bound
    top_out = out.topk(8, dim=-1).indices.sort(dim=-1).values
    top_ref = ref.topk(8, dim=-1).indices.sort(dim=-1).values
    agree = (top_out == top_ref).all(dim=-1).float().mean().item()
    assert agree >= 0.99, f"top-8 agreement {agree}"


def test_e9_rows_independent_and_repeatable(e9):
    _, op = e9
    hidden, weight = _router_inputs(128, seed=7)
    full = op(hidden, weight, SCALE)
    again = op(hidden, weight, SCALE)
    assert torch.equal(full, again)
    for rows in (9, 16, 32, 64):
        assert torch.equal(op(hidden[:rows].contiguous(), weight, SCALE), full[:rows]), rows


def test_e9_graph_replay(e9):
    _, op = e9
    hidden, weight = _router_inputs(32, seed=3)
    op(hidden, weight, SCALE)  # warm the JIT before capture
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        op(hidden, weight, SCALE)
        with torch.cuda.graph(graph, stream=stream):
            captured = op(hidden, weight, SCALE)
    torch.cuda.current_stream().wait_stream(stream)
    new_hidden, new_weight = _router_inputs(32, seed=4)
    hidden.copy_(new_hidden)
    weight.copy_(new_weight)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, op(hidden, weight, SCALE))


def test_e9_router_logits_dispatch(e9):
    m, op = e9
    calls = []

    def counting(hidden, weight, scale):
        calls.append(hidden.shape[0])
        return op(hidden, weight, scale)

    for rows, served in ((8, False), (9, True), (16, True), (64, True), (128, True)):
        hidden, weight = _router_inputs(rows, seed=rows)
        stub = types.SimpleNamespace(
            router=types.SimpleNamespace(weight=weight),
            metap_multiplier=SCALE,
            _bf16x3_router_enabled=False,
            _small_bf16x3_router=counting,
        )
        out = m.MuseSparkOpenMoE.router_logits(stub, hidden)
        assert (calls[-1:] == [rows]) == served, (rows, calls)
        if served:
            assert torch.equal(out, op(hidden, weight, SCALE))


@pytest.mark.parametrize("requests", (1, 2, 4, 8, 16, 32))
@pytest.mark.parametrize("strided_delta", (False, True))
def test_e2_block_conv_bitwise(requests, strided_delta):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.ops.spec.dflash2_block_conv import (  # noqa: E501
        dflash2_block_conv,
    )
    from tensorrt_llm._torch.models.modeling_dflash import dflash2_grouped_conv

    block, taps, group, hidden_size = 8, 2, 16, 8192
    rows = requests * block
    g = torch.Generator(device="cuda").manual_seed(requests)
    hidden = torch.randn(rows, hidden_size, device="cuda", generator=g).to(torch.bfloat16)
    base = (torch.randn(2, taps, hidden_size, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    if strided_delta:  # the drafter's view of its [T, 2, taps, groups] projection
        projection = torch.randn(rows, 2, taps, hidden_size // group, device="cuda", generator=g).to(torch.bfloat16)
        deltas = [projection[:, side] for side in (0, 1)]
    else:
        deltas = [
            torch.randn(rows, taps, hidden_size // group, device="cuda", generator=g).to(torch.bfloat16)
            for _ in (0, 1)
        ]
    for side in (0, 1):
        fused = dflash2_block_conv(hidden, deltas[side], base[side], block, group)
        builtin = dflash2_grouped_conv(hidden, deltas[side], base[side], block, group)
        torch.cuda.synchronize()
        assert fused.dtype == builtin.dtype == torch.bfloat16
        assert torch.equal(fused, builtin), (requests, strided_delta, side)
