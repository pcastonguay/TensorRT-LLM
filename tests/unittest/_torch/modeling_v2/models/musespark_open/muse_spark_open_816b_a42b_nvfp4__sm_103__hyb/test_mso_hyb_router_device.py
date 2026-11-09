# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""H3 S0b router 5a on a GPU, as the hybrid target arms it. Needs CUDA; skipped on CPU.

``ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Hyb._arm_router_overlap`` sets ``_ep_prepare_overlap`` on every built-in MoE
layer (attention DP + EP all-to-all, so ``experts.comm`` is set). With it, ``prepare_moe_inputs`` runs the router
beside the pool GEMM on the aux stream; the claim is that this is bitwise the serial path's logits, pooled activations
and routing, eagerly and from a CUDA graph replayed with changed inputs and weights. Row counts are the per-rank row
slices of the hybrid (``rows / 4`` of a group's decode rows: DP1TP4 c16 = 32, DP2TP4 c64 = 64 per rank) and the
limits of the overlap window (1 and 128 rows).

Ported from the DEP target's device test ``test_mso_dep_router_device.py`` (5a only; 5b is not in S0).
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

HIDDEN = 8192
POOLED = 4096
EXPERTS = 256
SCALE = 0.375


def _moe(seed: int = 7):
    from tensorrt_llm._torch.models.modeling_musespark_open import (
        MuseSparkOpenMoE,
        MuseSparkOpenRoutingMethod,
    )
    from tensorrt_llm._torch.modules.rms_norm import RMSNorm

    g = torch.Generator(device="cuda").manual_seed(seed)
    mod = MuseSparkOpenMoE.__new__(MuseSparkOpenMoE)
    torch.nn.Module.__init__(mod)
    mod.router = torch.nn.Linear(HIDDEN, EXPERTS, bias=False, device="cuda", dtype=torch.float32)
    mod.pooler = torch.nn.Linear(HIDDEN, POOLED, bias=False, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        mod.router.weight.copy_(torch.randn(EXPERTS, HIDDEN, device="cuda", generator=g) * 0.02)
        mod.pooler.weight.copy_((torch.randn(POOLED, HIDDEN, device="cuda", generator=g) * 0.01).bfloat16())
    mod.pre_expert_norm = RMSNorm(hidden_size=POOLED, eps=1e-6, dtype=torch.bfloat16, use_gemma=True).cuda()
    mod.metap_multiplier = SCALE
    mod._pool_gather_workspace = None
    mod._prepare_stream = torch.cuda.Stream()
    mod._ep_prepare_overlap = False  # the built-in default (MUSESPARK_OPEN_EP_PREPARE_OVERLAP unset)
    mod.nvtx = lambda name: contextlib.nullcontext()
    bias = torch.randn(EXPERTS, device="cuda", generator=g) * 0.03
    routing = MuseSparkOpenRoutingMethod(
        top_k=8, num_experts=EXPERTS, callable_e_score_correction_bias=lambda: bias, renorm_eps=1e-6
    )
    # A communication strategy object: what makes the layer an attention-DP EP layer.
    mod.experts = SimpleNamespace(comm=object(), routing_method=routing)
    return mod


def _arm_like_the_target(mods):
    """Run the hybrid shell's own arming over a text model whose layers carry ``mods``."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb.modeling import (  # noqa: E501
        ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Hyb as Hyb,
    )

    text_model = SimpleNamespace(layers=[SimpleNamespace(feed_forward=m) for m in mods])
    return Hyb._arm_router_overlap(text_model)


def _run(mod, x):
    logits, pooled = mod.prepare_moe_inputs(x)
    # The scheduler's routing call (after an overlapped prepare it must find the memo).
    ids, weights = mod.experts.routing_method.apply(logits, None)
    return logits, pooled, ids, weights


def _flat(out):
    logits, pooled, ids, weights = out
    tensors = [logits]
    if hasattr(pooled, "fp4_tensor"):
        tensors += [pooled.fp4_tensor, pooled.scaling_factor]
    else:
        tensors.append(pooled)
    return tensors + [ids, weights]


def _assert_bitwise(got, want):
    for a, b in zip(_flat(got), _flat(want)):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a, b)


def test_target_arms_every_moe_layer():
    mods = [_moe(seed=s) for s in range(3)]
    assert not any(m._prepare_overlap(torch.zeros(8, HIDDEN, device="cuda", dtype=torch.bfloat16)) for m in mods)
    assert _arm_like_the_target(mods) == 3
    assert all(m._ep_prepare_overlap for m in mods)
    assert all(m._prepare_overlap(torch.zeros(8, HIDDEN, device="cuda", dtype=torch.bfloat16)) for m in mods)
    # Outside the window (129 rows) the armed layer stays serial.
    assert not mods[0]._prepare_overlap(torch.zeros(129, HIDDEN, device="cuda", dtype=torch.bfloat16))


@pytest.mark.parametrize("rows", [1, 2, 8, 16, 32, 64, 128])
@torch.inference_mode()
def test_armed_overlap_bitwise_vs_serial_eager_and_graph(monkeypatch, rows):
    over, ser = _moe(), _moe()
    # One seed: equal weights, norm gain and expert bias; share the projections so in-place changes reach both.
    ser.router.weight = over.router.weight
    ser.pooler.weight = over.pooler.weight
    assert _arm_like_the_target([over]) == 1

    side = []
    original_stream = torch.cuda.stream

    def recording_stream(stream):
        side.append(stream is over._prepare_stream)
        return original_stream(stream)

    monkeypatch.setattr(torch.cuda, "stream", recording_stream)
    torch.manual_seed(rows)
    x = torch.randn(rows, HIDDEN, device="cuda", dtype=torch.bfloat16)
    assert over._prepare_overlap(x) and not ser._prepare_overlap(x)
    got = _run(over, x)
    assert side == [True], "the pool GEMM did not run on the aux stream"
    torch.cuda.synchronize()
    _assert_bitwise(got, _run(ser, x))

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _run(over, x)
    for factor in (1.0, -0.5, 2.0):
        x.normal_().mul_(factor)
        over.router.weight.mul_(-0.75)
        over.pooler.weight.mul_(0.5)
        graph.replay()
        torch.cuda.synchronize()
        over.experts.routing_method.clear_routing_memo()
        _assert_bitwise(captured, _run(ser, x))
    over.experts.routing_method.clear_routing_memo()


def test_kill_switch_leaves_layers_serial(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
        switches,
    )

    monkeypatch.setattr(switches, "disabled", lambda item: item == switches.HYB_ROUTER_OVERLAP)
    mods = [_moe()]
    assert _arm_like_the_target(mods) == 0
    assert not mods[0]._ep_prepare_overlap
