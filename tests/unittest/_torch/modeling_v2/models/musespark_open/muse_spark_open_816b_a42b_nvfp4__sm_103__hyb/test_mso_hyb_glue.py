# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""hyb-glue: switches, arming, the scheduler's BF16-twin pickup (CPU); the kernels' bits (GPU, skipped on CPU).

GPU checks (sm_100+): the fused finalize with ``out_dtype=bfloat16`` equals ``.to(bfloat16)`` of its FP32 output
bit for bit; the routing kernel's BF16 twin equals ``weights.to(bfloat16)`` bit for bit and leaves the FP32
weights and ids unchanged; the unpool table's split-K kernels serve the replicated unpool at 9..32 rows and agree
with cuBLAS to reduction-order error.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    glue,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    switches as hyb_switches,
)
from tensorrt_llm._torch.models import modeling_musespark_open as mso

GPU = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


def _set(monkeypatch, enabled=(), disabled=()):
    monkeypatch.setattr(hyb_switches, "_ENABLED", frozenset(enabled))
    monkeypatch.setattr(hyb_switches, "_DISABLED", frozenset(disabled))


def test_pieces_default_off(monkeypatch):
    _set(monkeypatch)
    assert glue.pieces() == {"fin": False, "scales": False, "unpool": False, "pool": False}
    assert glue.arm(SimpleNamespace(layers=[])) == "off"


def test_pieces_on_and_kill_switches(monkeypatch):
    _set(monkeypatch, {hyb_switches.HYB_GLUE})
    assert glue.pieces() == {"fin": True, "scales": True, "unpool": True, "pool": True}
    _set(monkeypatch, {hyb_switches.HYB_GLUE}, {hyb_switches.HYB_GLUE_UNPOOL})
    assert glue.pieces() == {"fin": True, "scales": True, "unpool": False, "pool": True}
    # A piece's enable switch alone does nothing: the pieces live under HYB_GLUE.
    _set(monkeypatch, {hyb_switches.HYB_GLUE_FIN})
    assert not any(glue.pieces().values())
    _set(monkeypatch, {hyb_switches.HYB_GLUE}, {hyb_switches.HYB_GLUE})
    assert not any(glue.pieces().values())


def test_table_covers_wide_rows():
    table = glue._table(glue.UNPOOL_WIDE_STEPS)
    assert len(table) == 24 and all(k.startswith("splitk:") for k in table)
    with pytest.raises(ValueError):
        glue._table(((16, "splitk:64,16,1,8"),))


def _layer(comm=True, hook=True, moe_tp=1, dtype=torch.bfloat16, scales=torch.bfloat16):
    routing = SimpleNamespace(_routing_memo=None)
    experts = SimpleNamespace(
        comm=object() if comm else None,
        unfinalized_combine_fn=(lambda **kw: None) if hook else None,
        routing_method=routing,
        backend=SimpleNamespace(input_requirement=SimpleNamespace(routing_scales_dtype=scales)),
    )
    moe = SimpleNamespace(
        experts=experts,
        post_expert_norm_weight=torch.zeros(1),
        mapping=SimpleNamespace(moe_tp_size=moe_tp),
        unpooler=SimpleNamespace(weight=torch.zeros(1, dtype=dtype)),
    )
    return SimpleNamespace(feed_forward=moe)


def test_arm_fin_and_scales_only_ep_bf16_layers():
    layers = [
        _layer(),
        _layer(comm=False),
        _layer(hook=False),
        _layer(moe_tp=4),
        _layer(dtype=torch.float16),
        _layer(scales=torch.float32),
    ]
    model = SimpleNamespace(layers=layers)
    assert glue.arm_fin(model) == 2  # layers 0 and 5 (5 differs only in the scales dtype)
    assert [getattr(l.feed_forward, "_finalize_out_dtype", None) for l in layers] == [
        torch.bfloat16, None, None, None, None, torch.bfloat16
    ]
    assert glue.arm_scales(model) == 3  # 0, 3, 4: EP + hook + BF16 scales requirement
    assert [getattr(l.feed_forward.experts.routing_method, "_emit_bf16_scales", False) for l in layers] == [
        True, False, False, True, True, False
    ]


def _plan():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.kernels.dense_gemms import (  # noqa: E501
        dispatcher as dense,
    )

    return dense.DenseGemmPlan({}, prefetch=False, enable_pdl=True)


def _armable(moes):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
        moe as hyb_moe,
    )

    rows = hyb_moe.RowsUnpool.__new__(hyb_moe.RowsUnpool)
    rows.workspace = SimpleNamespace(max_rows=1024)
    rows.sites = tuple((m, SimpleNamespace(), 0) for m in moes)
    rows.wide_plans = ()
    return rows


def test_arm_unpool_and_pool_tables_armed_per_s1d_forward():
    """The split-K tables live in the plan's per-forward wide table: only an S1d-armed forward (captured, rows a
    multiple of 4) runs them; an eager step (any slice width) keeps the built-in dispatch."""
    plan = _plan()
    unpool_site = SimpleNamespace(plan=plan, role="unpool", shape=glue.UNPOOL_SHAPE, layer_idx=0)
    pool_site = SimpleNamespace(plan=plan, role="pool", shape=glue.POOL_SHAPE, layer_idx=0)
    moes = [SimpleNamespace(_rows_dispatcher=SimpleNamespace(site=unpool_site)) for _ in range(3)]
    moes.append(SimpleNamespace(_rows_dispatcher=None))
    rows = _armable(moes)
    pooler = SimpleNamespace()
    pooler.__dict__["_low_m_dispatcher"] = SimpleNamespace(site=pool_site)
    layers = [SimpleNamespace(feed_forward=SimpleNamespace(pooler=pooler)) for _ in range(2)]
    layers.append(SimpleNamespace(feed_forward=SimpleNamespace(pooler=SimpleNamespace())))
    model = SimpleNamespace(layers=layers, _hyb_rows_unpool=rows)
    try:
        assert glue.arm_unpool(model) == 3
        assert glue.arm_pool(model) == 2
    except ImportError:
        pytest.skip("flashinfer split-K validation not importable here")
    assert rows.wide_plans == (plan,) and getattr(plan, "wide", {}) == {}
    assert plan.wide_kernels == {
        "unpool": glue._table(glue.UNPOOL_WIDE_STEPS),
        "pool": glue._table(glue.POOL_WIDE_STEPS),
    }
    # Disarmed (eager / unserved rows): the built-in dispatch at 9..32 rows.
    assert plan.kernel_for("unpool", 15) is None and plan.kernel_for("pool", 16) is None
    for moe in moes:
        moe._rows_armed = None
    for _, join, _ in rows.sites:
        join._rows_armed = None
    with rows.armed(16):
        assert plan.wide_armed
        assert plan.kernel_for("unpool", 16) == "splitk:64,16,1,11"
        assert plan.kernel_for("pool", 32) == "splitk:64,32,2,9"
    assert not plan.wide_armed and plan.kernel_for("unpool", 16) is None
    # Idempotent for the same table; another owner of the wide table is refused.
    assert glue.arm_unpool(model) == 3 and rows.wide_plans == (plan,)
    other = _plan()
    other.set_wide_kernels({"qkv": ("cublas",) * 24})
    unpool_site.plan = other
    with pytest.raises(ValueError, match="another feature owns"):
        glue.arm_unpool(model)


def test_arm_pool_and_unpool_without_s1d_are_noops():
    assert glue.arm_unpool(SimpleNamespace(layers=[])) == 0
    assert glue.arm_pool(SimpleNamespace(layers=[])) == 0


def test_scheduler_takes_the_bf16_twin_source():
    """The scheduler change is a guarded attribute pickup; check its text is the one the twin relies on."""
    import inspect

    from tensorrt_llm._torch.moe.fused_moe import moe_scheduler

    src = inspect.getsource(moe_scheduler)
    assert 'getattr(token_final_scales, "_mso_scales_bf16", None)' in src
    assert "twin.dtype == scales_dtype" in src


@pytest.mark.skipif(not GPU, reason="needs an sm_100+ GPU")
@pytest.mark.parametrize("tokens", [16, 256, 512])
def test_finalize_bf16_out_bitwise(tokens):
    torch.manual_seed(tokens)
    hidden, top_k = 4096, 8
    permuted = tokens * 2
    gemm2 = torch.randn(permuted, hidden, device="cuda", dtype=torch.bfloat16)
    index = torch.randint(-1, permuted, (tokens, top_k), device="cuda", dtype=torch.int32)
    weights = torch.rand(tokens, top_k, device="cuda").to(torch.bfloat16)
    norm_w = (torch.randn(hidden, device="cuda") * 0.1).to(torch.bfloat16)
    kw = dict(num_tokens=tokens, top_k=top_k, hidden_size=hidden)
    ref = mso.post_expert_norm_combine(gemm2, index, weights, norm_w, 1e-6, **kw)
    out = mso.post_expert_norm_combine(gemm2, index, weights, norm_w, 1e-6, out_dtype=torch.bfloat16, **kw)
    assert ref.dtype == torch.float32 and out.dtype == torch.bfloat16
    assert torch.equal(out.view(torch.int16), ref.to(torch.bfloat16).view(torch.int16))


@pytest.mark.skipif(not GPU, reason="needs an sm_100+ GPU")
@pytest.mark.parametrize("tokens", [1, 16, 32, 128])
def test_routing_bf16_twin_bitwise(tokens):
    torch.manual_seed(tokens)
    bias = torch.randn(256, device="cuda") * 0.01

    def method():
        return mso.MuseSparkOpenRoutingMethod(
            top_k=8, num_experts=256, callable_e_score_correction_bias=lambda: bias, renorm_eps=1e-20
        )

    logits = torch.randn(tokens, 256, device="cuda", dtype=torch.float32)
    plain = method()
    ids0, w0 = plain.apply(logits)
    twin_method = method()
    twin_method._emit_bf16_scales = True
    ids1, w1 = twin_method.apply(logits)
    assert getattr(w0, "_mso_scales_bf16", None) is None
    twin = w1._mso_scales_bf16
    assert torch.equal(ids0, ids1) and torch.equal(w0, w1)
    assert twin.dtype == torch.bfloat16
    assert torch.equal(twin.view(torch.int16), w1.to(torch.bfloat16).view(torch.int16))


@pytest.mark.skipif(not GPU, reason="needs an sm_100+ GPU")
@pytest.mark.parametrize("rows", [12, 16, 24, 32])
def test_unpool_table_kernels_serve_and_match(rows):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.ops.gemm import (  # noqa: E501
        dense_gemm as dg,
    )

    _check_table(glue.UNPOOL_WIDE_STEPS, glue.UNPOOL_SHAPE, rows)
    _check_table(glue.POOL_WIDE_STEPS, glue.POOL_SHAPE, rows)


def _check_table(steps, shape, rows):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.ops.gemm import (  # noqa: E501
        dense_gemm as dg,
    )

    kernel = glue._table(steps)[rows - 9]
    k, n = shape
    assert dg.kernel_error(kernel, rows, k, n) is None
    torch.manual_seed(rows)
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
    out = torch.empty(rows, n, device="cuda", dtype=torch.bfloat16)
    dg.dense_gemm(x, w, kernel, True, out=out)
    exact = (x.double() @ w.double().t()).float()
    ref = torch.mm(x, w.t()).float()
    # Both round an FP32 sum once to BF16: within one BF16 ulp of each other and of the exact product.
    tol = exact.abs() * 2.0**-7 + 1e-3
    assert ((out.float() - exact).abs() <= tol).all()
    assert ((ref - exact).abs() <= tol).all()
