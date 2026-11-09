# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""E5 finalize-into-combine on the hybrid target, on CPU (the kernels' bitwise check is the device test).

Switch default off; install hooks every one-sided layer or none (refusals); the re-class works on the real
NVLinkOneSided (layout-compatible subclass); the re-classed combine claims an armed payload once and
restores the flag (also after a raise); finalize_into swaps both built-in launches for the call only; the install
stage is agreed over the world.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    finalize_combine as fic,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    modeling as hyb,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    switches,
)
from tensorrt_llm._torch.models import modeling_musespark_open as mso

pytestmark = pytest.mark.cpu_only


class _Comm:
    """Stand-in one-sided strategy: records the payload_in_workspace flag each combine saw."""

    def __init__(self, ep_size=16):
        self.ep_size = ep_size
        self.payload_in_workspace = False
        self.use_low_precision_combine = False
        self.can_use_cft_counted_writes = False
        self.seen = []
        self.resets = 0
        self.raise_next = False

    def combine(self, final_hidden_states, **kwargs):
        self.seen.append(self.payload_in_workspace)
        if self.raise_next:
            raise RuntimeError("boom")
        return final_hidden_states

    def reset_state(self):
        self.resets += 1


class _Moe:
    expert_hidden_size = 8

    def __init__(self, comm):
        self.experts = SimpleNamespace(comm=comm, hidden_size=8, unfinalized_combine_fn=None)
        self.experts.unfinalized_combine_fn = self.finalize

    def finalize(self, *args):  # pragma: no cover - replaced
        raise AssertionError


def _model(n=3, comm_cls=_Comm):
    return SimpleNamespace(layers=[SimpleNamespace(feed_forward=_Moe(comm_cls())) for _ in range(n)])


def test_switch_is_default_off(monkeypatch):
    assert switches.HYB_FINALIZE_INTO_COMBINE in switches.ITEMS
    monkeypatch.setattr(switches, "_ENABLED", frozenset())
    monkeypatch.setattr(switches, "_DISABLED", frozenset())
    assert not hyb.finalize_into_combine_on()
    monkeypatch.setattr(switches, "_ENABLED", frozenset({switches.HYB_FINALIZE_INTO_COMBINE}))
    assert hyb.finalize_into_combine_on()
    monkeypatch.setattr(switches, "_DISABLED", frozenset({switches.HYB_FINALIZE_INTO_COMBINE}))
    assert not hyb.finalize_into_combine_on()


def test_install_hooks_every_layer():
    model = _model()
    assert fic.install(model, one_sided=_Comm) == "on (3 a2a MoE layers)"
    for layer in model.layers:
        moe = layer.feed_forward
        assert isinstance(moe.experts.unfinalized_combine_fn, fic.FinalizeIntoCombine)
        assert isinstance(moe.experts.comm, _Comm) and type(moe.experts.comm) is not _Comm
        assert moe.experts.comm._hyb_fic_armed is False
    # idempotent class: re-install keeps the same subclass
    assert fic._with_mixin(type(model.layers[0].feed_forward.experts.comm)) is type(model.layers[0].feed_forward.experts.comm)


@pytest.mark.parametrize(
    "spoil, why",
    [
        (lambda c, m: setattr(c, "use_low_precision_combine", True), "low-precision"),
        (lambda c, m: setattr(c, "can_use_cft_counted_writes", True), "CFT"),
        (lambda c, m: setattr(m.experts, "unfinalized_combine_fn", lambda *a: None), "not the layer's finalize"),
        (lambda c, m: setattr(m.experts, "hidden_size", 9), "hidden"),
    ],
)
def test_install_refuses_all_or_none(spoil, why):
    model = _model()
    moe = model.layers[1].feed_forward
    spoil(moe.experts.comm, moe)
    with pytest.raises(ValueError, match=why) as info:
        fic.install(model, one_sided=_Comm)
    assert "HYB_FINALIZE_INTO_COMBINE" in str(info.value) and "layer 1" in str(info.value)
    for layer in model.layers:  # nothing changed
        assert type(layer.feed_forward.experts.comm) is _Comm


def test_install_refuses_without_one_sided_layer():
    model = _model()
    with pytest.raises(ValueError, match="no MoE layer has a one-sided"):
        fic.install(model, one_sided=type("Other", (), {}))


def test_real_nvlink_one_sided_takes_the_reclass():
    from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided

    obj = object.__new__(NVLinkOneSided)
    obj.__class__ = fic._with_mixin(NVLinkOneSided)
    assert isinstance(obj, NVLinkOneSided) and obj._hyb_fic_armed is False
    obj._hyb_fic_armed = True
    assert vars(obj)["_hyb_fic_armed"] is True


def test_combine_claims_armed_payload_once_and_restores():
    model = _model(1)
    fic.install(model, one_sided=_Comm)
    comm = model.layers[0].feed_forward.experts.comm
    comm.combine(torch.zeros(1))
    comm._hyb_fic_armed = True
    comm.combine(torch.zeros(1))
    comm.combine(torch.zeros(1))
    assert comm.seen == [False, True, False] and comm.payload_in_workspace is False
    comm._hyb_fic_armed = True
    comm.raise_next = True
    with pytest.raises(RuntimeError):
        comm.combine(torch.zeros(1))
    assert comm.payload_in_workspace is False and comm._hyb_fic_armed is False
    comm._hyb_fic_armed = True
    comm.reset_state()
    assert comm._hyb_fic_armed is False and comm.resets == 1


def test_finalize_into_swaps_both_launches_for_the_call_only():
    saved = (mso._fused_post_expert_norm_combine, mso._sparse_post_expert_norm_combine)
    out = torch.empty(4, 8, dtype=torch.bfloat16)
    seen = {}

    class _M:
        def finalize(self, *args):
            seen["tile"] = mso._fused_post_expert_norm_combine
            seen["sparse"] = mso._sparse_post_expert_norm_combine
            return torch.full((4, 8), 1.5, dtype=torch.float32)  # the reference branch (no launch used)

    got = fic.finalize_into(_M(), None, None, None, 4, out)
    assert got is out and torch.equal(out, torch.full((4, 8), 1.5, dtype=torch.bfloat16))
    assert isinstance(seen["tile"], fic._IntoLaunch) and not seen["tile"].sparse
    assert isinstance(seen["sparse"], fic._IntoLaunch) and seen["sparse"].sparse
    assert (mso._fused_post_expert_norm_combine, mso._sparse_post_expert_norm_combine) == saved

    class _Raise:
        def finalize(self, *args):
            raise RuntimeError("x")

    with pytest.raises(RuntimeError):
        fic.finalize_into(_Raise(), None, None, None, 4, out)
    assert (mso._fused_post_expert_norm_combine, mso._sparse_post_expert_norm_combine) == saved


def test_hook_checks_the_dispatch_state():
    comm = _Comm(ep_size=4)
    comm._dispatch_state = {"phase": "idle"}
    hook = fic.FinalizeIntoCombine(_Moe(comm))
    with pytest.raises(RuntimeError, match="without a dispatched"):
        hook(None, None, None, 8)
    comm._dispatch_state = {"phase": "dispatched", "runtime_max_tokens_per_rank": 3}
    with pytest.raises(RuntimeError, match="not ep_size 4 x 3"):
        hook(None, None, None, 8)


def test_hook_stores_into_the_payload_and_arms():
    comm = _Comm(ep_size=2)
    comm._dispatch_state = {"phase": "dispatched", "runtime_max_tokens_per_rank": 2}
    region = torch.zeros(2, 2, 8, dtype=torch.bfloat16)
    comm.get_combine_payload_tensor_in_workspace = lambda t, h, d: region
    moe = _Moe(comm)
    moe.finalize = lambda *a: torch.full((4, 8), 2.0)
    out = fic.FinalizeIntoCombine(moe)(None, None, None, 4)
    assert out.data_ptr() == region.data_ptr() and torch.equal(region, torch.full((2, 2, 8), 2.0, dtype=torch.bfloat16))
    assert comm._hyb_fic_armed is True


def test_install_stage_failure_is_agreed(monkeypatch):
    calls = []
    monkeypatch.setattr(hyb, "_agree_stage", lambda world, stage, error: calls.append((stage, error)) or (
        (_ for _ in ()).throw(ValueError(f"{stage}: {error}")) if error else None))
    plan = SimpleNamespace()

    def adopt(model, plan_, capability):
        model._plan = plan_
        model._layer_kwargs = {}
        model._wide_hop = None

    monkeypatch.setattr(hyb, "PrefillTarget", lambda *a: None)
    monkeypatch.setattr(hyb, "DecodeTarget", lambda *a: None)
    tm = SimpleNamespace()
    hyb.install_stages(tm, plan, (10, 3), None, "view", rows_on=False, adopt=adopt)
    assert tm._hyb_fic == "off" and [c[0] for c in calls] == ["adopt (the plan's layer installs)"]
    calls.clear()
    tm = SimpleNamespace()
    hyb.install_stages(tm, plan, (10, 3), None, "view", rows_on=False, adopt=adopt, fic_on=True,
                       fic_install=lambda m: "on (62 a2a MoE layers)")
    assert tm._hyb_fic == "on (62 a2a MoE layers)" and calls[-1] == ("finalize_into_combine (E5)", None)

    def bad(m):
        raise ValueError("refused")

    with pytest.raises(ValueError, match="finalize_into_combine"):
        hyb.install_stages(SimpleNamespace(), plan, (10, 3), None, "view", rows_on=False, adopt=adopt, fic_on=True,
                           fic_install=bad)


def test_into_launch_takes_every_builtin_launch_keyword():
    """Stack (E5 + hyb-glue): the built-in tile launch is called with hyb-glue's ``out_dtype`` keyword (FP32 when glue
    is off), so the E5 stand-in must accept every keyword of the launch it replaces."""
    import inspect

    builtin = inspect.signature(mso._fused_post_expert_norm_combine).parameters
    into = inspect.signature(fic._IntoLaunch.__call__).parameters
    missing = [n for n, p in builtin.items() if (p.kind == p.KEYWORD_ONLY or p.default is not p.empty) and n not in into]
    assert not missing, missing
    assert "out_dtype" in into and into["out_dtype"].default is None
