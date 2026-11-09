# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where an attention-DP-groups deployment (``TRTLLM_ADPTP_ATTN_TP`` > 1, DPxTPy-EP) of Muse Spark Open lands. CPU
only, no torch.

A grouped mapping has the DEP shape (world == tp == moe_ep under attention DP), so the route decides it first
(``routing._hybrid``): no modeling_v2 target serves it yet and it stays on the built-in implementation (NoTarget),
even with ``TRTLLM_MSO_ENABLE_DEP=1``. The DEP target refuses it at construction too (``engagement.is_dep`` /
``deployment_mismatch``). With the switch unset (or 1) every route and check is the stock one.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mso_dep_load as _load  # noqa: E402

pytestmark = pytest.mark.cpu_only

routing, engagement, switches = _load.load()

ENV, LEGACY = "TRTLLM_ADPTP_ATTN_TP", "TRTLLM_M31_ADPTP_ATTN_TP"
_SHAPE = dict(
    num_hidden_layers=62,
    hidden_size=8192,
    num_attention_heads=128,
    num_key_value_heads=16,
    head_dim=64,
    num_experts=256,
    moe_topk=8,
    expert_hidden_size=4096,
    intermediate_size=4096,
    vocab_size=202048,
    sliding_window=2048,
    every_n_layers_nope=4,
)
_SM107 = (10, 7)
_GOOD = dict(
    moe_backend="TRTLLM",
    quant_algo="NVFP4",
    kv_cache_quant_algo="FP8",
    low_precision_combine=False,
    spec_decoding_type="DFlash",
    compute_capability=_SM107,
)


def _mapping(world, adp=True, tp=None):
    return types.SimpleNamespace(
        world_size=world,
        tp_size=world if tp is None else tp,
        moe_ep_size=world,
        moe_tp_size=1,
        pp_size=1,
        cp_size=1,
        enable_attention_dp=adp,
        enable_lm_head_tp_in_adp=False,
    )


@pytest.fixture
def env(monkeypatch):
    """``env(t=None, enable_dep=False, legacy=None)``: the group switch (and its legacy alias) and the DEP switch."""

    def set_(t=None, enable_dep=False, legacy=None):
        for name, value in ((ENV, t), (LEGACY, legacy)):
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, str(value))
        monkeypatch.setattr(switches, "_ENABLED", frozenset({"DEP"} if enable_dep else ()))
        monkeypatch.setattr(switches, "_DISABLED", frozenset())

    set_()
    return set_


def _route(mapping, sm=_SM107):
    return routing.route(types.SimpleNamespace(**_SHAPE), mapping, sm, None)


def test_engagement_reads_the_pure_python_module():
    """Outside the package (this synthetic loader) the group helpers come from adp_groups.py by file."""
    module = engagement._adp_groups()
    assert module.ENV == ENV
    assert Path(module.__file__).name == "adp_groups.py"
    if "tensorrt_llm._torch.adp_groups" not in sys.modules:
        assert module.__name__ == "_mso_dep_adp_groups"


@pytest.mark.parametrize("world", [8, 16, 32])
@pytest.mark.parametrize("enable_dep", [False, True])
def test_grouped_mapping_stays_builtin(env, world, enable_dep):
    env(t=4, enable_dep=enable_dep)
    with pytest.raises(_load.NoTarget, match="attention-DP groups of 4 ranks"):
        _route(_mapping(world))


@pytest.mark.parametrize("t", [2, 4, 8])
def test_every_group_size_stays_builtin(env, t):
    env(t=t, enable_dep=True)
    assert routing._hybrid(_mapping(32))
    with pytest.raises(_load.NoTarget, match=f"groups of {t} ranks"):
        _route(_mapping(32))


def test_legacy_alias_groups_too(env):
    env(legacy=4, enable_dep=True)
    with pytest.raises(_load.NoTarget, match="attention-DP groups"):
        _route(_mapping(8))


@pytest.mark.parametrize("t", [None, "", 1])
@pytest.mark.parametrize("world", [4, 8, 16, 32])
def test_switch_unset_or_one_is_stock_dep(env, world, t):
    env(t=t, enable_dep=True)
    assert not routing._hybrid(_mapping(world))
    assert engagement.is_dep(_mapping(world))
    assert _route(_mapping(world)).__name__ == _load.DEP_CLASS


@pytest.mark.parametrize("world", [4, 8])
def test_tep_unaffected_by_the_switch(env, world):
    """The switch only regroups attention DP: a TEP mapping routes to the TEP target whatever it says."""
    env(t=4, enable_dep=True)
    assert not routing._hybrid(_mapping(world, adp=False))
    assert _route(_mapping(world, adp=False)).__name__ == _load.TEP_CLASS_SM107


def test_hybrid_precedes_dep(env, monkeypatch):
    """The hybrid decision is taken before the DEP topology test is even asked."""
    env(t=4, enable_dep=True)
    asked = []
    monkeypatch.setattr(routing, "_dep", lambda m: asked.append(m) or True)
    with pytest.raises(_load.NoTarget, match="attention-DP groups"):
        _route(_mapping(8))
    assert asked == []


@pytest.mark.parametrize("world", [8, 16, 32])
def test_dep_target_refuses_grouped_mappings(env, world):
    env(t=4)
    assert not engagement.is_dep(_mapping(world))
    why = engagement.deployment_mismatch(_mapping(world), environ={ENV: "4"}, **_GOOD)
    assert why is not None and "is not DEP" in why and "attention-DP groups of 4 ranks" in why
    # the environ argument is the one read (the target passes os.environ)
    assert engagement.deployment_mismatch(_mapping(world), environ={}, **_GOOD) is None
    assert engagement.is_dep(_mapping(world), {}) and not engagement.is_dep(_mapping(world), {ENV: "4"})


def test_ungroupable_mapping_raises(env):
    """A switch that cannot group the mapping is an error, not a silent stock run."""
    env(t=8, enable_dep=True)
    with pytest.raises(ValueError, match="does not divide tp_size 4"):
        _route(_mapping(4))


def test_non_mso_shape_still_notarget(env):
    env(t=4, enable_dep=True)
    with pytest.raises(_load.NoTarget):
        routing.route(types.SimpleNamespace(**dict(_SHAPE, hidden_size=4096)), _mapping(8), _SM107, None)
