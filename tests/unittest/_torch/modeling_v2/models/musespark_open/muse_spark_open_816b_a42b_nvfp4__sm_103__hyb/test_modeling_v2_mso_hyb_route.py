# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where an attention-DP-groups deployment of Muse Spark Open lands with the hybrid target (H3 S0). CPU only, no torch.

``routing._hybrid`` (checked after TEP, before DEP) returns the hybrid target only when it is opted in
(``TRTLLM_MSO_ENABLE_HYB=1``, ``TRTLLM_MSO_DISABLE_HYB=1`` wins), on sm103 or on sm107 with
``MUSESPARK_OPEN_SM107_FUSED_KERNELS=1`` (sm107 port), for the MSO shape, groups of 4 ranks,
1, 2 or 4 groups, DPxTP4-EP(4G). Otherwise NoTarget, and with the switch unset the NoTarget text is exactly the one
from before the target existed (the default-off guarantee).
"""

from __future__ import annotations

import re
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mso_hyb_load as _load  # noqa: E402

pytestmark = pytest.mark.cpu_only

routing, engagement, switches, group_view, hyb_levers, dep_switches = _load.load()

ENV = "TRTLLM_ADPTP_ATTN_TP"
FUSED = "MUSESPARK_OPEN_SM107_FUSED_KERNELS"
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
SM103, SM107, SM90 = (10, 3), (10, 7), (9, 0)
# The NoTarget text of the default-off hybrid branch, which the default-off route must keep verbatim.
_BASE_TEXT = (
    "attention-DP groups of {t} ranks (TRTLLM_ADPTP_ATTN_TP) over ws={ws} tp={ws} moe_ep={ws}: no musespark_open "
    "target serves grouped attention DP yet; the built-in MuseSparkOpen implementation runs it"
)


def _mapping(world, adp=True, tp=None, moe_ep=None, moe_tp=1, pp=1, cp=1, rank=0):
    return types.SimpleNamespace(
        world_size=world,
        tp_size=world if tp is None else tp,
        moe_ep_size=world if moe_ep is None else moe_ep,
        moe_tp_size=moe_tp,
        pp_size=pp,
        cp_size=cp,
        rank=rank,
        enable_attention_dp=adp,
        enable_lm_head_tp_in_adp=False,
    )


@pytest.fixture
def env(monkeypatch):
    """``env(t=None, hyb=False, disable_hyb=False, dep=False, fused=None)``; ``fused`` is the value of
    ``MUSESPARK_OPEN_SM107_FUSED_KERNELS`` (None: unset)."""

    def set_(t=None, hyb=False, disable_hyb=False, dep=False, fused=None):
        if t is None:
            monkeypatch.delenv(ENV, raising=False)
        else:
            monkeypatch.setenv(ENV, str(t))
        if fused is None:
            monkeypatch.delenv(FUSED, raising=False)
        else:
            monkeypatch.setenv(FUSED, fused)
        monkeypatch.delenv("TRTLLM_M31_ADPTP_ATTN_TP", raising=False)
        monkeypatch.setattr(switches, "_ENABLED", frozenset({"HYB"} if hyb else ()))
        monkeypatch.setattr(switches, "_DISABLED", frozenset({"HYB"} if disable_hyb else ()))
        monkeypatch.setattr(dep_switches, "_ENABLED", frozenset({"DEP"} if dep else ()))
        monkeypatch.setattr(dep_switches, "_DISABLED", frozenset())

    set_()
    return set_


def _route(mapping, sm=SM103, shape=None):
    return routing.route(types.SimpleNamespace(**(shape or _SHAPE)), mapping, sm, None)


# ------------------------------------------------------------------------------------------------- served
@pytest.mark.parametrize("world", [4, 8, 16])
def test_opted_in_dp_tp4_routes_to_the_hybrid_target(env, world):
    env(t=4, hyb=True)
    assert _route(_mapping(world)).__name__ == _load.HYB_CLASS


def test_opted_in_hybrid_precedes_dep(env):
    env(t=4, hyb=True, dep=True)
    assert _route(_mapping(8), sm=SM103).__name__ == _load.HYB_CLASS


# ---------------------------------------------------------------------------------- sm107 port (review V1/V2)
@pytest.mark.parametrize("world", [4, 8, 16])
@pytest.mark.parametrize("fused", ["1", "true", " ON ", "yes"])
def test_opted_in_sm107_with_fused_kernels_routes_to_the_hybrid_target(env, world, fused):
    env(t=4, hyb=True, fused=fused)
    assert _route(_mapping(world), sm=SM107).__name__ == _load.HYB_CLASS
    assert engagement.refusal(_mapping(world), SM107, True) is None


@pytest.mark.parametrize("fused", [None, "0", "", "off", "2"])
def test_opted_in_sm107_without_fused_kernels_keeps_the_builtin(env, fused):
    """Review V2: the (107, 4) composition needs the built-in fused kernels; without them the built-in runs it."""
    env(t=4, hyb=True, fused=fused)
    with pytest.raises(_load.NoTarget, match="the hybrid target declines: sm107 without"):
        _route(_mapping(8), sm=SM107)


def test_opted_in_sm107_hybrid_precedes_dep(env):
    env(t=4, hyb=True, dep=True, fused="1")
    assert _route(_mapping(8), sm=SM107).__name__ == _load.HYB_CLASS


@pytest.mark.parametrize("world", [4, 8, 16])
def test_switch_unset_on_sm107_with_fused_kernels_keeps_the_builtin_refusal(env, world):
    env(t=4, fused="1")
    with pytest.raises(_load.NoTarget) as raised:
        _route(_mapping(world), sm=SM107)
    assert str(raised.value) == _BASE_TEXT.format(t=4, ws=world)


def test_sm107_other_refusals_still_apply(env):
    env(t=4, hyb=True, fused="1")
    with pytest.raises(_load.NoTarget, match="8 groups; served: 1, 2, 4"):
        _route(_mapping(32), sm=SM107)
    with pytest.raises(_load.NoTarget, match="not DPxTP4-EP8"):
        _route(_mapping(8, moe_ep=4), sm=SM107)


def test_hyb_sms_and_fused_reader():
    assert engagement.HYB_SMS == (SM103, SM107)
    assert engagement.sm107_fused_kernels({FUSED: "1"}) and not engagement.sm107_fused_kernels({})
    assert not engagement.sm107_fused_kernels({FUSED: "maybe"})  # read as the built-in model reads it


# ------------------------------------------------------------------------------------------- default off
@pytest.mark.parametrize("world", [4, 8, 16, 32])
@pytest.mark.parametrize("sm", [SM103, SM107])
@pytest.mark.parametrize("dep", [False, True])
def test_switch_unset_keeps_the_exact_builtin_refusal(env, world, sm, dep):
    env(t=4, dep=dep)
    with pytest.raises(_load.NoTarget) as raised:
        _route(_mapping(world), sm=sm)
    assert str(raised.value) == _BASE_TEXT.format(t=4, ws=world)


@pytest.mark.parametrize("t", [2, 8])
def test_switch_unset_other_group_sizes_keep_the_builtin_refusal(env, t):
    env(t=t)
    with pytest.raises(_load.NoTarget) as raised:
        _route(_mapping(32))
    assert str(raised.value) == _BASE_TEXT.format(t=t, ws=32)


def test_disable_wins_over_enable(env):
    env(t=4, hyb=True, disable_hyb=True)
    with pytest.raises(_load.NoTarget) as raised:
        _route(_mapping(8))
    assert str(raised.value) == _BASE_TEXT.format(t=4, ws=8)


@pytest.mark.parametrize("value", ["maybe", "2", "enable"])
def test_switch_typo_raises(value):
    with pytest.raises(ValueError, match="TRTLLM_MSO_ENABLE_HYB"):
        switches.read({"TRTLLM_MSO_ENABLE_HYB": value}, switches.ENABLE_PREFIX)


@pytest.mark.parametrize("value,on", [("1", True), ("on", True), ("0", False), ("", False), (" off ", False)])
def test_switch_values(value, on):
    assert ("HYB" in switches.read({"TRTLLM_MSO_ENABLE_HYB": value}, switches.ENABLE_PREFIX)) is on


# ------------------------------------------------------------------------------------------ refusals (on)
@pytest.mark.parametrize(
    "sm,why",
    [
        (SM107, "sm107 without MUSESPARK_OPEN_SM107_FUSED_KERNELS=1"),
        (SM90, "sm90 not in the hybrid target's GPUs (sm103, sm107)"),
    ],
)
def test_opted_in_other_gpus_refused(env, sm, why):
    env(t=4, hyb=True)
    with pytest.raises(_load.NoTarget, match=re.escape(why)):
        _route(_mapping(8), sm=sm)


def test_opted_in_other_shape_refused(env):
    env(t=4, hyb=True)
    with pytest.raises(_load.NoTarget, match="not Muse-Spark-Open-816B-A42B"):
        _route(_mapping(8), shape=dict(_SHAPE, num_hidden_layers=61))


@pytest.mark.parametrize("t", [2, 8])
def test_opted_in_other_group_size_refused(env, t):
    env(t=t, hyb=True)
    with pytest.raises(_load.NoTarget, match=f"attention TP {t} per group; the target is written for TP4 groups"):
        _route(_mapping(16))


def test_opted_in_eight_groups_refused(env):
    env(t=4, hyb=True)
    with pytest.raises(_load.NoTarget, match="8 groups; served: 1, 2, 4"):
        _route(_mapping(32))


@pytest.mark.parametrize(
    "kwargs",
    [dict(moe_ep=4), dict(moe_tp=2, moe_ep=4)],
)
def test_opted_in_other_parallel_layout_refused(env, kwargs):
    env(t=4, hyb=True)
    with pytest.raises(_load.NoTarget, match="not DPxTP4-EP8"):
        _route(_mapping(8, **kwargs))


def test_refusal_order_reports_the_first_failure(env):
    env(t=8, hyb=True)
    # sm, shape and group size all fail: the GPU is named first.
    why = engagement.refusal(_mapping(32), SM90, False)
    assert why.startswith("sm90 not in")
    assert engagement.refusal(_mapping(32), SM103, False) == "not Muse-Spark-Open-816B-A42B"


def test_refusal_is_the_opt_in_text_when_unset(env):
    env(t=4)
    assert engagement.refusal(_mapping(8), SM103, True) == routing._HYB_OPT_IN


def test_refusal_none_when_served(env):
    env(t=4, hyb=True)
    for world in (4, 8, 16):
        assert engagement.refusal(_mapping(world), SM103, True) is None


# ------------------------------------------------------------------------------------- unchanged routes
def test_malformed_group_switch_still_raises(env):
    env(t="four", hyb=True)
    with pytest.raises(ValueError, match="not an integer"):
        _route(_mapping(8))


@pytest.mark.parametrize("hyb", [False, True])
@pytest.mark.parametrize("world", [4, 8])
def test_tep_route_unchanged(env, hyb, world):
    env(t=4, hyb=hyb)
    assert _route(_mapping(world, adp=False)).__name__ == _load.TEP_CLASS


@pytest.mark.parametrize("hyb", [False, True])
def test_dep_route_unchanged_without_groups(env, hyb):
    env(t=None, hyb=hyb, dep=True)
    assert _route(_mapping(8), sm=SM107).__name__ == _load.DEP_CLASS
    with pytest.raises(_load.NoTarget, match="compute capability"):
        _route(_mapping(8), sm=SM103)


def test_dep_still_refuses_grouped_mappings(env):
    env(t=4, hyb=True, dep=True)
    from importlib import import_module

    dep_engagement = import_module(f"{_load.FAMILY}.{_load.DEP}.engagement")
    assert not dep_engagement.is_dep(_mapping(8))
    # On sm107 a grouped mapping is still not DEP: the hybrid target declines (sm), the built-in runs it.
    with pytest.raises(_load.NoTarget, match="the hybrid target declines: sm107"):
        _route(_mapping(8), sm=SM107)


def test_is_hyb_matches_routing(env):
    env(t=4)
    assert engagement.is_hyb(_mapping(8)) and routing._hybrid(_mapping(8))
    assert not engagement.is_hyb(_mapping(8, adp=False))
    env(t=None)
    assert not engagement.is_hyb(_mapping(8))


def test_group_arithmetic_torch_free():
    plan = group_view.hyb_plan(_mapping(16, rank=9))
    assert (plan.groups, plan.group, plan.attn_tp_rank, plan.group_ranks) == (4, 2, 1, (8, 9, 10, 11))
    assert group_view.plan_mismatch(plan, gpus_per_node=4) is None
    assert "spans 2 nodes" in group_view.plan_mismatch(plan, gpus_per_node=2)
    assert "8 groups" in group_view.plan_mismatch(group_view.hyb_plan(_mapping(32, rank=0)))
    assert "TP4 groups" in group_view.plan_mismatch(group_view.hyb_plan(_mapping(8), attn_tp=2))


# ------------------------------------------------------------------------------- review F6 (switch scope)
def _malformed(monkeypatch, environ):
    """Read ``environ`` as the switches module does at import (``scan``) and install the result."""
    enabled, disabled, malformed = switches.scan(environ)
    monkeypatch.setattr(switches, "_ENABLED", enabled)
    monkeypatch.setattr(switches, "_DISABLED", disabled)
    monkeypatch.setattr(switches, "_MALFORMED", malformed)
    return malformed


def test_scan_reads_only_the_hybrid_items_and_never_raises():
    enabled, disabled, malformed = switches.scan(
        {
            "TRTLLM_MSO_ENABLE_HYB": "1",
            "TRTLLM_MSO_DISABLE_HYB_UNPOOL_ROWS": "yes",
            "TRTLLM_MSO_ENABLE_DEP": "maybe",  # another target's switch: not this module's
            "TRTLLM_MSO_DISABLE_DEP_PINS": "2",
            "TRTLLM_MSO_DISABLE_HYB_ROUTER_OVERLAP": "tru",
            "TRTLLM_MSO_ENABLE_HYBRID": "1",  # not an item id
        }
    )
    assert enabled == {"HYB"} and disabled == {"HYB_UNPOOL_ROWS"}
    assert set(malformed) == {"TRTLLM_MSO_DISABLE_HYB_ROUTER_OVERLAP"}
    assert "expected 1 / true" in malformed["TRTLLM_MSO_DISABLE_HYB_ROUTER_OVERLAP"]


def test_items_are_the_read_ids():
    assert switches.ITEMS == {
        "HYB",
        "HYB_ROUTER_OVERLAP",
        "HYB_WIDE_HOP",
        "HYB_UNPOOL_ROWS",
        "HYB_DRAFTER_TP",
        "HYB_DRAFTER_CONV",
        "HYB_EXPERT_PLACEMENT",
        "HYB_FINALIZE_INTO_COMBINE",
        "HYB_VOCAB_HEAD",
        "HYB_GLUE",
        "HYB_GLUE_FIN",
        "HYB_GLUE_SCALES",
        "HYB_GLUE_UNPOOL",
        "HYB_GLUE_POOL",
        "HYB_DRAFT_TOPK",
        "HYB_SPLIT_SAMPLER",
    }
    assert not hasattr(switches, "HYB_PAD_MASK")  # the dead switch is gone


@pytest.mark.parametrize(
    "bad",
    [
        {"TRTLLM_MSO_ENABLE_DEP": "maybe"},
        {"TRTLLM_MSO_DISABLE_DEP": "2"},
        {"TRTLLM_MSO_DISABLE_HYB_ROUTER_OVERLAP": "tru"},
        {"TRTLLM_MSO_DISABLE_HYB_UNPOOL_ROWS": "x", "TRTLLM_MSO_ENABLE_HYB_WIDE_HOP": "?"},
    ],
)
def test_malformed_switches_never_break_a_grouped_route_when_the_hybrid_is_off(env, monkeypatch, bad):
    """F6: the default-off route keeps the exact built-in refusal whatever other TRTLLM_MSO_* variable is malformed."""
    env(t=4)
    _malformed(monkeypatch, bad)
    with pytest.raises(_load.NoTarget) as raised:
        _route(_mapping(8))
    assert str(raised.value) == _BASE_TEXT.format(t=4, ws=8)


def test_malformed_item_switch_does_not_change_the_opted_in_route(env, monkeypatch):
    """Routing reads the opt-in pair only; a malformed item switch raises when the target is built (check_items)."""
    env(t=4)
    _malformed(monkeypatch, {"TRTLLM_MSO_ENABLE_HYB": "1", "TRTLLM_MSO_DISABLE_HYB_UNPOOL_ROWS": "maybe"})
    assert _route(_mapping(8)).__name__ == _load.HYB_CLASS
    with pytest.raises(ValueError, match="TRTLLM_MSO_DISABLE_HYB_UNPOOL_ROWS"):
        switches.check_items()
    with pytest.raises(ValueError, match="TRTLLM_MSO_DISABLE_HYB_UNPOOL_ROWS"):
        switches.disabled(switches.HYB_UNPOOL_ROWS)
    assert switches.disabled(switches.HYB_WIDE_HOP) is False


@pytest.mark.parametrize("name", ["TRTLLM_MSO_ENABLE_HYB", "TRTLLM_MSO_DISABLE_HYB"])
def test_typo_in_the_opt_in_pair_still_fails_loudly(env, monkeypatch, name):
    env(t=4)
    _malformed(monkeypatch, {name: "maybe"})
    with pytest.raises(ValueError, match=name):
        _route(_mapping(8))


# ------------------------------------------------------------------------------- review G6 (unknown names)
def test_unknown_hybrid_names_are_listed():
    names = switches.unknown_items(
        {
            "TRTLLM_MSO_DISABLE_HYB_UNPOOL_ROW": "1",  # misspelled kill switch
            "TRTLLM_MSO_ENABLE_HYBRID": "1",
            "TRTLLM_MSO_DISABLE_HYB_WIDE_HOP": "1",  # known
            "TRTLLM_MSO_ENABLE_HYB": "1",  # known
            "TRTLLM_MSO_ENABLE_DEP": "1",  # another target's
            "TRTLLM_MSO_DISABLE_HYB_UNPOOL_ROWS": "maybe",  # known (malformed is check_items' business)
        }
    )
    assert names == ("TRTLLM_MSO_DISABLE_HYB_UNPOOL_ROW", "TRTLLM_MSO_ENABLE_HYBRID")
    assert switches.unknown_items({}) == ()


def test_unknown_names_never_change_the_route(env, monkeypatch):
    env(t=4)
    monkeypatch.setattr(switches, "_UNKNOWN", ("TRTLLM_MSO_DISABLE_HYB_UNPOOL_ROW",))
    with pytest.raises(_load.NoTarget) as raised:
        _route(_mapping(8))
    assert str(raised.value) == _BASE_TEXT.format(t=4, ws=8)
    assert switches.unknown() == ("TRTLLM_MSO_DISABLE_HYB_UNPOOL_ROW",)


def test_check_items_clean_by_default(monkeypatch):
    _malformed(monkeypatch, {"TRTLLM_MSO_ENABLE_DEP": "maybe"})
    switches.check_items()
