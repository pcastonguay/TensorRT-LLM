# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where a Muse Spark Open DEP deployment lands (routing.route), driven by synthetic configs. CPU only, no torch.

The DEP target takes attention DP over 4, 8, 16 or 32 sm107 ranks with the experts split over all of them, only with
``TRTLLM_MSO_ENABLE_DEP=1``; ``TRTLLM_MSO_DISABLE_DEP=1`` wins and keeps the built-in model (NoTarget). Every TEP
deployment routes as before, whatever the switches.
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
_SM107, _SM103 = (10, 7), (10, 3)


def _mapping(world, tp=None, ep=None, adp=True, moe_tp=1, pp=1, cp=1):
    return types.SimpleNamespace(
        world_size=world,
        tp_size=world if tp is None else tp,
        moe_ep_size=world if ep is None else ep,
        moe_tp_size=moe_tp,
        pp_size=pp,
        cp_size=cp,
        enable_attention_dp=adp,
    )


@pytest.fixture
def dep_switch(monkeypatch):
    """``dep_switch(enable=..., disable=...)``: patch the switch sets read at import for one case."""

    def set_(enable=False, disable=False):
        monkeypatch.setattr(switches, "_ENABLED", frozenset({"DEP"} if enable else ()))
        monkeypatch.setattr(switches, "_DISABLED", frozenset({"DEP"} if disable else ()))

    set_()
    return set_


def _route(mapping, sm=_SM107, **shape):
    config = types.SimpleNamespace(**dict(_SHAPE, **shape))
    return routing.route(config, mapping, sm, None)


@pytest.mark.parametrize("world", [4, 8, 16, 32])
def test_dep_routes_to_the_dep_target_when_enabled(dep_switch, world):
    dep_switch(enable=True)
    assert _route(_mapping(world)).__name__ == _load.DEP_CLASS


@pytest.mark.parametrize("world", [4, 8, 16, 32])
def test_dep_keeps_the_builtin_model_by_default(dep_switch, world):
    with pytest.raises(_load.NoTarget, match="DEP, opt-in"):
        _route(_mapping(world))


def test_the_kill_switch_wins_over_the_opt_in(dep_switch):
    dep_switch(enable=True, disable=True)
    with pytest.raises(_load.NoTarget):
        _route(_mapping(8))


def test_dep_on_sm103_is_not_routed(dep_switch):
    dep_switch(enable=True)
    with pytest.raises(_load.NoTarget):
        _route(_mapping(8), sm=_SM103)


@pytest.mark.parametrize(
    "mapping",
    [
        _mapping(2),  # DEP2 (a context-worker size)
        _mapping(64),  # beyond one clique
        _mapping(8, ep=4),  # experts not over every rank
        _mapping(8, moe_tp=2, ep=4),  # MoE TP x EP
        _mapping(8, pp=2),
        _mapping(8, cp=2),
    ],
    ids=["dep2", "dep64", "ep4-of-8", "moe-tp2", "pp2", "cp2"],
)
def test_other_attention_dp_layouts_are_not_routed(dep_switch, mapping):
    dep_switch(enable=True)
    with pytest.raises(_load.NoTarget):
        _route(mapping)


def test_another_checkpoint_shape_is_not_routed(dep_switch):
    dep_switch(enable=True)
    with pytest.raises(_load.NoTarget):
        _route(_mapping(8), num_hidden_layers=61)


@pytest.mark.parametrize("enable", [False, True])
@pytest.mark.parametrize("sm", [_SM103, _SM107])
@pytest.mark.parametrize("world", [4, 8])
def test_tep_routes_as_before(dep_switch, enable, sm, world):
    dep_switch(enable=enable)
    assert _route(_mapping(world, adp=False), sm=sm).__name__ == _load.tep_class(sm)


def test_route_and_target_agree_on_the_topology():
    """The route's topology test is the target's (``engagement.is_dep``), not a copy."""
    assert routing._dep(_mapping(16)) is True
    assert routing._dep(_mapping(16, adp=False)) is False
    assert engagement.DEP_SIZES == (4, 8, 16, 32)
