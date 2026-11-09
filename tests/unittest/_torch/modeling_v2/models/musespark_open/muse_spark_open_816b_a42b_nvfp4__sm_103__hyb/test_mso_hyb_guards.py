# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hybrid target's guards. CPU only.

* B2: the built-in Attention refuses a skipped o_proj all-reduce under groups (review B1) unless the post-attention
  hop install marked it ``_group_join`` after checking that the hop's ranks are the o_proj's group.
* B3: no S0 lever builds a collective transport lazily; the hybrid targets refuse an arming object that would.
* Router 5a (S0b): the built-in MoE's two-stream prepare on EP layers, armed by the hybrid shell, off by default.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    levers as hyb_levers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    modeling as hyb,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    switches as hyb_switches,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep import (  # noqa: E501
    dispatch,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep import (  # noqa: E501
    layers as tep_layers,
)
from tensorrt_llm._torch.models import modeling_musespark_open as builtin

# The review suite's Attention builders (stubbed projections, real guard).
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "executor"))
import test_adptp_review as _review  # noqa: E402
from test_adptp_review import adp_mapping, clean_env, grouped  # noqa: E402,F401

pytestmark = pytest.mark.cpu_only


def _layer(rank, o_ranks, grouped_attn=True):
    attention = SimpleNamespace(
        layer_idx=rank,
        _adp_grouped=grouped_attn,
        o_proj=SimpleNamespace(mapping=SimpleNamespace(tp_group=list(o_ranks))),
    )
    return SimpleNamespace(self_attn=attention)


# -------------------------------------------------------------------------------------------------- B2
def test_join_groups_returns_the_grouped_attentions_when_the_ranks_match():
    model = SimpleNamespace(layers=[_layer(i, [4, 5, 6, 7]) for i in range(3)])
    assert len(tep_layers._join_groups(model, [4, 5, 6, 7])) == 3


def test_join_groups_refuses_a_hop_over_other_ranks():
    model = SimpleNamespace(layers=[_layer(0, [4, 5, 6, 7]), _layer(1, [0, 1, 2, 3])])
    with pytest.raises(ValueError, match="layer 1's o_proj reduces over ranks \\[0, 1, 2, 3\\]"):
        tep_layers._join_groups(model, [4, 5, 6, 7])


def test_join_groups_changes_nothing_without_groups():
    """TEP: no attention is grouped, whatever the ranks."""
    model = SimpleNamespace(layers=[_layer(0, [0, 1, 2, 3, 4, 5, 6, 7], grouped_attn=False)])
    assert tep_layers._join_groups(model, [0, 1]) == []


class TestGroupJoinGuard:
    guard = _review.TestAttentionGuard()

    def test_unset_still_refuses(self, grouped):
        attn = self.guard._attention(adp_mapping(2))
        assert not getattr(attn, "_group_join", False)
        with pytest.raises(RuntimeError, match="disabled the attention output all-reduce"):
            self.guard._forward(attn, False)

    def test_group_join_lets_the_hop_take_the_partial(self, grouped):
        attn = self.guard._attention(adp_mapping(2))
        attn._group_join = True
        calls = self.guard._forward(attn, False)
        assert len(calls) == 1 and not calls[0].enable_allreduce
        assert len(self.guard._forward(attn, True)) == 1

    def test_hop_ranks_are_the_built_attention_group(self, grouped):
        """The o_proj group of a real grouped Attention is what _join_groups compares against."""
        attn = self.guard._attention(adp_mapping(6))
        model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)])
        assert tep_layers._join_groups(model, [4, 5, 6, 7]) == [attn]
        with pytest.raises(ValueError):
            tep_layers._join_groups(model, [0, 1, 2, 3])


# -------------------------------------------------------------------------------------------------- B3
def test_no_s0_lever_builds_lazily():
    assert not hyb_levers.HYB_S0_LEVERS & hyb_levers.LAZY_COLLECTIVE_LEVERS
    for composition in hyb.hyb_compositions().values():
        # S1b serves the multi-request hop only with its transport built at load.
        assert composition.served & hyb_levers.LAZY_COLLECTIVE_LEVERS <= hyb_levers.BUILT_AT_LOAD


def _core(**armed):
    plan = dispatch.plan_of("preattn_prep")
    core = SimpleNamespace(_plan=plan, _layer_kwargs={}, **armed)
    return core


def test_hyb_decode_target_refuses_a_lazy_transport():
    hyb.DecodeTarget(_core())
    with pytest.raises(ValueError, match="B3"):
        hyb.DecodeTarget(_core(_wide_hop=SimpleNamespace(wide_factory=lambda: None, wide=None)))
    with pytest.raises(ValueError, match="projection_publish"):
        hyb.DecodeTarget(_core(_published_projections=object()))
    # S1b: the multi-request hop with its transport built at load (no factory left) is served.
    target = hyb.DecodeTarget(_core(_wide_hop=SimpleNamespace(wide_factory=None, wide=object())))
    assert target.wide_hop is not None and target.rows_unpool is None


def test_hyb_prefill_target_refuses_sequence_parallel(monkeypatch):
    target = hyb.PrefillTarget(_core())
    assert target.sequence_parallel is None
    monkeypatch.setattr(
        hyb._tep.PrefillTarget, "__init__", lambda self, core, sm=None: setattr(self, "sequence_parallel", object())
    )
    with pytest.raises(ValueError, match="row 19"):
        hyb.PrefillTarget(_core())


def test_split_count_flat_over_steps_needs_no_lazy_lever():
    """The CPU form of the B3 check: the only S0 arming objects DecodeTarget reads per step are the 8-row hop and
    the attention plans, whose transports exist from construction; the lazily-built ones are absent."""
    target = hyb.DecodeTarget(_core(_post_attn_hop=None))
    assert target.wide_hop is None and target.published_projections is None


# ------------------------------------------------------------------------------------- router 5a (S0b)
class _Rows:
    def __init__(self, rows, cuda=True):
        self.shape = (rows, 8192)
        self.is_cuda = cuda


def _moe(comm, armed, stream=True):
    moe = builtin.MuseSparkOpenMoE.__new__(builtin.MuseSparkOpenMoE)
    moe.__dict__.update(
        _prepare_stream=object() if stream else None,
        _prepare_overlap_max_tokens=128,
        _ep_prepare_overlap=armed,
        experts=SimpleNamespace(comm=comm),
    )
    return moe


@pytest.mark.parametrize(
    "comm,armed,rows,expected",
    [
        (None, False, 8, True),  # TEP / comm-less: unchanged
        (object(), False, 8, False),  # EP all-to-all: serial by default
        (object(), True, 8, True),  # the hybrid arms it
        (object(), True, 129, False),  # row limit unchanged
        (object(), True, 0, False),
    ],
)
def test_prepare_overlap_gate(comm, armed, rows, expected):
    assert builtin.MuseSparkOpenMoE._prepare_overlap(_moe(comm, armed), _Rows(rows)) is expected


def test_prepare_overlap_needs_a_stream_and_cuda():
    assert not builtin.MuseSparkOpenMoE._prepare_overlap(_moe(object(), True, stream=False), _Rows(8))
    assert not builtin.MuseSparkOpenMoE._prepare_overlap(_moe(object(), True), _Rows(8, cuda=False))


def test_builtin_default_is_off(monkeypatch):
    monkeypatch.delenv("MUSESPARK_OPEN_EP_PREPARE_OVERLAP", raising=False)
    assert builtin._ep_prepare_overlap_enabled() is False
    monkeypatch.setenv("MUSESPARK_OPEN_EP_PREPARE_OVERLAP", "1")
    assert builtin._ep_prepare_overlap_enabled() is True


def _text(n):
    layers = [SimpleNamespace(feed_forward=_moe(object(), False)) for _ in range(n)]
    return SimpleNamespace(layers=layers)


def test_hybrid_arms_every_moe_layer(monkeypatch):
    monkeypatch.setattr(hyb_switches, "_DISABLED", frozenset())
    text = _text(3)
    assert hyb.ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Hyb._arm_router_overlap(text) == 3
    assert all(layer.feed_forward._ep_prepare_overlap for layer in text.layers)


def test_kill_switch_keeps_the_builtin_serial_prepare(monkeypatch):
    monkeypatch.setattr(hyb_switches, "_DISABLED", frozenset({hyb_switches.HYB_ROUTER_OVERLAP}))
    text = _text(2)
    assert hyb.ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Hyb._arm_router_overlap(text) == 0
    assert not any(layer.feed_forward._ep_prepare_overlap for layer in text.layers)
