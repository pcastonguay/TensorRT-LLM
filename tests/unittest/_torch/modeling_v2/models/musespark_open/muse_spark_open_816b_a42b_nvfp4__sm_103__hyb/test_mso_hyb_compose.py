# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hybrid target's S0 plan: the TEP (sm103, 4) composition on the group view, cut to the S0 allowlist, agreed
over the group and over the attention-DP world (B4). CPU only: the TP agreements run on a stubbed ``Distributed``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch._experimental.modeling_v2._router_index import ModelingV2Mode
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    group_view,
)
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
    levers as tep_levers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.modeling import (  # noqa: E501
    TARGET_PATHS,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

SM103 = (10, 3)
#: The S0 plan on sm103 with the MNNVL o_proj all-reduce: the (103, 4) composition's allowlisted levers whose every
#: dependency is allowlisted too. boundary_early_release / capture_fold need projection_gathers (row 17-18) and
#: batch_dense_gemms needs boundary_early_release, so the attention edge (row 12) is empty in S0.
S0_SM103 = frozenset(
    {
        "preattn_prep",
        "context_prep",
        "swa_paged_decode",
        "swa_block",
        "full_attention_prep_append",
        "full_attention_split_kv",
        "full_attention_prep_fold",
        "multi_request_split_kv",
        "multi_request_prep_append",
        "decode_kv_splits",
        "dense_gemms",
        "post_attention_hop",
    }
)


def adp_mapping(world, rank=0):
    return Mapping(
        world_size=world, rank=rank, gpus_per_node=4, tp_size=world, moe_ep_size=world, enable_attention_dp=True
    )


class _Group:
    """One TP group of the stubbed ``Distributed``: every rank lists ``items`` unless ``others`` rewrites them."""

    def __init__(self, size, others=None):
        self.size, self.others, self.calls = size, others, 0

    def tp_allgather(self, items, small_payload=False):
        self.calls += 1
        rewrite = self.others or (lambda rank, listed: listed)
        return [list(items)] + [rewrite(rank, list(items)) for rank in range(1, self.size)]


#: #21754 split the TEP target: the sm103 one has no (107, 4) composition, so the hybrid on sm107 needs the retarget
#: onto sm_107__tep. Until then its sm107 tests cannot run on this tree.
_VR_RETARGET = pytest.mark.skip(reason="hybrid on sm107 needs the retarget onto sm_107__tep (#21754)")
_PRE_SPLIT_SM107_ONLY = frozenset({"context_fp8_attn_gather", "context_fp8_dense", "drafter_fc_early_fork", "drafter_fc_inbox", "drafter_kv_side_chain", "drafter_preamble_from_commit", "head_multimem_gather", "head_sampler_coop_fold", "incremental_block_offsets", "step_loop_on_execution_stream", "wide_direct_transports", "wide_finalize_transport", "wide_persistent_experts", "wide_prologue", "wide_router_per_row", "windowed_commit_parallel", "wide_swa_block", "wide_full_attention", "wide_dense_gemms", "wide_post_attention_hop", "attention_output_into_hop", "wide_oproj_publish", "packed_prep_append", "mixed_step_gen_rows"})


@pytest.fixture
def distributed(monkeypatch):
    """``dispatch.Distributed.get(mapping)``: a ``_Group`` per TP size (recorded), optionally rewriting other ranks."""
    groups = {}
    rewrite = {}

    class _Distributed:
        @staticmethod
        def get(mapping):
            size = int(mapping.tp_size)
            return groups.setdefault(size, _Group(size, rewrite.get(size)))

    monkeypatch.setattr(dispatch, "Distributed", _Distributed)
    return SimpleNamespace(groups=groups, rewrite=rewrite)


@pytest.fixture
def composable(monkeypatch):
    """A deployment compose accepts: DFlash K=7, NVFP4, preconditions met (structural facts only)."""
    monkeypatch.setattr(dispatch, "dflash_linear", lambda spec: True)
    monkeypatch.setattr(dispatch, "nvfp4_checkpoint", lambda cfg: True)
    monkeypatch.setattr(dispatch, "missing_preconditions", lambda *args: [])
    return SimpleNamespace(mapping=adp_mapping(8, 5), spec_config=None, quant_config=None)


#: S1 adds the multi-request post-attention hop (S1b, row 11), on by default inside the target.
S1_SM103 = frozenset({"multi_request_post_attention_hop"})
SERVED_SM103 = S0_SM103 | S1_SM103


# ------------------------------------------------------------------------------------------- the lever set
def test_s0_served_set_on_sm103():
    base = TARGET_PATHS[(103, 4)].served
    assert hyb_levers.served(base, dispatch.DEPENDS_ON, s1=()) == S0_SM103
    assert hyb.hyb_compositions(s1=())[(103, 4)].served == S0_SM103
    # #21754: the sm103 TEP target carries no (107, 4) composition, so the hybrid serves sm103 only here.
    assert set(hyb.hyb_compositions()) == {(103, 4)}


def test_s1_served_set_on_sm103_by_default(monkeypatch):
    monkeypatch.setattr(hyb_switches, "_DISABLED", frozenset())
    base = TARGET_PATHS[(103, 4)].served
    assert hyb_levers.served(base, dispatch.DEPENDS_ON) == SERVED_SM103
    assert hyb.s1_levers() == S1_SM103
    assert hyb.hyb_compositions()[(103, 4)].served == SERVED_SM103


def test_s1b_kill_switch_drops_the_multi_request_hop(monkeypatch):
    monkeypatch.setattr(hyb_switches, "_DISABLED", frozenset({hyb_switches.HYB_WIDE_HOP}))
    assert hyb.s1_levers() == frozenset()
    assert hyb.hyb_compositions()[(103, 4)].served == S0_SM103
    why = hyb_levers.left_out(TARGET_PATHS[(103, 4)].served, dispatch.DEPENDS_ON, s1=hyb.s1_levers())
    assert "TRTLLM_MSO_DISABLE_HYB_WIDE_HOP" in why["multi_request_post_attention_hop"]


def test_s1_levers_must_be_s1():
    with pytest.raises(ValueError, match="not S1 levers"):
        hyb_levers.served(TARGET_PATHS[(103, 4)].served, dispatch.DEPENDS_ON, s1={"draft_head"})


def test_without_mnnvl_o_proj_the_hop_is_dropped():
    served = hyb.hyb_compositions(mnnvl_o_proj=False, s1=S1_SM103)[(103, 4)].served
    # The multi-request hop builds on the 8-row hop: it is dropped with it.
    assert served == S0_SM103 - {"post_attention_hop"}
    why = hyb_levers.left_out(TARGET_PATHS[(103, 4)].served, dispatch.DEPENDS_ON, mnnvl_o_proj=False)
    assert "MNNVL" in why["post_attention_hop"] and "MNNVL" in why["multi_request_post_attention_hop"]


def test_served_is_closed_and_inside_the_allowlist():
    for key in ((103, 4),):
        served = hyb_levers.served(TARGET_PATHS[key].served, dispatch.DEPENDS_ON)
        assert served <= hyb_levers.HYB_LEVERS
        assert dispatch.closure(served) == served
        # B3: the only lazily-building lever served is the one the hybrid builds at load.
        assert served & hyb_levers.LAZY_COLLECTIVE_LEVERS <= hyb_levers.BUILT_AT_LOAD
        assert not served & frozenset(hyb_levers.REFUSED)


def test_every_lever_left_out_has_a_reason():
    base = TARGET_PATHS[(103, 4)].served
    out = hyb_levers.left_out(base, dispatch.DEPENDS_ON)
    assert set(out) == set(base) - SERVED_SM103
    assert "multi_request_post_attention_hop" not in out
    assert "projection_gathers" in out["boundary_early_release"]
    assert "boundary_early_release" in out["batch_dense_gemms"]
    assert out["draft_head"].startswith("rows 15-16") and out["drafter_hops"].startswith("rows 13-14")
    assert out["finalize_transport"].startswith("rows 17-18") and out["context_sequence_parallel"].startswith("row 19")


def test_refused_names_are_registered_levers():
    # Names the pre-split shared registry had for sm107 only; the tip sm103 target never serves them.
    assert set(hyb_levers.REFUSED) - dispatch.FAST_PATH_NAMES <= _PRE_SPLIT_SM107_ONLY
    assert hyb_levers.HYB_LEVERS - dispatch.FAST_PATH_NAMES <= _PRE_SPLIT_SM107_ONLY
    assert not set(hyb_levers.REFUSED) & hyb_levers.HYB_LEVERS
    assert set(hyb_levers.S1_SWITCHED_OFF) == hyb_levers.HYB_S1_LEVERS


def test_switched_off_s1_knob_is_dropped_with_its_reason():
    kept, dropped = hyb_levers.filter_snapshot(
        {"MUSESPARK_OPEN_LEVER_MULTI_REQUEST_POST_ATTENTION_HOP": "on"},
        S0_SM103,
        dispatch.FAST_PATH_NAMES,
        tep_levers.PREFIX,
        tep_levers.SEP,
        require=False,
    )
    assert not kept and "TRTLLM_MSO_DISABLE_HYB_WIDE_HOP" in dropped[0]


# ------------------------------------------------------------------------------------- sm107 port (review V1)
SM107 = (10, 7)
#: The sm107 plan: the GB300-validated levers the (107, 4) composition serves (it has no decode_kv_splits).
SERVED_SM107 = SERVED_SM103 - {"decode_kv_splits"}
#: The (107, 4) levers the hybrid allowlist would admit but sm107 leaves out until each is validated under groups.
NOT_YET_ON_SM107 = frozenset(
    {
        "wide_swa_block",
        "wide_full_attention",
        "wide_dense_gemms",
        "wide_post_attention_hop",
        "attention_output_into_hop",
        "wide_oproj_publish",
        "packed_prep_append",
        "mixed_step_gen_rows",
    }
)


def test_gb300_validated_levers_are_exactly_the_sm103_plan(monkeypatch):
    """The pinned set is what ran on GB300: the (103, 4) composition cut to the hybrid allowlist (S0 + S1)."""
    monkeypatch.setattr(hyb_switches, "_DISABLED", frozenset())
    assert hyb_levers.GB300_VALIDATED_LEVERS == SERVED_SM103
    assert hyb_levers.served(TARGET_PATHS[(103, 4)].served, dispatch.DEPENDS_ON, sm=103) == SERVED_SM103
    assert hyb_levers.HYB_LEVERS_BY_SM[103] == hyb_levers.HYB_LEVERS


@_VR_RETARGET
def test_sm107_is_pinned_to_the_gb300_levers(monkeypatch):
    monkeypatch.setattr(hyb_switches, "_DISABLED", frozenset())
    base = TARGET_PATHS[(107, 4)].served
    served = hyb_levers.served(base, dispatch.DEPENDS_ON, sm=107)
    assert served == SERVED_SM107 and len(served) == 12
    assert hyb.hyb_compositions()[(107, 4)].served == SERVED_SM107
    # Without the per-SM cut the (107, 4) closure would admit the wide / direct-publish levers.
    assert hyb_levers.served(base, dispatch.DEPENDS_ON) - served == NOT_YET_ON_SM107
    assert "multi_request_post_attention_hop" in served and "wide_post_attention_hop" not in served
    # The SM107_FUSED_KERNELS precondition comes with the TEP composition.
    assert dispatch.SM107_FUSED_KERNELS in hyb.hyb_compositions()[(107, 4)].preconditions


@_VR_RETARGET
def test_sm107_s1b_kill_switch(monkeypatch):
    monkeypatch.setattr(hyb_switches, "_DISABLED", frozenset({hyb_switches.HYB_WIDE_HOP}))
    assert hyb.hyb_compositions()[(107, 4)].served == SERVED_SM107 - S1_SM103


@_VR_RETARGET
def test_sm107_left_out_names_the_pin():
    out = hyb_levers.left_out(TARGET_PATHS[(107, 4)].served, dispatch.DEPENDS_ON, sm=107)
    for name in NOT_YET_ON_SM107:
        assert out[name] == hyb_levers.NOT_VALIDATED_ON_SM.format(sm=107), (name, out[name])
    assert out["step_loop_on_execution_stream"].startswith("row 21")
    assert out["unpool_into_boundary"].startswith("rows 17-18")


@_VR_RETARGET
def test_sm107_wide_knob_dropped_under_auto_error_under_require():
    snapshot = {"MUSESPARK_OPEN_LEVER_WIDE_SWA_BLOCK": "on", "MUSESPARK_OPEN_LEVER_SWA_BLOCK": "on"}
    args = (SERVED_SM107, dispatch.FAST_PATH_NAMES, tep_levers.PREFIX, tep_levers.SEP)
    kept, dropped = hyb_levers.filter_snapshot(snapshot, *args, require=False, sm=107)
    assert kept == {"MUSESPARK_OPEN_LEVER_SWA_BLOCK": "on"}
    assert len(dropped) == 1 and "sm107" in dropped[0] and "GB300" in dropped[0]
    with pytest.raises(ValueError, match="WIDE_SWA_BLOCK"):
        hyb_levers.filter_snapshot(snapshot, *args, require=True, sm=107)


def test_allowlist_unknown_sm():
    assert hyb_levers.allowlist(None) == hyb_levers.HYB_LEVERS
    with pytest.raises(ValueError, match="sm90"):
        hyb_levers.allowlist(90)


@_VR_RETARGET
@pytest.mark.parametrize("world", [4, 8, 16])
def test_sm107_group_view_picks_the_107_tp4_composition(composable, world):
    view = group_view.group_mapping(adp_mapping(world, world - 1))
    viewed = dispatch.with_comm_mapping(composable, view)
    assert dispatch.composition(viewed, hyb.hyb_compositions(), SM107) == hyb.hyb_compositions()[(107, 4)]
    # The attention-DP world mapping (tp = world) finds none, as on sm103.
    assert dispatch.composition(composable, hyb.hyb_compositions(), SM107) is None


@_VR_RETARGET
def test_sm107_compose_on_the_group_view_plans_inside_the_pin(composable, distributed, monkeypatch):
    monkeypatch.setattr(hyb_switches, "_DISABLED", frozenset())
    view = group_view.group_mapping(adp_mapping(8, 5))
    plan = dispatch.compose(
        None,
        composable,
        ModelingV2Mode.AUTO,
        hyb.hyb_compositions(),
        SM107,
        max_batch_size=16,
        snapshot={},
        comm_mapping=view,
    )
    assert plan.paths and plan.paths <= SERVED_SM107
    assert plan.levers.deployment.tp == 4 and plan.levers.deployment.sm == 107
    assert set(distributed.groups) == {4}
    items = hyb.plan_items(plan, SM107)
    assert items[0].endswith("composition sm107 tp4")


# ------------------------------------------------------------------------------------------ knob filtering
def _filter(snapshot, require):
    return hyb_levers.filter_snapshot(
        snapshot, S0_SM103, dispatch.FAST_PATH_NAMES, tep_levers.PREFIX, tep_levers.SEP, require=require
    )


def test_knob_outside_s0_dropped_under_auto():
    snapshot = {
        "MUSESPARK_OPEN_LEVER_DRAFT_HEAD": "on",
        "MUSESPARK_OPEN_LEVER_FINALIZE_TWO_SHOT__MIN_ROWS": "96",
        "MUSESPARK_OPEN_LEVER_SWA_BLOCK": "off",
        "MUSESPARK_OPEN_LEVER__ROLE": "gen",
        "TRTLLM_KV_DEFER_CLOSE": "1",
    }
    kept, dropped = _filter(snapshot, require=False)
    assert kept == {
        "MUSESPARK_OPEN_LEVER_SWA_BLOCK": "off",
        "MUSESPARK_OPEN_LEVER__ROLE": "gen",
        "TRTLLM_KV_DEFER_CLOSE": "1",
    }
    assert len(dropped) == 2 and any("DRAFT_HEAD" in d and "rows 15-16" in d for d in dropped)


def test_knob_outside_s0_is_an_error_under_require():
    with pytest.raises(ValueError, match="MUSESPARK_OPEN_LEVER_DRAFT_HEAD=on"):
        _filter({"MUSESPARK_OPEN_LEVER_DRAFT_HEAD": "on"}, require=True)


def test_unknown_knob_left_for_compose():
    kept, dropped = _filter({"MUSESPARK_OPEN_LEVER_NOT_A_LEVER": "on"}, require=True)
    assert kept and not dropped


# --------------------------------------------------------------------------------------- compose on a view
def test_world_mapping_would_pick_the_two_tray_composition(composable):
    """The seam's reason: on the attention-DP world (tp 8 over two trays of 4) TEP's table keys (103, 8)."""
    assert dispatch.composition(composable, TARGET_PATHS, SM103) is TARGET_PATHS[(103, 8)]
    assert dispatch.composition(composable, hyb.hyb_compositions(), SM103) is None
    world16 = SimpleNamespace(mapping=adp_mapping(16, 3), spec_config=None, quant_config=None)
    assert dispatch.composition(world16, TARGET_PATHS, SM103) is None


@pytest.mark.parametrize("world", [4, 8, 16])
def test_group_view_picks_the_one_tray_tp4_composition(composable, world):
    view = group_view.group_mapping(adp_mapping(world, world - 1))
    viewed = dispatch.with_comm_mapping(composable, view)
    assert viewed.mapping is view and viewed.spec_config is None
    assert dispatch.composition(viewed, hyb.hyb_compositions(), SM103) == hyb.hyb_compositions()[(103, 4)]


def test_comm_mapping_view_is_read_only(composable):
    viewed = dispatch.with_comm_mapping(composable, "view")
    with pytest.raises(AttributeError, match="read-only"):
        viewed.mapping = None
    assert composable.mapping != "view"


def test_compose_on_the_group_view_plans_s0_agreed_over_the_group(composable, distributed):
    view = group_view.group_mapping(adp_mapping(8, 5))
    plan = dispatch.compose(
        None,
        composable,
        ModelingV2Mode.AUTO,
        hyb.hyb_compositions(),
        SM103,
        max_batch_size=16,
        snapshot={},
        comm_mapping=view,
    )
    assert plan.paths and plan.paths <= SERVED_SM103
    assert plan.levers.deployment.tp == 4 and plan.levers.deployment.sm == 103
    # One agreement, over the group's 4 ranks (not the world's 8).
    assert set(distributed.groups) == {4} and distributed.groups[4].calls == 1
    assert plan.rank0 is False  # tp_rank 1 in its group


def test_compose_without_the_view_finds_no_hybrid_composition(composable, distributed):
    plan = dispatch.compose(
        None, composable, ModelingV2Mode.AUTO, hyb.hyb_compositions(), SM103, snapshot={}
    )
    assert plan is dispatch.NO_PATHS
    with pytest.raises(ValueError, match="require"):
        dispatch.compose(None, composable, ModelingV2Mode.REQUIRE, hyb.hyb_compositions(), SM103, snapshot={})


# -------------------------------------------------------------------------------------------------- B4
def _plan(*names):
    return dispatch.plan_of(*names)


def test_world_agreement_clean(distributed):
    hyb.agree_world(adp_mapping(8, 0), _plan("preattn_prep"), SM103, None)
    assert distributed.groups[8].calls == 1


def test_world_agreement_one_group_disagrees(distributed):
    plan = _plan("preattn_prep", "dense_gemms")
    other = _plan("preattn_prep")
    distributed.rewrite[8] = lambda rank, items: hyb.plan_items(other, SM103) if rank >= 4 else items
    with pytest.raises(ValueError, match="groups disagree on the plan"):
        hyb.agree_world(adp_mapping(8, 0), plan, SM103, None)


def test_world_agreement_carries_a_compose_error(distributed):
    distributed.rewrite[8] = lambda rank, items: items + ["compose error: lever table: boom"] if rank == 6 else items
    with pytest.raises(ValueError, match="boom"):
        hyb.agree_world(adp_mapping(8, 0), _plan("preattn_prep"), SM103, None)


def test_world_agreement_raises_its_own_compose_error(distributed):
    with pytest.raises(ValueError, match="mine"):
        hyb.agree_world(adp_mapping(8, 0), dispatch.NO_PATHS, SM103, "mine")


def test_plan_items_name_the_composition_and_levers():
    items = hyb.plan_items(_plan("preattn_prep"), SM103)
    assert items[0].endswith("composition sm103 tp4") and "preattn_prep" in items[1]
    assert not any("S1d" in item for item in items)
    assert hyb.plan_items(_plan("preattn_prep"), SM103, True)[-1].endswith("S1d unpool_rows on")


def test_world_agreement_one_group_without_s1d(distributed):
    """B4 covers the S1d switch: a group that would not install the row-slice unpool raises on every rank."""
    plan = _plan("preattn_prep")
    distributed.rewrite[8] = lambda rank, items: hyb.plan_items(plan, SM103, False) if rank >= 4 else items
    with pytest.raises(ValueError, match="S1d unpool_rows"):
        hyb.agree_world(adp_mapping(8, 0), plan, SM103, None, True)
