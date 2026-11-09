# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hybrid target's group view: a real ``Mapping(tp=4, pp=G)`` with ``pp`` hidden, for every rank of DP1/2/4 x TP4.

CPU only. What the TEP machinery reads off it must scope to the rank's attention-DP group: ``tp_group`` (the
agreements' ``Create_group``), ``pp_rank`` (the MNNVL workspaces' ``Split`` colour), ``is_multi_node`` (fabric
handles), and it must survive the copies a model config goes through.
"""

from __future__ import annotations

import copy
import pickle
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch import adp_groups
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    group_view,
)
from tensorrt_llm._torch.models.modeling_musespark_open import adp_group_mapping
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

LAYOUTS = [(1, 4), (2, 8), (4, 16)]
CASES = [(groups, world, rank) for groups, world in LAYOUTS for rank in range(world)]


def adp_mapping(world, rank, gpus_per_node=4):
    return Mapping(
        world_size=world,
        rank=rank,
        gpus_per_node=gpus_per_node,
        tp_size=world,
        moe_ep_size=world,
        enable_attention_dp=True,
    )


@pytest.mark.parametrize("groups,world,rank", CASES)
def test_view_scopes_to_the_group(groups, world, rank):
    view = group_view.group_mapping(adp_mapping(world, rank))
    first = (rank // 4) * 4
    assert list(view.tp_group) == list(range(first, first + 4))
    assert view.tp_rank == rank % 4 and view.tp_size == 4
    # The MNNVL workspace Split colour (distributed/ops.py _get_mnnvl_workspace_comm) is the group index.
    assert view.pp_rank * view.cp_size + view.cp_rank == rank // 4
    assert view.pp_size == groups
    # pp hidden from the model.
    assert not view.has_pp() and view.is_first_pp_rank() and view.is_last_pp_rank()
    assert not view.is_second_last_pp_rank()
    assert view.pp_layers(62) == list(range(62))
    assert not view.enable_attention_dp
    # One tray per group on GB300 NVL72 (4 GPUs per node): no fabric handles.
    assert not view.is_multi_node()
    assert view.rank == rank and view.world_size == world


@pytest.mark.parametrize("groups,world,rank", CASES)
def test_view_matches_the_builtin_group_mappings(groups, world, rank, monkeypatch):
    """Same ranks as H0's o_proj sub-mapping layout (adp_group_mapping) and adp_groups.group_world_ranks."""
    monkeypatch.setenv(adp_groups.ENV, "4")
    world_mapping = adp_mapping(world, rank)
    view = group_view.group_mapping(world_mapping)
    builtin = adp_group_mapping(world_mapping, 4)
    assert list(view.tp_group) == list(builtin.tp_group) == adp_groups.group_world_ranks(world_mapping)
    assert view == builtin  # equal fields: one Distributed / workspace cache entry for both


@pytest.mark.parametrize("gpus_per_node,multi", [(4, False), (8, False), (2, True)])
def test_is_multi_node_means_the_group_spans_nodes(gpus_per_node, multi):
    view = group_view.group_mapping(adp_mapping(8, 5, gpus_per_node=gpus_per_node))
    assert view.is_multi_node() is multi
    # The plain mapping's notion (world > gpus_per_node) differs at DP2 on trays of 4.
    assert Mapping(world_size=8, rank=5, gpus_per_node=4, tp_size=4, pp_size=2).is_multi_node()


@pytest.mark.parametrize("rank", [0, 6])
def test_copies_keep_the_class(rank):
    view = group_view.group_mapping(adp_mapping(8, rank))
    for copied in (copy.deepcopy(view), pickle.loads(pickle.dumps(view)), copy.copy(view)):
        assert type(copied) is type(view)
        assert not copied.has_pp() and list(copied.tp_group) == list(view.tp_group)
        assert copied.pp_rank == view.pp_rank and copied == view and hash(copied) == hash(view)
    assert type(view).__module__ == group_view.__name__
    assert getattr(group_view, type(view).__name__) is type(view)


def test_view_is_hashable_for_the_distributed_cache():
    views = {group_view.group_mapping(adp_mapping(8, r)) for r in range(8)}
    assert len(views) == 8


def test_hyb_plan_and_mismatch():
    plan = group_view.hyb_plan(SimpleNamespace(world_size=8, rank=6))
    assert plan == group_view.HybPlan(8, 4, 2, 1, 2, (4, 5, 6, 7))
    assert group_view.plan_mismatch(plan, 4) is None
    assert "spans 2 nodes" in group_view.plan_mismatch(plan, 2)
    assert "8 groups" in group_view.plan_mismatch(group_view.hyb_plan(SimpleNamespace(world_size=32, rank=0)))
    assert "not a multiple" in group_view.plan_mismatch(group_view.hyb_plan(SimpleNamespace(world_size=6, rank=0)))


def test_describe_names_the_group():
    text = group_view.describe(group_view.group_mapping(adp_mapping(16, 9)))
    assert "group 2 of 4" in text and "tp_group [8, 9, 10, 11]" in text and "is_multi_node False" in text
