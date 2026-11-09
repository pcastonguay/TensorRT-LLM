# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MSO hybrid target (H3 S0): the group view's communicators on one 4-GPU node (MPI, 4 ranks, real collectives).

The CPU tests (``test_mso_hyb_group_view.py``, ``test_mso_hyb_compose.py``) cover the view's arithmetic and the B4
agreement logic with stubbed collectives. These run what the target does at load over real MPI communicators:

* ``dispatch.agreed_union`` over the group view (the TEP installs' agreement, a TP all-gather whose communicator is the
  ``Split`` by the view's hidden pp rank = the group): every rank of a group gets exactly its group's items, never
  another group's (t = 2: two groups of two inside the node, so the colour really separates; t = 4: one group);
* ``agree_world`` (B4) over the attention-DP world mapping: agreement passes when every rank lists the same plan items,
  and raises on EVERY rank (not only the odd one) when one group lists a different item or one rank carries a compose
  error -- so no group is left waiting in a later world collective.
"""

import os
import pickle
import sys
import traceback

import cloudpickle
import pytest
import torch
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor

import tensorrt_llm
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

pytestmark = pytest.mark.threadleak(enabled=False)

WORLD = 4
HYB = "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb"
TEP = "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep"


def run_single_rank(world, func, *args):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        return func(world, rank, *args)
    except Exception:
        traceback.print_exc()
        raise


def _world(world, rank):
    return Mapping(world_size=world, tp_size=world, moe_ep_size=world, rank=rank, gpus_per_node=4,
                   enable_attention_dp=True)


def run_group_agreement(world, rank, t):
    import importlib

    os.environ["TRTLLM_ADPTP_ATTN_TP"] = str(t)
    group_view = importlib.import_module(f"{HYB}.group_view")
    dispatch = importlib.import_module(f"{TEP}.dispatch")
    view = group_view.group_mapping(_world(world, rank), attn_tp=t)
    group = rank // t
    ranks = list(range(group * t, (group + 1) * t))
    assert list(view.tp_group) == ranks and view.tp_rank == rank % t, (rank, list(view.tp_group), view.tp_rank)
    assert not view.has_pp() and not view.enable_attention_dp and not view.is_multi_node()
    # Items every rank of the group lists, plus one only this rank lists.
    got = dispatch.agreed_union(view, [f"group {group}", f"rank {rank}"])
    want = [f"group {group}"] + [f"rank {r} (on TP ranks [{r - group * t}] of {t})" for r in ranks]
    assert sorted(got) == sorted(want), (rank, got)
    # Twice more (a fresh communicator per call or a cached one: either way no cross-group traffic, no hang).
    for _ in range(2):
        assert dispatch.agreed_union(view, [f"group {group}"]) == [f"group {group}"]
    return group_view.describe(view)


def run_world_agreement(world, rank, case):
    import importlib

    os.environ["TRTLLM_ADPTP_ATTN_TP"] = "4"
    hyb = importlib.import_module(f"{HYB}.modeling")
    dispatch = importlib.import_module(f"{TEP}.dispatch")
    plan = dispatch.NO_PATHS
    error = None
    if case == "one_rank_error" and rank == 2:
        error = "rank 2 could not compose"
    if case == "one_rank_other_plan" and rank == 3:
        plan = dispatch.plan_of("preattn_prep")
    try:
        # Review V5: the device's own capability (sm103 or sm107), not a hard-coded GB300 one.
        hyb.agree_world(_world(world, rank), plan, tuple(torch.cuda.get_device_capability()), error)
    except ValueError as exc:
        return f"raised: {exc}"
    return "agreed"


def _run(func, *args):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"need {WORLD} GPUs, have {torch.cuda.device_count()}")
    with MPIPoolExecutor(max_workers=WORLD) as ex:
        return list(ex.map(run_single_rank, *zip(*[(WORLD, func, *args)] * WORLD)))


@pytest.mark.parametrize("t", [2, 4], ids=lambda t: f"t{t}")
def test_group_view_agreement_stays_in_group(t):
    out = _run(run_group_agreement, t)
    assert len(out) == WORLD
    for rank, line in enumerate(out):
        assert f"group {rank // t} of {WORLD // t}" in line, line


def test_world_agreement_passes_when_every_rank_agrees():
    assert _run(run_world_agreement, "same") == ["agreed"] * WORLD


def test_world_agreement_raises_on_every_rank_for_one_compose_error():
    out = _run(run_world_agreement, "one_rank_error")
    assert all(o.startswith("raised:") and "rank 2 could not compose" in o for o in out), out


def test_world_agreement_raises_on_every_rank_for_one_divergent_plan():
    out = _run(run_world_agreement, "one_rank_other_plan")
    assert all(o.startswith("raised:") for o in out), out
