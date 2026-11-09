# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The group view: one attention-DP group of an MSO hybrid deployment, seen as a TP4 deployment.

A hybrid deployment (``TRTLLM_ADPTP_ATTN_TP=4`` under attention DP, DPxTP4-EP(4G)) runs attention tensor-parallel
over groups of four consecutive ranks and the experts expert-parallel over every rank. The executor, the KV cache
manager, the attention-DP router and the built-in MoE keep the attention-DP world mapping. The TEP target's
attention fast paths are written for a TP4 mapping, so the hybrid target hands them the *group view*:

* a real ``Mapping(world_size=world, rank=rank, tp_size=4, pp_size=G)``: its ``tp_group`` is the rank's group and
  its ``pp_rank`` the group index, so an MPI ``Split`` keyed on ``pp_rank`` (``_get_mnnvl_workspace_comm``) and a
  ``Create_group`` over ``tp_group`` (``MPIDist.tp_comm``) both scope to the group;
* re-classed with ``_GroupPp``, which hides the ``pp`` axis from the model (``has_pp()`` False, every layer local,
  first and last pipeline rank): the groups are not pipeline stages, ``pp`` only places them;
* ``is_multi_node()`` means "the group's four ranks span more than one node", not "the world does": a group on one
  NVL72 tray needs no fabric handles for its transports;
* ``enable_attention_dp`` False (inside a group attention is plain TP);
* ``mnnvl_workspace_comm()`` (review F4): once ``prime_workspace_comm`` ran, every MNNVL / multicast workspace built
  on the view (``distributed.ops._get_mnnvl_workspace_comm``) gets a ``Dup`` of one group communicator -- collective
  over the group only -- instead of a fresh ``Split`` of the world communicator, which every rank of every group
  would have to reach. So the target's installs after load contain no world-wide collective: a group that refuses an
  install cannot leave the other groups waiting in one (the shell then agrees the outcome once over the world).

``hyb_plan`` is the group arithmetic the routing rule and the shell check, without torch: this module imports
``tensorrt_llm.mapping`` only inside ``group_mapping``.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Optional, Sequence, Tuple

#: Ranks per attention group the target is written for (TEP4 head geometry: 32 query / 4 KV heads per rank).
ATTN_TP = 4
#: The group counts served (user cap: 16 ranks; G = 8, H32, later).
GROUPS = (1, 2, 4)


@dataclasses.dataclass(frozen=True)
class HybPlan:
    """The group arithmetic of one rank of a hybrid deployment."""

    world: int
    attn_tp: int
    groups: int
    group: int
    attn_tp_rank: int
    group_ranks: Tuple[int, ...]


def group_ranks(rank: int, attn_tp: int) -> Tuple[int, ...]:
    """The world ranks of ``rank``'s group: ``attn_tp`` consecutive ranks."""
    first = (int(rank) // int(attn_tp)) * int(attn_tp)
    return tuple(range(first, first + int(attn_tp)))


def nodes_spanned(ranks: Sequence[int], gpus_per_node: int) -> int:
    """How many nodes ``ranks`` sit on."""
    return len({int(rank) // int(gpus_per_node) for rank in ranks})


def hyb_plan(mapping: Any, attn_tp: int = ATTN_TP) -> HybPlan:
    """The group arithmetic of ``mapping``'s rank for groups of ``attn_tp`` (no check; see ``plan_mismatch``)."""
    world = int(mapping.world_size)
    rank = int(mapping.rank)
    attn_tp = int(attn_tp)
    return HybPlan(
        world=world,
        attn_tp=attn_tp,
        groups=world // attn_tp if attn_tp > 0 else 0,
        group=rank // attn_tp if attn_tp > 0 else 0,
        attn_tp_rank=rank % attn_tp if attn_tp > 0 else 0,
        group_ranks=group_ranks(rank, attn_tp) if attn_tp > 0 else (rank,),
    )


def plan_mismatch(plan: HybPlan, gpus_per_node: Optional[int] = None) -> Optional[str]:
    """Why ``plan`` is not a deployment this target serves, or None.

    Groups of ``ATTN_TP`` ranks, a group count of ``GROUPS`` that tiles the world, and -- with ``gpus_per_node`` --
    every group on one node (the group transports are written for one NVLink tray: no fabric handles).
    """
    reasons = []
    if plan.attn_tp != ATTN_TP:
        reasons.append(f"attention TP {plan.attn_tp} per group; the target is written for TP{ATTN_TP} groups")
    elif plan.world % plan.attn_tp != 0:
        reasons.append(f"world {plan.world} is not a multiple of the group size {plan.attn_tp}")
    elif plan.groups not in GROUPS:
        reasons.append(f"{plan.groups} groups; served: {', '.join(str(g) for g in GROUPS)}")
    if gpus_per_node is not None and plan.attn_tp > 0 and nodes_spanned(plan.group_ranks, gpus_per_node) != 1:
        reasons.append(
            f"group {plan.group} (ranks {list(plan.group_ranks)}) spans "
            f"{nodes_spanned(plan.group_ranks, gpus_per_node)} nodes of {gpus_per_node} GPUs; the group transports "
            "are written for one tray"
        )
    return "; ".join(reasons) or None


class _GroupPp:
    """Hide the group view's ``pp`` axis from the model (it only places the groups' ranks).

    ``pp_size`` and ``pp_rank`` stay the real ones (G and the group index), so everything keyed on them -- the MPI
    ``Split`` colour of the MNNVL workspaces, ``tp_groups[pp_rank]`` -- scopes to the group; the methods the model
    reads to decide pipeline behaviour say "one stage".
    """

    def __new__(cls, *args, **kwargs):
        # ``Mapping.__new__`` returns its concrete topology class whatever ``cls`` is, so a copy (deepcopy / pickle of
        # a model config) would come back as a plain pp mapping; keep the class.
        return object.__new__(cls)

    def has_pp(self) -> bool:
        return False

    def is_first_pp_rank(self) -> bool:
        return True

    def is_last_pp_rank(self) -> bool:
        return True

    def is_second_last_pp_rank(self) -> bool:
        return False

    def pp_layers(self, num_layers: int):
        return list(range(num_layers))

    def is_multi_node(self) -> bool:
        return nodes_spanned(self.tp_group, self.gpus_per_node) > 1

    def mnnvl_workspace_comm(self):
        """A ``Dup`` of this group's primed communicator (collective over the group), or None before priming.

        Read by ``tensorrt_llm._torch.distributed.ops._get_mnnvl_workspace_comm`` (MPI runs only); None keeps its
        ``Split`` of the world communicator.
        """
        comm = _WORKSPACE_COMMS.get(_comm_key(self))
        return None if comm is None else comm.Dup()


#: The group communicator of each primed view, by ``_comm_key`` (one per process and view).
_WORKSPACE_COMMS = {}


def _comm_key(view: Any) -> Tuple[int, int, int, int]:
    return (int(view.world_size), int(view.rank), int(view.tp_size), int(view.pp_size))


def prime_workspace_comm(view: Any, split=None) -> bool:
    """Make the view's group communicator once (a ``Split`` of the world communicator: collective over the WORLD).

    Every rank must call it at the same point, before any workspace is built on the view; afterwards every
    workspace on the view reuses it (``_GroupPp.mnnvl_workspace_comm``). ``split`` is ``(colour, key) -> comm``
    (default: ``mpi_comm().Split``, as ``_get_mnnvl_workspace_comm`` does). Returns False when it was already primed
    (no collective then) or when MPI is disabled (Ray: the workspaces use the TP process group, nothing to prime).
    """
    key = _comm_key(view)
    if key in _WORKSPACE_COMMS:
        return False
    if split is None:
        from tensorrt_llm._utils import mpi_comm, mpi_disabled

        if mpi_disabled():
            return False
        split = mpi_comm().Split
    # The colour and key of ``_get_mnnvl_workspace_comm`` (pp_rank = the group, tp_rank = the rank in it).
    _WORKSPACE_COMMS[key] = split(int(view.pp_rank) * int(view.cp_size) + int(view.cp_rank), int(view.tp_rank))
    return True


_GROUP_CLASSES = {}


def _group_class(base: type) -> type:
    """``_GroupPp`` over ``Mapping``'s concrete topology class (``Mapping.__new__`` picks MPI or DeviceMesh)."""
    cls = _GROUP_CLASSES.get(base)
    if cls is None:
        cls = type(f"MsoHybGroup{base.__name__}", (_GroupPp, base), {"__module__": __name__})
        globals()[cls.__name__] = cls  # importable by name (pickle / deepcopy by reference)
        _GROUP_CLASSES[base] = cls
    return cls


def group_mapping(mapping: Any, attn_tp: int = ATTN_TP):
    """The group view of ``mapping``'s rank (see the module docstring).

    Raises:
        RuntimeError: when the view's TP group is not the rank's group (a ``Mapping`` layout change).
    """
    from tensorrt_llm.mapping import Mapping

    plan = hyb_plan(mapping, attn_tp)
    view = Mapping(
        world_size=plan.world,
        rank=int(mapping.rank),
        gpus_per_node=int(mapping.gpus_per_node),
        tp_size=plan.attn_tp,
        pp_size=plan.groups,
    )
    view.__class__ = _group_class(type(view))
    if tuple(int(r) for r in view.tp_group) != plan.group_ranks or int(view.tp_rank) != plan.attn_tp_rank:
        raise RuntimeError(
            f"[musespark_open hyb] group view: tp_group {list(view.tp_group)} / tp_rank {view.tp_rank}, want "
            f"{list(plan.group_ranks)} / {plan.attn_tp_rank}"
        )
    if int(view.pp_rank) != plan.group:
        raise RuntimeError(f"[musespark_open hyb] group view: pp_rank {view.pp_rank}, want group {plan.group}")
    return view


def describe(view: Any) -> str:
    """The group view's facts, for the once-per-rank log line."""
    return (
        f"group {int(view.pp_rank)} of {int(view.pp_size)}, tp_group {list(view.tp_group)}, tp_rank {view.tp_rank}, "
        f"is_multi_node {view.is_multi_node()}, gpus_per_node {view.gpus_per_node}"
    )
