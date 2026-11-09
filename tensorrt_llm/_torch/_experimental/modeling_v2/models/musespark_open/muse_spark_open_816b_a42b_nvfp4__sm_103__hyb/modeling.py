# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: muse-spark-open-816b-a42b-nvfp4 / sm_103 / attention-DP groups of TP4 (DPxTP4-EP4G), S0.

The hybrid layout: attention data-parallel over groups of four consecutive ranks, attention tensor-parallel inside
each group (``TRTLLM_ADPTP_ATTN_TP=4``), the routed experts expert-parallel over every rank. Opt-in
(``TRTLLM_MSO_ENABLE_HYB=1``, routing.py); with the switch unset the built-in model runs it exactly as before.

S0 (H3 design): the TEP target's attention fast paths under each group, the built-in
hybrid MoE unchanged.

* The built-in hybrid model is built unchanged on the attention-DP mapping (the TEP shell's grandparent
  constructor): H0 group attention, the H1 MoE row slice (``MuseSparkOpenMoE._forward_group_rows``), the drafter's
  group reduce (review B1) and its leader copy (M1). ``model_config.mapping`` stays that mapping, so the executor,
  the KV cache manager, the attention-DP router and the lockstep check are unaffected.
* The group view (``group_view.group_mapping``: a TP4 mapping over the rank's group, ``pp`` hidden) is what the TEP
  machinery reads instead: ``dispatch.compose(comm_mapping=...)`` keys the composition on (sm, 4) and agrees the
  plan over the group; the text model's ``_comm_mapping`` makes every layer install of ``layers.adopt_model`` agree
  and build its transports over the group; ``dense_gemms`` takes its TP4 table with the replicated pool / unpool
  cells (``tp=4``).
* The plan is the (sm, 4) composition intersected with the S0 allowlist (``levers.served``); a knob naming a lever
  outside it is an error under ``require`` and dropped under ``auto`` (``levers.filter_snapshot``).
* B4: the plan, the lever table and the composition are also agreed over the attention-DP world, so every group runs
  one plan (the EP collectives and the CUDA-graph keys line up); a disagreement -- or a compose error on any rank --
  raises on every rank.
* B2: the post-attention hop install marks each grouped attention ``_group_join`` after checking its ranks are the
  o_proj's group (``layers._join_groups``), which lifts the review-B1 guard for that hop only.
* MoE: the adopted decoder layers call the built-in ``feed_forward`` (``DecodeTarget`` hands the TEP layer kwargs to
  the attention only), so every step runs the H1 row slice + NVLinkOneSided + group all-gather; no TEP MoE lever is
  served. S0b: router 5a (``_ep_prepare_overlap`` on every MoE layer; kill switch
  ``TRTLLM_MSO_DISABLE_HYB_ROUTER_OVERLAP=1``), bitwise.
* Not in S0: the drafter / head / executor hooks (the built-in DFlash worker runs), the load-hook expert levers.
"""

from __future__ import annotations

from typing import Optional

from tensorrt_llm._torch._experimental.modeling_v2._router_index import (
    ModelingV2Mode,
    resolved_facts,
    resolved_max_batch_size,
    resolved_mode,
)
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_musespark_open_omni import (
    MuseSparkOpenOmniForConditionalGeneration,
)
from tensorrt_llm.logger import logger

# The TEP target is this target's base (H3 design: the hybrid shell subclasses the TEP shell and runs its core per
# group), so it is imported by its absolute name: the one deliberate reach outside this directory.
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep import (  # noqa: E501
    dispatch as _dispatch,
    layers as _tep_layers,
    levers as _tep_levers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep import (  # noqa: E501
    modeling as _tep,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.modeling import (  # noqa: E501
    TARGET_PATHS,
    ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep,
    MuseSparkOpenTepModelingV2,
    _arena_check,
    device_compute_capability,
)

from . import engagement as _engagement
from . import group_view as _group_view
from . import levers as _levers
from . import switches as _switches
from . import weights as _weights

TAG = "[musespark_open hyb]"
#: The SM numbers the hybrid composes for (``engagement.HYB_SMS``).
HYB_SM_NUMBERS = tuple(10 * major + minor for major, minor in _engagement.HYB_SMS)
#: The prefix of a rank's compose error carried through the world agreement (B4).
_ERROR = "compose error: "
#: The prefix of the agreed items (B4).
_ITEM = "hyb plan: "


def hyb_compositions(mnnvl_o_proj: bool = True):
    """The hybrid's compositions (``levers.compositions`` over the TEP ``TARGET_PATHS``)."""
    return _levers.compositions(
        TARGET_PATHS, _dispatch.TargetPaths, _dispatch.DEPENDS_ON, HYB_SM_NUMBERS, mnnvl_o_proj
    )


def plan_items(plan: "_dispatch.Plan", capability) -> list:
    """What every rank of the world must agree on (B4): the composition key, the levers and their parameters."""
    items = [f"{_ITEM}composition sm{_dispatch.sm_of(capability)} tp4", f"{_ITEM}{plan.describe()}"]
    if plan.levers is not None:
        items.append(f"{_ITEM}lever table {plan.report()}")
        items.append(f"{_ITEM}arena {plan.levers.deployment.arena.value}")
    return items


def agree_world(world_mapping, plan: "_dispatch.Plan", capability, error: Optional[str]) -> None:
    """B4: every rank of the attention-DP world runs one plan; raise on every rank otherwise.

    Collective over the world (``dispatch.agreed_union`` over the attention-DP mapping, whose TP group is every
    rank). Every rank calls it right after its compose, whatever the outcome; a compose error on any rank is carried
    in the agreement, so all ranks raise it together instead of the other groups waiting in a later collective.

    Raises:
        ValueError: on every rank, for any rank's compose error or any item not listed by every rank.
    """
    local = plan_items(plan, capability)
    if error is not None:
        local = local + [f"{_ERROR}{error}"]
    agreed = _dispatch.agreed_union(world_mapping, local)
    errors = sorted({item[len(_ERROR) :] for item in agreed if item.startswith(_ERROR)})
    if errors:
        raise ValueError(f"{TAG} " + "; ".join(errors))
    split = [item for item in agreed if " (on TP ranks " in item]
    if split:
        raise ValueError(
            f"{TAG} the attention-DP groups disagree on the plan (every group must run one plan so the expert-parallel "
            "collectives and the CUDA-graph keys line up): " + "; ".join(split)
        )


class PrefillTarget(_tep.PrefillTarget):
    """The TEP core's general case, per group: the built-in text-model forward with the plan's context prep.

    The hybrid never runs the context sequence-parallel arm (row 19: it shards rows over TP, the MoE included).

    Raises:
        ValueError: at construction, if the core's plan armed it.
    """

    def __init__(self, core, sm=None) -> None:
        super().__init__(core, sm)
        if self.sequence_parallel is not None:
            raise ValueError(f"{TAG} context_sequence_parallel is armed; the hybrid refuses it (row 19)")


class DecodeTarget(_tep.DecodeTarget):
    """The TEP core's decode specialization, per group: the same forward over the group's attention installs.

    B3: a lever that builds a collective transport at the first step of some row count (the multi-request hop's
    1024-row transport, the published projections) would have each group reach a world-wide ``Split`` only when its
    own rows hit that count. None is armed in S0; checked here, where the arming objects are read.

    Raises:
        ValueError: at construction, if the core carries such an arming object.
    """

    def __init__(self, core) -> None:
        super().__init__(core)
        lazy = [
            name
            for name, armed in (
                ("multi_request_post_attention_hop", self.wide_hop),
                ("projection_publish", self.published_projections),
            )
            if armed is not None
        ]
        if lazy:
            raise ValueError(f"{TAG} levers with a lazy world-wide transport build are armed (B3): {lazy}")


class ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Hyb(ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep):
    """Muse-Spark-Open-816B-A42B-NVFP4 under attention-DP groups of TP4: the built-in hybrid model with the TEP
    target's attention core per group (S0)."""

    #: The group view the TEP machinery reads (``group_view.group_mapping``); None before construction.
    _group_view = None

    def __init__(self, model_config: ModelConfig, *args, **kwargs):
        """Build the built-in hybrid model, decide the S0 plan on the group view, agree it over the world, adopt.

        Raises:
            ValueError: under ``require`` when the group layout or the deployment has no composition, or a knob names
                a lever outside S0; under any mode for a lever error, a missing precondition or a plan the groups
                disagree on (on every rank alike).
        """
        mode = resolved_mode(type(self))
        capability = device_compute_capability()
        world = model_config.mapping
        group = _group_view.hyb_plan(world)
        why = _group_view.plan_mismatch(group, int(getattr(world, "gpus_per_node", 0)) or None)
        if why is not None:
            # Structural, so every rank sees the same: no partial plan agreement is needed.
            raise ValueError(f"{TAG} cannot build the group view: {why}")
        view = _group_view.group_mapping(world)
        _dispatch.require_served(
            _dispatch.with_comm_mapping(model_config, view), mode, hyb_compositions(), capability
        )
        # The TEP shell's grandparent: the built-in hybrid model on the attention-DP mapping.
        MuseSparkOpenOmniForConditionalGeneration.__init__(self, model_config, *args, **kwargs)
        text_model = self.llm.model
        mnnvl = _dispatch._mnnvl_o_proj_all_reduce(text_model, model_config)
        compositions = hyb_compositions(mnnvl)
        plan, error = self._compose(text_model, model_config, mode, compositions, capability, view)
        agree_world(world, plan, capability, error)
        self._plan = plan
        self._mapping = view
        self._group_view = view
        # S0: no executor hooks (runtime.py refuses attention DP).
        self._runtime_hooks = None
        # Every layer install agrees and builds its transports over the group (layers.comm_mapping).
        text_model._comm_mapping = view
        if not isinstance(text_model, MuseSparkOpenTepModelingV2):
            MuseSparkOpenTepModelingV2.adopt(text_model, plan, capability)
            # The hybrid's targets: the TEP ones with the group-mode invariants checked (B3, row 19).
            text_model._prefill = PrefillTarget(text_model, _dispatch.sm_of(capability))
            text_model._decode = DecodeTarget(text_model)
        if plan.levers is not None:
            text_model._arena_check = _arena_check(
                getattr(self.llm, "spec_worker", None), plan.levers.deployment.arena
            )
        overlap = self._arm_router_overlap(text_model)
        logger.info(
            f"{TAG} rank {world.rank}: {_group_view.describe(view)}; composition (sm{_dispatch.sm_of(capability)}, 4); "
            f"{plan.describe()}; MNNVL o_proj all-reduce {'on' if mnnvl else 'off'}; MoE built-in "
            f"(row slice + group all-gather), router overlap on {overlap} layers"
        )

    def _compose(self, text_model, model_config, mode, compositions, capability, view):
        """``dispatch.compose`` on the group view over the S0 compositions: (plan, None) or (NO_PATHS, error)."""
        known = _dispatch.FAST_PATH_NAMES
        try:
            snapshot = _tep_levers.environment()
            key = (_dispatch.sm_of(capability), 4)
            kept = compositions[key].served if key in compositions else frozenset()
            snapshot, dropped = _levers.filter_snapshot(
                snapshot,
                kept,
                known,
                _tep_levers.PREFIX,
                _tep_levers.SEP,
                require=mode is ModelingV2Mode.REQUIRE,
            )
            for note in dropped:
                logger.warning(f"{TAG} lever knob dropped (auto): {note}")
            plan = _dispatch.compose(
                text_model,
                model_config,
                mode,
                compositions,
                capability,
                spec_worker=getattr(self.llm, "spec_worker", None),
                max_batch_size=resolved_max_batch_size(type(self)),
                draft_model=getattr(self.llm, "draft_model", None),
                facts=resolved_facts(type(self)),
                snapshot=snapshot,
                comm_mapping=view,
            )
        except ValueError as exc:
            return _dispatch.NO_PATHS, str(exc)
        unexpected = sorted(set(plan.paths) - _levers.HYB_S0_LEVERS)
        if unexpected:
            return _dispatch.NO_PATHS, f"the plan carries levers outside S0: {unexpected}"
        return plan, None

    @staticmethod
    def _arm_router_overlap(text_model) -> int:
        """S0b router 5a: every MoE layer of the built-in model overlaps the router with the pool GEMM.

        Bitwise (the serial path's kernels on two streams); the built-in default stays off. Returns the count of
        layers armed (0 with ``TRTLLM_MSO_DISABLE_HYB_ROUTER_OVERLAP=1`` or a built-in without the lever).
        """
        if _switches.disabled(_switches.HYB_ROUTER_OVERLAP):
            return 0
        armed = 0
        for layer in text_model.layers:
            moe = layer.feed_forward
            if hasattr(moe, "_prepare_overlap") and hasattr(moe, "_ep_prepare_overlap"):
                moe._ep_prepare_overlap = True
                armed += 1
        return armed

    def load_weights(self, weights, weight_mapper=None):
        """The built-in load, then the S0 plan's load-time checks (no expert or embedding lever is served in S0)."""
        result = _weights.load(self, weights, weight_mapper)
        plan = self._plan
        if plan and plan.enabled("attention_output_into_hop"):
            _tep_layers.verify_direct_publish(self.llm.model)
        return result
