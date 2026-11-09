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

S1 (each piece default on inside this target, each with its own kill switch):

* S1b ``multi_request_post_attention_hop`` (``TRTLLM_MSO_DISABLE_HYB_WIDE_HOP=1``): the TEP wide hop on 9..1024-row
  decode steps, with the B3 fix: its 1024-row transport is built at load (``build_wide_hop_at_load``), after a
  world-wide agreement on whether every rank can hold it, instead of at the first step above 512 rows.
* S1d row-slice unpool (``TRTLLM_MSO_DISABLE_HYB_UNPOOL_ROWS=1``, ``moe.py``): on captured decode steps the MoE group
  all-gather is folded into the post-FFN boundary.
* Review F4: the group view's MNNVL workspaces share one primed group communicator (``group_view``), so the installs
  after the plan agreement run collectives over their group only, and their outcome is agreed over the world once per
  install stage (``_agree_stage``): a refusal in one group raises on every rank instead of leaving the other groups
  waiting in a world-wide collective.
* Review F6: the target's switches never raise for a deployment that leaves the target off; once it is built, a
  malformed hybrid switch raises (``switches.check_items``); review G6: an unknown ``TRTLLM_MSO_*_HYB*`` name is
  logged as ignored.

sm_107 port: routed on sm107 with ``MUSESPARK_OPEN_SM107_FUSED_KERNELS=1`` (the (107, 4) composition's
precondition; ``engagement.refusal``), on the (107, 4) TEP composition cut to the levers validated on GB300
(``levers.HYB_LEVERS_BY_SM``, review V1): no wide / direct-publish lever until each is validated under groups.
"""

from __future__ import annotations

from typing import Optional

import torch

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

from . import drafter as _drafter
from . import engagement as _engagement
from . import glue as _glue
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


def s1_levers() -> frozenset:
    """The S1 TEP levers switched on in this process (``levers.HYB_S1_LEVERS`` minus their kill switches)."""
    off = {"multi_request_post_attention_hop"} if _switches.disabled(_switches.HYB_WIDE_HOP) else set()
    return frozenset(_levers.HYB_S1_LEVERS - off)


def unpool_rows_on() -> bool:
    """S1d (``moe.py``) is switched on: default on, ``TRTLLM_MSO_DISABLE_HYB_UNPOOL_ROWS=1`` turns it off."""
    return not _switches.disabled(_switches.HYB_UNPOOL_ROWS)


def finalize_into_combine_on() -> bool:
    """E5 (``finalize_combine.py``) is switched on: default off, ``TRTLLM_MSO_ENABLE_HYB_FINALIZE_INTO_COMBINE=1``."""
    return _switches.enabled(_switches.HYB_FINALIZE_INTO_COMBINE)


def vocab_head_on() -> bool:
    """E3 (``vocab_head.py``) is switched on: default off, ``TRTLLM_MSO_ENABLE_HYB_VOCAB_HEAD=1`` turns it on."""
    return _switches.enabled(_switches.HYB_VOCAB_HEAD)


def hyb_compositions(mnnvl_o_proj: bool = True, s1=None):
    """The hybrid's compositions (``levers.compositions`` over the TEP ``TARGET_PATHS``); ``s1`` defaults to the
    switched-on S1 levers (``s1_levers``)."""
    return _levers.compositions(
        TARGET_PATHS,
        _dispatch.TargetPaths,
        _dispatch.DEPENDS_ON,
        HYB_SM_NUMBERS,
        mnnvl_o_proj,
        s1_levers() if s1 is None else s1,
    )


def plan_items(plan: "_dispatch.Plan", capability, unpool_rows: Optional[bool] = None) -> list:
    """What every rank of the world must agree on (B4): the composition key, the levers and their parameters, and
    the hybrid's own S1 installs (``unpool_rows``: S1d on / off; None leaves it out)."""
    items = [f"{_ITEM}composition sm{_dispatch.sm_of(capability)} tp4", f"{_ITEM}{plan.describe()}"]
    if plan.levers is not None:
        items.append(f"{_ITEM}lever table {plan.report()}")
        items.append(f"{_ITEM}arena {plan.levers.deployment.arena.value}")
    if unpool_rows is not None:
        items.append(f"{_ITEM}S1d unpool_rows {'on' if unpool_rows else 'off'}")
    return items


def agree_world(
    world_mapping, plan: "_dispatch.Plan", capability, error: Optional[str], unpool_rows: Optional[bool] = None
) -> None:
    """B4: every rank of the attention-DP world runs one plan; raise on every rank otherwise.

    Collective over the world (``dispatch.agreed_union`` over the attention-DP mapping, whose TP group is every
    rank). Every rank calls it right after its compose, whatever the outcome; a compose error on any rank is carried
    in the agreement, so all ranks raise it together instead of the other groups waiting in a later collective.

    Raises:
        ValueError: on every rank, for any rank's compose error or any item not listed by every rank.
    """
    local = plan_items(plan, capability, unpool_rows)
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


def _agree_stage(world_mapping, stage: str, error: Optional[BaseException]) -> None:
    """Review F4: one install stage's outcome agreed over the attention-DP world; raise on every rank if any failed.

    Collective over the world (``dispatch.agreed_refusal`` over the attention-DP mapping, whose TP group is every
    rank): every rank calls it once per stage, whether its stage raised or not. The stage itself must run collectives
    over its group only (the group communicator is primed before), so a group whose stage raised reaches this point
    while the other groups finish theirs, and nobody waits in a collective another group skipped.

    Raises:
        ValueError: on every rank, naming every distinct failure and the ranks that saw it.
    """
    local = None if error is None else f"{stage}: {error}"
    reason = _dispatch.agreed_refusal(world_mapping, local)
    if reason is not None:
        raise ValueError(f"{TAG} {reason}") from error


#: Free device memory every rank must keep beyond the 1024-row hop transport to build it at load (S1b).
WIDE_HOP_HEADROOM_BYTES = 64 * 2**20


def build_wide_hop_at_load(wide_hop, world_mapping, free_bytes=None) -> str:
    """S1b (the B3 fix): build the multi-request hop's 1024-row transport now, on every rank, or on none.

    ``wide_hop`` is the TEP ``WideHopCall`` (``adopt``'s ``_wide_hop``), whose ``wide_factory`` would build that
    transport at the first decode step above 512 rows -- a collective each group would reach at a different step.
    First a world-wide agreement on whether every rank has the memory for it (``free_bytes()`` defaults to the
    device's free memory): if any rank lacks it, no rank builds it and steps above 512 rows run the built-in o_proj
    all-reduce on every group alike. Otherwise every rank calls the factory now (collective over its group, on the
    primed group communicator). Either way the factory is dropped, so no step builds anything later. Returns what
    happened, for the engagement log.

    Raises:
        ValueError / RuntimeError: from the factory (the caller agrees the stage's outcome over the world).
    """
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.ops.allreduce import (  # noqa: E501
        post_attn_hop_wide as _wide,
    )

    factory = wide_hop.wide_factory
    if factory is None or wide_hop.wide is not None:
        wide_hop.wide_factory = None
        return "1024-row transport already built" if wide_hop.wide is not None else "no 1024-row transport"
    _, needed = _wide.receive_layout(_group_view.ATTN_TP, _wide.MIN_ROWS, _wide.WIDE_MAX_ROWS)
    free = (free_bytes or (lambda: torch.cuda.mem_get_info()[0]))()
    local = None
    if free < needed + WIDE_HOP_HEADROOM_BYTES:
        local = (
            f"{free / 2**20:.0f} MiB free, the 1024-row hop transport needs {needed / 2**20:.0f} MiB + "
            f"{WIDE_HOP_HEADROOM_BYTES / 2**20:.0f} MiB of headroom"
        )
    reason = _dispatch.agreed_refusal(world_mapping, local)
    wide_hop.wide_factory = None
    if reason is not None:
        logger.warning(
            f"{TAG} multi_request_post_attention_hop: no {_wide.WIDE_MAX_ROWS}-row transport ({reason}); decode "
            f"steps above {_wide.MAX_ROWS} rows run the built-in o_proj all-reduce on every group"
        )
        return f"no {_wide.WIDE_MAX_ROWS}-row transport ({reason})"
    wide_hop.wide = factory()
    return f"{_wide.WIDE_MAX_ROWS}-row transport built at load"


def install_stages(
    text_model,
    plan,
    capability,
    world_mapping,
    view,
    rows_on: bool,
    adopt=None,
    rows_install=None,
    fic_on: bool = False,
    fic_install=None,
):
    """Everything the shell installs after the plan agreement, in stages agreed over the world (review F4).

    1. ``adopt`` (default ``MuseSparkOpenTepModelingV2.adopt``): the plan's layer installs, every collective over the
       group (``text_model._comm_mapping = view``; the caller primed the group communicator).
    2. S1b (when the plan built a ``_wide_hop``): ``build_wide_hop_at_load``.
    3. S1d (``rows_on``): ``rows_install(text_model, view)`` (default ``moe.install``), kept as
       ``text_model._hyb_rows_unpool``.
    3b. E5 (``fic_on``): ``fic_install(text_model)`` (default ``finalize_combine.install``), the finalize stored into the
       one-sided combine's workspace; kept as ``text_model._hyb_fic``.
    4. The hybrid's prefill / decode targets (after every install they read).

    Each of stages 1-3b runs inside a ``try`` whose outcome ``_agree_stage`` agrees over the world, so every rank
    reaches the same agreements in the same order: a stage that raised on one group raises on every rank there.
    Returns ``(wide, rows)``: what S1b and S1d did, for the engagement log (E5's outcome is ``text_model._hyb_fic``).

    Raises:
        ValueError: on every rank, when a stage raised on some rank (or a target's invariant fails).
    """
    text_model._comm_mapping = view
    adopted = False
    failure: Optional[BaseException] = None
    try:
        if not isinstance(text_model, MuseSparkOpenTepModelingV2):
            (adopt or MuseSparkOpenTepModelingV2.adopt)(text_model, plan, capability)
            adopted = True
    except Exception as exc:  # noqa: BLE001 - every failure must reach the world agreement
        failure = exc
    _agree_stage(world_mapping, "adopt (the plan's layer installs)", failure)
    wide = "off"
    wide_hop = getattr(text_model, "_wide_hop", None) if adopted else None
    if wide_hop is not None:
        failure = None
        try:
            wide = build_wide_hop_at_load(wide_hop, world_mapping)
        except Exception as exc:  # noqa: BLE001 - every failure must reach the world agreement
            failure = exc
        _agree_stage(world_mapping, "multi_request_post_attention_hop (1024-row transport at load)", failure)
    rows = "off"
    if rows_on and adopted:
        if rows_install is None:
            from . import moe as _moe

            rows_install = _moe.install
        failure = None
        try:
            text_model._hyb_rows_unpool = rows_install(text_model, view)
            rows = f"on ({len(text_model._hyb_rows_unpool.sites)} layers)"
        except Exception as exc:  # noqa: BLE001 - every failure must reach the world agreement
            failure = exc
        _agree_stage(world_mapping, "unpool_rows (S1d row-slice unpool transport)", failure)
    text_model._hyb_fic = "off"
    if fic_on and adopted:
        if fic_install is None:
            from . import finalize_combine as _fic

            fic_install = _fic.install
        failure = None
        try:
            text_model._hyb_fic = fic_install(text_model)
        except Exception as exc:  # noqa: BLE001 - every failure must reach the world agreement
            failure = exc
        _agree_stage(world_mapping, "finalize_into_combine (E5)", failure)
    if adopted:
        # The hybrid's targets: the TEP ones with the group-mode invariants checked (B3, row 19).
        text_model._prefill = PrefillTarget(text_model, _dispatch.sm_of(capability))
        text_model._decode = DecodeTarget(text_model)
    return wide, rows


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
    1024-row transport, the published projections) would have each group reach that construction only when its own
    rows hit that count. The hybrid builds the multi-request hop's transport at load (S1b, ``build_wide_hop_at_load``
    drops its factory) and never serves the published projections; checked here, where the arming objects are read.

    S1d: with the row-slice unpool installed (``core._hyb_rows_unpool``), a decode forward it takes
    (``RowsUnpool.takes``: captured, a served row count) runs with every fused site armed.

    Raises:
        ValueError: at construction, if the core carries a lazily built transport.
    """

    def __init__(self, core) -> None:
        super().__init__(core)
        lazy = []
        if self.wide_hop is not None and getattr(self.wide_hop, "wide_factory", None) is not None:
            lazy.append("multi_request_post_attention_hop")
        if self.published_projections is not None:
            lazy.append("projection_publish")
        if lazy:
            raise ValueError(f"{TAG} levers with a lazy collective transport build are armed (B3): {lazy}")
        self.rows_unpool = getattr(core, "_hyb_rows_unpool", None)
        #: Review G9: the captured row counts already logged (one ``S1d armed`` / ``S1d not armed`` line each).
        self._rows_logged = set()

    def _log_rows(self, rows: int, armed: bool) -> None:
        """Once per captured row count: whether S1d armed (the report checks every captured size has a line)."""
        if rows in self._rows_logged:
            return
        self._rows_logged.add(rows)
        if armed:
            logger.info(f"{TAG} S1d armed: captured decode step of {rows} rows on the row-slice transport")
        else:
            logger.info(f"{TAG} S1d not armed: captured decode step of {rows} rows has no slot layout")

    def forward(self, attn_metadata, input_ids=None, position_ids=None, inputs_embeds=None, **kwargs):
        rows_unpool = self.rows_unpool
        if rows_unpool is not None:
            source = input_ids if input_ids is not None else inputs_embeds
            rows = int(source.shape[0]) if source is not None else 0
            if rows_unpool.takes(rows):
                self._log_rows(rows, True)
                with rows_unpool.armed(rows):
                    return super().forward(attn_metadata, input_ids, position_ids, inputs_embeds, **kwargs)
            if torch.cuda.is_current_stream_capturing():
                self._log_rows(rows, False)
        return super().forward(attn_metadata, input_ids, position_ids, inputs_embeds, **kwargs)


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
        # Review F6: once the target is built, a malformed hybrid switch fails loudly (on every rank alike).
        _switches.check_items()
        # Review G6: a misspelled hybrid switch is not read; say so (it may be a kill switch meant to turn a lever off).
        for name in _switches.unknown():
            logger.warning(
                f"{TAG} {name} names no hybrid switch and is ignored (known: "
                f"{', '.join(sorted(_switches.ITEMS))}, as TRTLLM_MSO_ENABLE_<id> / TRTLLM_MSO_DISABLE_<id>)"
            )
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
        # E2 HYB_DRAFTER_TP: before any weight is created or loaded (structural, so every rank installs or raises).
        drafter_tp = 0
        if _switches.enabled(_switches.HYB_DRAFTER_TP):
            drafter_tp = _drafter.install_mlp_tp(
                getattr(self.llm, "draft_model", None), world, _group_view.ATTN_TP
            )
        mnnvl = _dispatch._mnnvl_o_proj_all_reduce(text_model, model_config)
        compositions = hyb_compositions(mnnvl)
        plan, error = self._compose(text_model, model_config, mode, compositions, capability, view)
        rows_on = unpool_rows_on() and plan is not _dispatch.NO_PATHS
        agree_world(world, plan, capability, error, rows_on)
        self._plan = plan
        self._mapping = view
        self._group_view = view
        self._hyb_world = world
        # S0: no executor hooks (runtime.py refuses attention DP).
        self._runtime_hooks = None
        # F4: the group's communicator, made once here (a world-wide collective every rank reaches right after the
        # plan agreement); every workspace the installs below build on the view takes a duplicate of it, so they
        # run no world-wide collective.
        _group_view.prime_workspace_comm(view)
        fic_on = finalize_into_combine_on() and plan is not _dispatch.NO_PATHS
        wide, rows = install_stages(text_model, plan, capability, world, view, rows_on, fic_on=fic_on)
        if plan.levers is not None:
            text_model._arena_check = _arena_check(
                getattr(self.llm, "spec_worker", None), plan.levers.deployment.arena
            )
        overlap = self._arm_router_overlap(text_model)
        glue = _glue.arm(text_model)
        logger.info(
            f"{TAG} rank {world.rank}: {_group_view.describe(view)}; composition (sm{_dispatch.sm_of(capability)}, 4); "
            f"{plan.describe()}; MNNVL o_proj all-reduce {'on' if mnnvl else 'off'}; MoE built-in "
            f"(row slice + group all-gather), router overlap on {overlap} layers; S1b wide hop {wide}; "
            f"S1d unpool_rows {rows}; E2 drafter MLP TP{_group_view.ATTN_TP} on {drafter_tp} layers; E2 drafter "
            f"block conv {'on' if _switches.enabled(_switches.HYB_DRAFTER_CONV) else 'off'}; glue {glue}"
        )
        # E9: the built-in MUSESPARK_OPEN_SMALL_BF16X3_ROUTER (router 5b) serves the row slice's 9..128-row router
        # calls; logged only when on, so the default log is unchanged.
        bf16x3 = sum(
            1
            for layer in text_model.layers
            if getattr(getattr(layer, "feed_forward", None), "_small_bf16x3_router", None) is not None
        )
        if bf16x3:
            logger.info(
                f"{TAG} rank {world.rank}: router_bf16x3_small({bf16x3} MoE layers, NUMERIC) on the row slice"
            )
        if fic_on:
            logger.info(f"{TAG} finalize_into_combine: {text_model._hyb_fic} (E5, rank {world.rank})")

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
                sm=key[0],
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
        on_sm = _levers.HYB_LEVERS_BY_SM.get(_dispatch.sm_of(capability), frozenset())
        allowed = (_levers.HYB_S0_LEVERS | s1_levers()) & on_sm
        unexpected = sorted(set(plan.paths) - allowed)
        if unexpected:
            return _dispatch.NO_PATHS, f"the plan carries levers the hybrid does not serve: {unexpected}"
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

    def _install_draft_features(self) -> None:
        """The TEP drafter installs of the plan (none in S0/S1), then E2 ``HYB_DRAFTER_CONV`` once the drafter loads.

        Called from every load hook (``load_draft_weights``, ``post_load_weights``, ``cache_derived_state``); the
        install is idempotent and logs once.
        """
        super()._install_draft_features()
        self._install_draft_topk()
        if not _switches.enabled(_switches.HYB_DRAFTER_CONV):
            return
        draft_model = getattr(self.llm, "draft_model", None)
        if draft_model is None or getattr(draft_model, "attention_convs", None) is None:
            return  # the DFlash 2 modules arrive with the drafter's checkpoint
        if getattr(self, "_hyb_drafter_conv", 0):
            return
        self._hyb_drafter_conv = _drafter.install_block_conv(draft_model)
        logger.info(f"{TAG} E2 drafter block conv: {self._hyb_drafter_conv} convolutions on the fused kernel")

    def load_weights(self, weights, weight_mapper=None):
        """The built-in load, then the S0 plan's load-time checks (no expert or embedding lever is served in S0)."""
        result = _weights.load(self, weights, weight_mapper)
        plan = self._plan
        if plan and plan.enabled("attention_output_into_hop"):
            _tep_layers.verify_direct_publish(self.llm.model)
        self._install_vocab_head()
        return result

    def _install_vocab_head(self) -> str:
        """E3 (``TRTLLM_MSO_ENABLE_HYB_VOCAB_HEAD=1``, default off): split the loaded LM head over each group's
        vocabulary (``vocab_head.install``); the drafter borrows the same module. The outcome is agreed over the world
        (a refusal on any rank raises on every rank). Returns what happened, for the log."""
        if not vocab_head_on():
            needs = [
                item
                for item in (_switches.HYB_SPLIT_SAMPLER, _switches.HYB_DRAFT_TOPK)
                if _switches.enabled(item)
            ]
            if needs:
                # Structural (switches are read once per process): every rank raises alike.
                raise ValueError(
                    f"{TAG} {', '.join('TRTLLM_MSO_ENABLE_' + n for n in needs)} need(s) "
                    f"TRTLLM_MSO_ENABLE_{_switches.HYB_VOCAB_HEAD}=1 (the E3 group vocabulary head)"
                )
            return "off"
        from . import vocab_head as _vocab_head

        failure: Optional[BaseException] = None
        what = "off"
        try:
            what = _vocab_head.install(self.llm.lm_head, self._group_view)
        except Exception as exc:  # noqa: BLE001 - every failure must reach the world agreement
            failure = exc
        _agree_stage(self._hyb_world, "vocab_head (E3 group vocabulary head)", failure)
        logger.info(f"{TAG} rank {self._hyb_world.rank}: E3 {what}")
        # Called through the class (the unit tests drive these hooks on a stand-in shell).
        ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Hyb._install_split_sampler(self)
        ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Hyb._install_draft_topk(self)
        return what

    def _install_split_sampler(self) -> str:
        """hyb3-draft D2 (``TRTLLM_MSO_ENABLE_HYB_SPLIT_SAMPLER=1``, default off, needs E3): the target's verify
        sampler on the gathered BF16 row with the soft cap in registers (``split_head.install``). Collective over the
        group (library load), then the outcome agreed over the world."""
        if not _switches.enabled(_switches.HYB_SPLIT_SAMPLER):
            return "off"
        from . import split_head as _split_head

        failure: Optional[BaseException] = None
        what = "off"
        try:
            what = _split_head.install(self.llm, self._group_view)
        except Exception as exc:  # noqa: BLE001 - every failure must reach the world agreement
            failure = exc
        _agree_stage(self._hyb_world, "split_sampler (hyb3-draft D2)", failure)
        logger.info(f"{TAG} rank {self._hyb_world.rank}: D2 {what}")
        return what

    def _install_draft_topk(self) -> str:
        """hyb3-draft D1 (``TRTLLM_MSO_ENABLE_HYB_DRAFT_TOPK=1``, default off, needs E3): the drafter's head, cap and
        candidate top-k on the vocabulary shard (``draft_head.install``). Waits (returns "pending") until both the E3
        head and the drafter's candidate selector exist; called from every load hook. Rank-local (no collective):
        the refusal is structural, so every rank raises alike."""
        if not _switches.enabled(_switches.HYB_DRAFT_TOPK) or getattr(self, "_hyb_draft_topk", None):
            return getattr(self, "_hyb_draft_topk", None) or "off"
        from . import draft_head as _draft_head
        from . import vocab_head as _vocab_head

        draft_model = getattr(self.llm, "draft_model", None)
        lm_head = getattr(self.llm, "lm_head", None)
        if getattr(lm_head, _vocab_head.MARK, None) is None or getattr(draft_model, "candidate_selector", None) is None:
            return "pending"
        what = _draft_head.install(getattr(self.llm, "spec_worker", None), draft_model, lm_head)
        self._hyb_draft_topk = what
        logger.info(f"{TAG} rank {self._hyb_world.rank}: D1 {what}")
        return what
