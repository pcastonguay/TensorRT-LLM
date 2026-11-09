# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hybrid target's lever set: the TEP target's attention fast paths, per attention-DP group.

The hybrid target composes the TEP target's (sm, 4) composition (``TARGET_PATHS``) on the group view, intersected
with ``HYB_S0_LEVERS`` plus the S1 TEP levers it serves (``HYB_S1_LEVERS``; each has its own kill switch, so the
caller passes the ones switched on), cut to the GPU's own allowlist (``HYB_LEVERS_BY_SM``: sm107 is pinned to the
levers validated on GB300, review V1) and closed under ``depends_on``: a lever of the allowlist whose dependency is not
in it is left out too (``served``). Everything else is refused, for the reason ``REFUSED`` names. A lever knob
(``MUSESPARK_OPEN_LEVER_<NAME>``) naming a lever outside the served set is an error under ``modeling_v2=require`` and
dropped with a warning under ``auto`` (``filter_snapshot``); ``compose`` then sees only knobs of served levers.

Pure Python: the TEP registry (``depends_on``) and compositions are passed in.
"""

from __future__ import annotations

from typing import Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

#: The S0 allowlist, by row of the H3 design (section 3.3).
HYB_S0_ROWS: Mapping[str, Tuple[str, ...]] = {
    "3 prep / RoPE": ("preattn_prep", "context_prep"),
    "4 SWA decode": ("swa_paged_decode", "swa_block", "wide_swa_block"),
    "5 split-KV": (
        "full_attention_split_kv",
        "full_attention_prep_fold",
        "wide_full_attention",
        "multi_request_split_kv",
        "decode_kv_splits",
    ),
    "6 prep append": (
        "full_attention_prep_append",
        "multi_request_prep_append",
        "packed_prep_append",
        "mixed_step_gen_rows",
    ),
    "7 dense GEMMs (no prefetch)": ("dense_gemms", "wide_dense_gemms", "batch_dense_gemms"),
    "9-10 post-attention hop": (
        "post_attention_hop",
        "wide_post_attention_hop",
        "attention_output_into_hop",
        "wide_oproj_publish",
    ),
    "12 attention edge": ("boundary_early_release", "next_qkv_prefetch", "capture_fold"),
}
HYB_S0_LEVERS: FrozenSet[str] = frozenset(name for names in HYB_S0_ROWS.values() for name in names)

#: The TEP levers S1 adds, by row of the H3 design, each with its kill switch (``switches``):
#: row 11 (S1b) ``multi_request_post_attention_hop`` -- ``TRTLLM_MSO_DISABLE_HYB_WIDE_HOP=1``. Its 1024-row transport
#: is built at load (``modeling.build_wide_hop_at_load``), not at the first step above 512 rows (B3).
HYB_S1_ROWS: Mapping[str, Tuple[str, ...]] = {
    "11 multi-request post-attention hop (S1b)": ("multi_request_post_attention_hop",),
}
HYB_S1_LEVERS: FrozenSet[str] = frozenset(name for names in HYB_S1_ROWS.values() for name in names)
#: Every lever the hybrid can serve (S0 and S1 switched on).
HYB_LEVERS: FrozenSet[str] = HYB_S0_LEVERS | HYB_S1_LEVERS

#: The levers the hybrid has run under groups on GB300 (H3 S0 + S1: D0 parity 3906/3906, GSM8K-long PASS,
#: DP2/DP4 serve rounds): the (103, 4) composition cut to ``HYB_LEVERS`` -- exactly these 13 (the compose test pins
#: this). The sm107 port (review V1) serves no other lever on a GPU whose allowlist is this set.
GB300_VALIDATED_LEVERS: FrozenSet[str] = frozenset(
    {
        "preattn_prep",
        "context_prep",
        "swa_paged_decode",
        "swa_block",
        "full_attention_split_kv",
        "full_attention_prep_fold",
        "multi_request_split_kv",
        "decode_kv_splits",
        "full_attention_prep_append",
        "multi_request_prep_append",
        "dense_gemms",
        "post_attention_hop",
        "multi_request_post_attention_hop",
    }
)
#: The allowlist per SM number (review V1). sm103 keeps the full S0 + S1 allowlist (its (103, 4) composition cuts it
#: to ``GB300_VALIDATED_LEVERS`` anyway). sm107 is pinned to the levers that ran on GB300: the (107, 4) composition
#: would otherwise also admit wide_swa_block, wide_full_attention, wide_dense_gemms, wide_post_attention_hop,
#: attention_output_into_hop, wide_oproj_publish, packed_prep_append and mixed_step_gen_rows, none of which has run
#: under groups (wide_dense_gemms is measured for the sharded projections only; the hybrid's pool / unpool weights
#: are replicated). Each joins later, one at a time, with its own A/B and gate. ``decode_kv_splits`` is not in the
#: (107, 4) composition, so the sm107 plan has 12 levers.
HYB_LEVERS_BY_SM: Mapping[int, FrozenSet[str]] = {
    103: HYB_LEVERS,
    107: GB300_VALIDATED_LEVERS,
}
#: Why an allowlisted lever is left out on an SM whose allowlist excludes it.
NOT_VALIDATED_ON_SM = "not run under groups yet on sm{sm} (VR port V1: pinned to the levers validated on GB300)"


def allowlist(sm: Optional[int]) -> FrozenSet[str]:
    """The hybrid allowlist (S0 + S1) on SM number ``sm``; None means every SM's (``HYB_LEVERS``).

    Raises:
        ValueError: for an SM with no allowlist.
    """
    if sm is None:
        return HYB_LEVERS
    if int(sm) not in HYB_LEVERS_BY_SM:
        raise ValueError(f"no hybrid lever allowlist for sm{sm} (have: {sorted(HYB_LEVERS_BY_SM)})")
    return HYB_LEVERS_BY_SM[int(sm)]


#: Why an S1 lever is left out when its kill switch is set.
S1_SWITCHED_OFF: Mapping[str, str] = {
    "multi_request_post_attention_hop": "row 11 (S1b): switched off (TRTLLM_MSO_DISABLE_HYB_WIDE_HOP=1)",
}

#: The levers refused that a composition may serve, and why (the H3 design's rows 13-22).
REFUSED: Mapping[str, str] = {
    **{
        name: "rows 13-14 (S1a): the DFlash drafter is replicated under attention DP; S0 keeps the built-in drafter"
        for name in (
            "drafter_block_conv",
            "drafter_block_decode",
            "wide_drafter_window_attention",
            "drafter_fc_shard",
            "drafter_fc_inbox",
            "drafter_fixed_gemms",
            "context_kv_fork",
            "drafter_window_compact",
            "drafter_hops",
            "wide_drafter_hops",
            "drafter_pdl_chain",
            "path_walk_tail",
            "windowed_commit_parallel",
            "drafter_kv_side_chain",
            "drafter_fc_early_fork",
            "drafter_preamble_from_commit",
        )
    },
    **{
        name: "rows 15-16 (S2a): the LM head is replicated under attention DP; a group vocab-parallel head is new work"
        for name in (
            "draft_head",
            "wide_draft_topk",
            "split_sampler",
            "wide_split_sampler",
            "lm_head_inbox",
            "vocab_parallel_head",
            "fused_accept",
            "verify_fold",
            "head_sampler_coop_fold",
        )
    },
    **{
        name: "rows 17-18: TEP MoE paths assume TP-spread experts and a partial-sum all-reduce; the hybrid's experts "
        "are EP over every rank with the group row slice"
        for name in (
            "projection_gathers",
            "unpool_into_boundary",
            "wide_projection_gathers",
            "projection_publish",
            "moe_prologue",
            "pool_into_route",
            "wide_prologue",
            "finalize_transport",
            "wide_finalize_transport",
            "router_gemm",
            "wide_moe_allreduce",
            "finalize_two_shot",
            "replicated_experts",
            "persistent_experts",
            "wide_persistent_experts",
            "half_window_experts",
            "three_window_placement",
            "bf16_routed_experts",
            "hot_replicas",
            "early_expert_ids",
            "dense_gemm_prefetch",
            "wide_direct_transports",
            "wide_router_per_row",
            "prefill_cutedsl_experts",
            "context_fp8_dense",
            "context_fp8_attn_gather",
        )
    },
    "context_sequence_parallel": "row 19: it shards rows over TP, the MoE included",
    "replicated_embedding": "row 20 (S1c): needs the TABLE_ATTR adapter under attention DP",
    "model_boundary": "row 20 (S1c): needs the TABLE_ATTR adapter under attention DP",
    "deferred_input_prep": "row 21: the executor hooks refuse attention DP (runtime.py)",
    "sampler_store": "row 21: the executor hooks refuse attention DP (runtime.py)",
    "step_loop_on_execution_stream": "row 21: an executor hook lever",
    "incremental_block_offsets": "row 21: an executor hook lever",
    "head_multimem_gather": "row 22: needs the TP group to be the MPI world",
    "graph_start_qkv_prefetch": "row 12: a prefetch lever outside the S0 attention edge",
}

#: The levers whose TEP install builds a collective transport lazily, at the first step of some row count (B3: under
#: groups that step's collective construction is reached by the groups whose rows hit it only). The hybrid serves
#: ``multi_request_post_attention_hop`` only with its transport built at load (S1b); ``projection_publish`` never.
LAZY_COLLECTIVE_LEVERS: FrozenSet[str] = frozenset({"multi_request_post_attention_hop", "projection_publish"})
#: The lazy levers the hybrid builds at load instead (``DecodeTarget`` checks no lazy factory is left).
BUILT_AT_LOAD: FrozenSet[str] = frozenset({"multi_request_post_attention_hop"})

#: The levers whose plan needs the built-in MNNVL o_proj all-reduce (``MUSESPARK_OPEN_ALLREDUCE=MNNVL``).
HOP_LEVERS: FrozenSet[str] = frozenset({"post_attention_hop"})


def _closure(names: Iterable[str], depends_on: Mapping[str, Sequence[str]]) -> FrozenSet[str]:
    seen = set()
    stack = list(names)
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        stack.extend(depends_on.get(name, ()))
    return frozenset(seen)


def dependents_of(names: Iterable[str], depends_on: Mapping[str, Sequence[str]]) -> FrozenSet[str]:
    """``names`` and every lever of the registry that builds on one of them, transitively."""
    names = frozenset(names)
    return frozenset(name for name in depends_on if _closure((name,), depends_on) & names)


def served(
    base: Iterable[str],
    depends_on: Mapping[str, Sequence[str]],
    mnnvl_o_proj: bool = True,
    s1: Iterable[str] = HYB_S1_LEVERS,
    sm: Optional[int] = None,
) -> FrozenSet[str]:
    """The levers of a TEP composition ``base`` the hybrid serves: in ``HYB_S0_LEVERS`` or the switched-on S1
    levers ``s1`` (a subset of ``HYB_S1_LEVERS``), in the allowlist of SM number ``sm`` (``allowlist``; None: no
    per-SM cut), every dependency served too.

    Without the MNNVL o_proj all-reduce (``mnnvl_o_proj`` False) the post-attention hop and its dependents are left
    out instead of failing its precondition (H3 design 3.6).
    """
    s1 = frozenset(s1)
    if not s1 <= HYB_S1_LEVERS:
        raise ValueError(f"not S1 levers: {sorted(s1 - HYB_S1_LEVERS)}")
    allowed = frozenset(base) & (HYB_S0_LEVERS | s1) & allowlist(sm)
    if not mnnvl_o_proj:
        allowed -= dependents_of(HOP_LEVERS, depends_on)
    return frozenset(name for name in allowed if _closure((name,), depends_on) <= allowed)


def left_out(
    base: Iterable[str],
    depends_on: Mapping[str, Sequence[str]],
    mnnvl_o_proj: bool = True,
    s1: Iterable[str] = HYB_S1_LEVERS,
    sm: Optional[int] = None,
) -> Dict[str, str]:
    """Every lever of ``base`` the hybrid does not serve on SM number ``sm``, and why."""
    s1 = frozenset(s1)
    kept = served(base, depends_on, mnnvl_o_proj, s1, sm)
    on_sm = allowlist(sm)
    allowed = (HYB_S0_LEVERS | s1) & on_sm
    out: Dict[str, str] = {}
    for name in sorted(frozenset(base) - kept):
        if name in REFUSED:
            out[name] = REFUSED[name]
        elif name in HYB_S1_LEVERS and name not in s1:
            out[name] = S1_SWITCHED_OFF[name]
        elif name in HYB_LEVERS and name not in on_sm:
            out[name] = NOT_VALIDATED_ON_SM.format(sm=sm)
        elif name in allowed and not mnnvl_o_proj and name in dependents_of(HOP_LEVERS, depends_on):
            out[name] = "no MNNVL o_proj all-reduce (MUSESPARK_OPEN_ALLREDUCE=MNNVL): the hop is dropped"
        elif name in allowed:
            missing = sorted(_closure((name,), depends_on) - kept - {name})
            out[name] = f"builds on {missing}, which the hybrid does not serve"
        else:
            out[name] = "not in the hybrid allowlist"
    return out


def compositions(
    target_paths: Mapping[Tuple[int, int], object],
    make: Callable[..., object],
    depends_on: Mapping[str, Sequence[str]],
    sms: Iterable[int],
    mnnvl_o_proj: bool = True,
    s1: Iterable[str] = HYB_S1_LEVERS,
) -> Dict[Tuple[int, int], object]:
    """The hybrid's compositions: each TEP ``(sm, 4)`` composition of ``sms``, on ``served`` levers (the SM's own
    allowlist, ``HYB_LEVERS_BY_SM``).

    ``make(served=, topology=, preconditions=)`` builds one (``dispatch.TargetPaths``); the topology and the
    composition preconditions are the TEP composition's.
    """
    out: Dict[Tuple[int, int], object] = {}
    for sm in sms:
        base = target_paths.get((sm, 4))
        if base is None:
            continue
        out[(sm, 4)] = make(
            served=served(base.served, depends_on, mnnvl_o_proj, s1, sm),
            topology=base.topology,
            preconditions=tuple(base.preconditions),
        )
    return out


def filter_snapshot(
    snapshot: Mapping[str, str],
    kept: FrozenSet[str],
    known: Iterable[str],
    prefix: str,
    sep: str,
    require: bool,
    sm: Optional[int] = None,
) -> Tuple[Dict[str, str], List[str]]:
    """``snapshot`` without the lever knobs that name a lever outside ``kept``; and what was dropped.

    A knob ``<prefix><NAME>`` or ``<prefix><NAME><sep><KEY>`` whose lever is in ``known`` (the TEP registry) but not in
    ``kept`` is dropped under ``auto``, and is an error under ``require``. Other names (the ``_DEFAULT`` / ``_ROLE``
    knobs, unknown names, other variables) are left for ``compose`` to validate as TEP does.

    Raises:
        ValueError: under ``require``, naming every such knob.
    """
    known = frozenset(known)
    dropped: List[str] = []
    out: Dict[str, str] = {}
    for name, value in snapshot.items():
        if name.startswith(prefix):
            rest = name[len(prefix) :]
            lever = rest.partition(sep)[0].lower()
            if not rest.startswith("_") and lever in known and lever not in kept:
                why = (
                    REFUSED.get(lever)
                    or S1_SWITCHED_OFF.get(lever)
                    or (NOT_VALIDATED_ON_SM.format(sm=sm) if sm is not None and lever in HYB_LEVERS else None)
                    or "not served by the hybrid target's composition"
                )
                dropped.append(f"{name}={value} ({why})")
                continue
        out[name] = value
    if dropped and require:
        raise ValueError(
            "modeling_v2='require': the hybrid target does not serve the levers these knobs name: "
            + "; ".join(sorted(dropped))
        )
    return out, sorted(dropped)
