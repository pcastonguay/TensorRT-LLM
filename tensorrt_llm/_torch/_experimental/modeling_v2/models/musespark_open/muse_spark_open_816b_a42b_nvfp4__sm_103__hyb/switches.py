# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Switches of the Muse Spark Open hybrid target (each target keeps its own copy: targets share only the catalog).

The target is off by default: ``TRTLLM_MSO_ENABLE_HYB=1`` routes attention-DP groups of TP4 (DPxTP4-EP) to it
(routing.py), and ``TRTLLM_MSO_DISABLE_HYB=1`` keeps the built-in model even then.

Items that are on by default are turned off with ``TRTLLM_MSO_DISABLE_<ID>=1``; items that are off by default are
turned on with ``TRTLLM_MSO_ENABLE_<ID>=1``, and the item's ``TRTLLM_MSO_DISABLE_<ID>`` still wins. Each item names
its id where it is read. The environment is read once, at import, so every rank and every step of a process sees the
same setting (a step must not change its graph mid-run).

Values (case-insensitive, surrounding blanks ignored): ``1`` / ``true`` / ``on`` / ``yes`` set a switch; empty /
``0`` / ``false`` / ``off`` / ``no`` leave it unset; anything else is malformed.

Scope (review F6): this module reads only the variables of its own items (``ITEMS``); other targets' switches
(``TRTLLM_MSO_ENABLE_DEP``, ...) are theirs to read. A malformed value never raises at import -- routing imports this
module for every grouped deployment, and a deployment that leaves the hybrid off must keep getting the built-in
model, whatever else is set. It raises where it matters, naming the variable:

* the opt-in pair (``TRTLLM_MSO_ENABLE_HYB`` / ``TRTLLM_MSO_DISABLE_HYB``) when routing reads it (``enabled(HYB)``),
  so a typo in the hybrid's own switch still fails loudly instead of silently keeping the built-in model;
* an item's own pair when the target reads that item (``enabled`` / ``disabled``), and every item's pair when the
  target is built (``check_items``): once opted in, a typo in any hybrid item fails loudly.
"""

from __future__ import annotations

import os
from typing import Dict, FrozenSet, Mapping, Optional, Tuple

ENABLE_PREFIX = "TRTLLM_MSO_ENABLE_"
DISABLE_PREFIX = "TRTLLM_MSO_DISABLE_"
_SET = frozenset(("1", "true", "on", "yes"))
_UNSET = frozenset(("", "0", "false", "off", "no"))

# Item ids.
#: Route attention-DP groups of TP4 to this target (default off).
HYB = "HYB"
#: S0b router 5a: the router beside the pool GEMM on the built-in MoE's EP layers (default on inside this target).
HYB_ROUTER_OVERLAP = "HYB_ROUTER_OVERLAP"
#: S1b: the multi-request post-attention hop (9..1024-row decode steps), its 1024-row transport built at load
#: (default on inside this target).
HYB_WIDE_HOP = "HYB_WIDE_HOP"
#: S1d: the per-layer MoE group all-gather folded into the post-FFN boundary (row-slice unpool transport; default on
#: inside this target).
HYB_UNPOOL_ROWS = "HYB_UNPOOL_ROWS"
#: E2: the drafter's MLPs TP4 over the attention group instead of replicated (``drafter.py``; default off).
HYB_DRAFTER_TP = "HYB_DRAFTER_TP"
#: E2: the drafter's DFlash 2 block convolutions on the TEP fused kernel (``drafter.py``; bitwise; default off).
HYB_DRAFTER_CONV = "HYB_DRAFTER_CONV"
#: hyb-skew: static EP placement at load (``expert_placement.py``; default off, needs ``EXPERT_PLACEMENT_FILE_ENV``).
HYB_EXPERT_PLACEMENT = "HYB_EXPERT_PLACEMENT"
#: The placement file of ``HYB_EXPERT_PLACEMENT`` (a value, not a switch; read only when the item is on).
EXPERT_PLACEMENT_FILE_ENV = "TRTLLM_MSO_HYB_EXPERT_PLACEMENT_FILE"
#: E5: the MoE finalize stores BF16 straight into the one-sided combine's workspace (``finalize_combine.py``; default
#: off, bitwise).
HYB_FINALIZE_INTO_COMBINE = "HYB_FINALIZE_INTO_COMBINE"
#: E3: the LM head split over the vocabulary across each group, logits all-gathered over the group (``vocab_head.py``;
#: default off: ``TRTLLM_MSO_ENABLE_HYB_VOCAB_HEAD=1``).
HYB_VOCAB_HEAD = "HYB_VOCAB_HEAD"
#: hyb-glue (default off): drop the per-layer glue kernels around the built-in EP MoE -- the finalize's FP32
#: -> BF16 cast (``HYB_GLUE_FIN``), the routing scales' FP32 -> BF16 cast (``HYB_GLUE_SCALES``) and, under S1d, the
#: unpool publish copy (``HYB_GLUE_UNPOOL``: the 9..32-row unpool runs flashinfer's split-K straight into the slot).
#: ``TRTLLM_MSO_ENABLE_HYB_GLUE=1`` turns all three on; each piece's ``TRTLLM_MSO_DISABLE_<id>=1`` turns it off.
HYB_GLUE = "HYB_GLUE"
HYB_GLUE_FIN = "HYB_GLUE_FIN"
HYB_GLUE_SCALES = "HYB_GLUE_SCALES"
HYB_GLUE_UNPOOL = "HYB_GLUE_UNPOOL"
#: hyb-glue: the 9..32-row replicated pool GEMM on flashinfer's split-K (``glue.POOL_WIDE_STEPS``).
HYB_GLUE_POOL = "HYB_GLUE_POOL"
#: hyb3-draft D1: the drafter's head, soft cap and candidate top-k on each rank's vocabulary shard, the (value, id)
#: candidates merged over the group (``draft_head.py``; default off, needs ``HYB_VOCAB_HEAD``; bitwise).
HYB_DRAFT_TOPK = "HYB_DRAFT_TOPK"
#: hyb3-draft D2: the target's verify sampler on the gathered BF16 row, soft cap in registers (the TEP
#: ``split_sampler`` on the group view, ``split_head.py``; default off, needs ``HYB_VOCAB_HEAD``; bitwise).
HYB_SPLIT_SAMPLER = "HYB_SPLIT_SAMPLER"
#: Every item this module reads.
ITEMS: FrozenSet[str] = frozenset(
    {
        HYB,
        HYB_ROUTER_OVERLAP,
        HYB_WIDE_HOP,
        HYB_UNPOOL_ROWS,
        HYB_DRAFTER_TP,
        HYB_DRAFTER_CONV,
        HYB_EXPERT_PLACEMENT,
        HYB_FINALIZE_INTO_COMBINE,
        HYB_VOCAB_HEAD,
        HYB_GLUE,
        HYB_GLUE_FIN,
        HYB_GLUE_SCALES,
        HYB_GLUE_UNPOOL,
        HYB_GLUE_POOL,
        HYB_DRAFT_TOPK,
        HYB_SPLIT_SAMPLER,
    }
)


def is_set(name: str, value: str) -> bool:
    """Whether the switch variable ``name`` is set to ``value``; raises on a value of neither kind."""
    word = value.strip().lower()
    if word in _SET:
        return True
    if word in _UNSET:
        return False
    raise ValueError(
        f"{name}={value!r}: expected 1 / true / on / yes (set) or 0 / false / off / no / empty (unset)"
    )


def read(environ: Mapping[str, str], prefix: str) -> FrozenSet[str]:
    """The item ids whose ``<prefix><ID>`` variable is set in ``environ`` (any id; raises on a malformed value)."""
    return frozenset(
        name[len(prefix) :]
        for name, value in environ.items()
        if name.startswith(prefix) and is_set(name, value)
    )


def scan(
    environ: Mapping[str, str], items: FrozenSet[str] = ITEMS
) -> Tuple[FrozenSet[str], FrozenSet[str], Dict[str, str]]:
    """``(enabled, disabled, malformed)`` over the variables of ``items`` only; never raises.

    ``malformed`` maps each malformed variable of an item to the error ``is_set`` gives for it.
    """
    enabled, disabled, malformed = set(), set(), {}
    for item in items:
        for prefix, out in ((ENABLE_PREFIX, enabled), (DISABLE_PREFIX, disabled)):
            name = prefix + item
            value = environ.get(name)
            if value is None:
                continue
            try:
                if is_set(name, value):
                    out.add(item)
            except ValueError as error:
                malformed[name] = str(error)
    return frozenset(enabled), frozenset(disabled), malformed


def unknown_items(environ: Mapping[str, str]) -> Tuple[str, ...]:
    """Review G6: the ``TRTLLM_MSO_{ENABLE,DISABLE}_HYB*`` variables of ``environ`` that name no item (``ITEMS``).

    ``scan`` reads exact item names only, so a misspelled kill switch (``TRTLLM_MSO_DISABLE_HYB_UNPOOL_ROW=1``) would
    be ignored and its lever stay on; the shell warns about each of these once it is built. Never raises.
    """
    return tuple(
        sorted(
            name
            for name in environ
            for prefix in (ENABLE_PREFIX, DISABLE_PREFIX)
            if name.startswith(prefix + HYB) and name[len(prefix) :] not in ITEMS
        )
    )


# The item ids switched on / off in this process, the malformed variables and the unknown hybrid names, read once at
# import.
_ENABLED, _DISABLED, _MALFORMED = scan(os.environ)
_UNKNOWN = unknown_items(os.environ)


def unknown() -> Tuple[str, ...]:
    """The unknown ``TRTLLM_MSO_{ENABLE,DISABLE}_HYB*`` names of this process (``unknown_items``, read at import)."""
    return _UNKNOWN


def _check(item_id: str) -> None:
    """Raise when one of ``item_id``'s two variables is malformed."""
    bad = [
        _MALFORMED[name]
        for name in (ENABLE_PREFIX + item_id, DISABLE_PREFIX + item_id)
        if name in _MALFORMED
    ]
    if bad:
        raise ValueError("; ".join(bad))


def check_items() -> None:
    """Raise, naming every malformed variable of this target's items (called when the target is built)."""
    if _MALFORMED:
        raise ValueError("; ".join(_MALFORMED[name] for name in sorted(_MALFORMED)))


def enabled(item_id: str) -> bool:
    """Whether a default-off item is on: ``TRTLLM_MSO_ENABLE_<item_id>`` set and its disable switch unset.

    Raises (ValueError) when one of the item's own two variables is malformed.
    """
    _check(item_id)
    return item_id in _ENABLED and item_id not in _DISABLED


def disabled(item_id: str) -> bool:
    """Whether ``TRTLLM_MSO_DISABLE_<item_id>`` turned a default-on item off.

    Raises (ValueError) when one of the item's own two variables is malformed.
    """
    _check(item_id)
    return item_id in _DISABLED


def expert_placement_file(environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The placement file when ``HYB_EXPERT_PLACEMENT`` is on, else None (the built-in contiguous expert ownership).

    Raises (ValueError) when the item is on without a file, or on a malformed switch value.
    """
    if environ is None:
        on = enabled(HYB_EXPERT_PLACEMENT)
        environ = os.environ
    else:
        en, dis, bad = scan(environ, frozenset({HYB_EXPERT_PLACEMENT}))
        if bad:
            raise ValueError("; ".join(bad.values()))
        on = HYB_EXPERT_PLACEMENT in en and HYB_EXPERT_PLACEMENT not in dis
    if not on:
        return None
    path = environ.get(EXPERT_PLACEMENT_FILE_ENV, "").strip()
    if not path:
        raise ValueError(
            f"{ENABLE_PREFIX}{HYB_EXPERT_PLACEMENT}=1 needs the placement file in {EXPERT_PLACEMENT_FILE_ENV}"
        )
    return path
