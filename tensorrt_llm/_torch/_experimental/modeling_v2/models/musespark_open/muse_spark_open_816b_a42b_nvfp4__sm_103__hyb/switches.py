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
``0`` / ``false`` / ``off`` / ``no`` leave it unset; anything else raises at import, naming the variable, so a typo
fails loudly instead of silently turning an item on or off.
"""

from __future__ import annotations

import os
from typing import FrozenSet, Mapping

ENABLE_PREFIX = "TRTLLM_MSO_ENABLE_"
DISABLE_PREFIX = "TRTLLM_MSO_DISABLE_"
_SET = frozenset(("1", "true", "on", "yes"))
_UNSET = frozenset(("", "0", "false", "off", "no"))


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
    """The item ids whose ``<prefix><ID>`` variable is set in ``environ``."""
    return frozenset(
        name[len(prefix) :]
        for name, value in environ.items()
        if name.startswith(prefix) and is_set(name, value)
    )


# The item ids switched on / off in this process, read once at import.
_ENABLED: FrozenSet[str] = read(os.environ, ENABLE_PREFIX)
_DISABLED: FrozenSet[str] = read(os.environ, DISABLE_PREFIX)


def enabled(item_id: str) -> bool:
    """Whether a default-off item is on: ``TRTLLM_MSO_ENABLE_<item_id>`` set and its disable switch unset."""
    return item_id in _ENABLED and item_id not in _DISABLED


def disabled(item_id: str) -> bool:
    """Whether ``TRTLLM_MSO_DISABLE_<item_id>`` turned a default-on item off."""
    return item_id in _DISABLED


# Item ids.
#: Route attention-DP groups of TP4 to this target (default off).
HYB = "HYB"
#: S0b router 5a: the router beside the pool GEMM on the built-in MoE's EP layers (default on inside this target).
HYB_ROUTER_OVERLAP = "HYB_ROUTER_OVERLAP"
#: S0b S4: CUDA-graph padding rows routed to no expert (default on inside this target once installed).
HYB_PAD_MASK = "HYB_PAD_MASK"
