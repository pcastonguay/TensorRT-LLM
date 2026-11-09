# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""When the hybrid target takes an attention-DP-groups deployment (``routing._hybrid``), and why not otherwise.

Kept free of torch and of modeling imports, so the routing tests run without either (like the DEP target's
engagement module): the group helpers come from ``tensorrt_llm/_torch/adp_groups.py`` (pure Python), loaded by file
when this module runs outside the package.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

from . import group_view as _group_view
from . import switches as _switches

#: The GPU architectures the target is routed on. sm_103 (GB300) in S0; (10, 7) joins at the sm107 retarget, after the
#: (107, 4) TEP composition is checked under the group view.
HYB_SMS: Tuple[Tuple[int, int], ...] = ((10, 3),)
#: Ranks per attention group, and the group counts served.
ATTN_TP = _group_view.ATTN_TP
HYB_GROUPS = _group_view.GROUPS

_ADP_GROUPS = "tensorrt_llm._torch.adp_groups"


def _adp_groups() -> Any:
    """``tensorrt_llm._torch.adp_groups``; loaded from its file outside the package (torch-free tests)."""
    module = sys.modules.get(_ADP_GROUPS)
    if module is not None:
        return module
    if (__package__ or "").startswith("tensorrt_llm."):
        return importlib.import_module(_ADP_GROUPS)
    name = "_mso_hyb_adp_groups"
    module = sys.modules.get(name)
    if module is None:
        path = Path(__file__).resolve().parents[5] / "adp_groups.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


def adp_group_tp(m: Any, environ: Optional[Mapping[str, str]] = None) -> int:
    """Ranks per attention-DP group of ``m`` (1 without attention DP or groups). Raises on a malformed switch."""
    if not getattr(m, "enable_attention_dp", False):
        return 1
    return _adp_groups().group_attn_tp(m, environ)


def is_hyb(m: Any, environ: Optional[Mapping[str, str]] = None) -> bool:
    """Whether ``m`` is an attention-DP-groups mapping (``TRTLLM_ADPTP_ATTN_TP`` > 1 under attention DP)."""
    return adp_group_tp(m, environ) > 1


def opted_in() -> bool:
    """``TRTLLM_MSO_ENABLE_HYB=1`` and not ``TRTLLM_MSO_DISABLE_HYB=1`` (read once at import, ``switches``)."""
    return _switches.enabled(_switches.HYB)


def describe_parallel(m: Any) -> str:
    return (
        f"ws={m.world_size} tp={m.tp_size} moe_ep={m.moe_ep_size} moe_tp={m.moe_tp_size} pp={m.pp_size} "
        f"cp={m.cp_size} attention_dp={getattr(m, 'enable_attention_dp', False)}"
    )


def refusal(
    m: Any,
    compute_capability: Tuple[int, int],
    shape_matches: bool,
    environ: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """None when the hybrid target serves this grouped deployment, else the first failing precondition, as a fact.

    In order: the opt-in switch, the GPU, the checkpoint shape, the group size, the group count, the parallel layout
    (world == tp == moe_ep == 4G, moe_tp == pp == cp == 1, attention DP on). Raises (ValueError) on a malformed
    ``TRTLLM_ADPTP_ATTN_TP``, as the built-in path does.
    """
    t = adp_group_tp(m, environ)
    if not opted_in():
        return "the hybrid target is opt-in (TRTLLM_MSO_ENABLE_HYB=1)"
    cap = tuple(compute_capability) if compute_capability is not None else None
    if cap not in HYB_SMS:
        served = ", ".join(f"sm{10 * a + b}" for a, b in HYB_SMS)
        return f"sm{'?' if cap is None else 10 * cap[0] + cap[1]} not in the hybrid target's GPUs ({served})"
    if not shape_matches:
        return "not Muse-Spark-Open-816B-A42B"
    if t != ATTN_TP:
        return f"attention TP {t} per group; the target is written for TP{ATTN_TP} groups (TEP4 head geometry)"
    world = int(m.world_size)
    groups = world // t if world % t == 0 else None
    if groups not in HYB_GROUPS:
        return f"{world / t:g} groups; served: {', '.join(str(g) for g in HYB_GROUPS)}"
    if not (
        world == int(m.tp_size) == int(m.moe_ep_size) == t * groups
        and int(m.moe_tp_size) == 1
        and int(m.pp_size) == 1
        and int(m.cp_size) == 1
        and getattr(m, "enable_attention_dp", False)
    ):
        return f"parallel {describe_parallel(m)}: not DPxTP{ATTN_TP}-EP{t * groups}"
    return None
