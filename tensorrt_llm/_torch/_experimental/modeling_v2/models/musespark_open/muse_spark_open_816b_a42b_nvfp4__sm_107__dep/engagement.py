# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Construction checks of the Muse Spark Open DEP target: the deployment it serves and what every MoE layer runs.

Fail-closed: a deployment the target was not written for, or a MoE layer that resolved to another implementation,
another communication strategy or no model-owned finalize, raises at construction instead of running silently.

Kept free of torch and of modeling imports so the checks run on CPU against stub layers (the tests drive them with
``types.SimpleNamespace`` mappings and layers).
"""

from __future__ import annotations

import collections
import importlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Mapping, Optional, Sequence, Tuple

#: The GPU architecture the target is written for (sm107).
SM = (10, 7)
#: The attention-DP sizes the target serves: one DP group over every rank of one NVL72 clique.
DEP_SIZES = (4, 8, 16, 32)
#: The MoE backend the deployment must ask for (``moe_config.backend``). AUTO is accepted because the identity
#: check below is what pins the implementation each layer resolved to.
MOE_BACKENDS = ("TRTLLM", "AUTO")
#: The implementation every MoE layer must resolve to: NVFP4 TRTLLM-Gen on the quantized layers and FlashInfer's
#: TRTLLM-Gen BF16 leaf on the layers the checkpoint excludes from quantization (0 and 61). Both return the
#: unfinalized triple, which the per-expert post-norm needs (the norm runs before the top-k sum).
IDENTITY_NVFP4 = "trtllm.trtllm_gen.fused_moe.nvfp4"
IDENTITY_BF16 = "flashinfer.trtllm_gen.fused_moe.none"
#: The scheduler kind both leaves declare: the exchange is a host-orchestrated dispatch / combine.
SCHEDULER = "external_comm"
#: The communication strategies the target accepts: the NVLink all-to-alls (NVFP4 dispatch of the pooled 4096-wide
#: row, BF16 combine of the finalized partial sums). AllGatherReduceScatter (the factory's fallback), NcclEP (BF16
#: dispatch only) and DeepEPLowLatency (no finalize-before-combine) are refused.
COMMS = ("NVLinkOneSided", "NVLinkTwoSided")
#: Environment levers that add quantization that are not approved; the target refuses to run with any set.
LOSSY_LEVERS = (
    "MUSESPARK_OPEN_L061_EXPERTS_NVFP4",
    "MUSESPARK_OPEN_CONTEXT_FP8_DENSE",
)
#: The speculative decoding types the target serves (None: no speculation).
SPEC_TYPES = ("DFlash",)

_UNSET = frozenset(("", "0", "false", "off", "no"))


def _name(value: Any) -> str:
    """An enum member's value, or the string of anything else (QuantAlgo, MoESchedulerKind, plain strings)."""
    return str(getattr(value, "value", value))


_ADP_GROUPS = "tensorrt_llm._torch.adp_groups"


def _adp_groups() -> Any:
    """``tensorrt_llm._torch.adp_groups`` (pure Python). Imported normally inside the package; loaded from its file
    when this module runs outside it (the torch-free CPU tests load the target's modules under a synthetic package)."""
    module = sys.modules.get(_ADP_GROUPS)
    if module is not None:
        return module
    if (__package__ or "").startswith("tensorrt_llm."):
        return importlib.import_module(_ADP_GROUPS)
    name = "_mso_dep_adp_groups"
    module = sys.modules.get(name)
    if module is None:
        path = Path(__file__).resolve().parents[5] / "adp_groups.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


def adp_group_tp(m: Any, environ: Optional[Mapping[str, str]] = None) -> int:
    """Ranks per attention-DP group of ``m`` (``TRTLLM_ADPTP_ATTN_TP``): 1 for plain attention DP or no attention DP.
    Raises when the switch is set and an attention-DP ``m`` cannot be grouped (``adp_groups.group_attn_tp``)."""
    return _adp_groups().group_attn_tp(m, environ)


def is_dep(m: Any, environ: Optional[Mapping[str, str]] = None) -> bool:
    """The DEP generation topology: one attention-DP group over every rank, the routed experts split over all of them
    by expert parallelism (DEP4 / DEP8 / DEP16 / DEP32), no pipeline or context parallelism.

    Attention-DP groups (``TRTLLM_ADPTP_ATTN_TP`` > 1: DPxTPy, attention tensor-parallel inside each group) are not
    DEP: the target's attention, KV and MoE row layouts are written for one row set per rank, so a grouped mapping is
    refused here (and routes to the built-in implementation, ``routing._hybrid``)."""
    return bool(
        getattr(m, "enable_attention_dp", False)
        and m.world_size in DEP_SIZES
        and m.tp_size == m.world_size
        and m.moe_ep_size == m.world_size
        and m.moe_tp_size == 1
        and m.pp_size == 1
        and m.cp_size == 1
        and adp_group_tp(m, environ) == 1
    )


def describe_mapping(m: Any) -> str:
    return (
        f"world {m.world_size} tp {m.tp_size} pp {m.pp_size} cp {m.cp_size} moe_ep {m.moe_ep_size} "
        f"moe_tp {m.moe_tp_size} attention_dp {getattr(m, 'enable_attention_dp', None)}"
    )


def lossy_levers(environ: Mapping[str, str]) -> List[str]:
    """The unapproved-quantization levers set in ``environ``."""
    return [
        name for name in LOSSY_LEVERS if environ.get(name, "").strip().lower() not in _UNSET
    ]


def deployment_mismatch(
    mapping: Any,
    *,
    moe_backend: Any,
    quant_algo: Any,
    kv_cache_quant_algo: Any,
    low_precision_combine: bool,
    spec_decoding_type: Optional[str],
    compute_capability: Optional[Tuple[int, int]],
    environ: Mapping[str, str],
) -> Optional[str]:
    """Why this deployment is not one the DEP target serves, or None. The topology test is the one the route takes.

    ``compute_capability`` None (no CUDA device, e.g. a CPU construction test) is not a mismatch; any other value
    must be ``SM``.
    """
    reasons = []
    if not is_dep(mapping, environ):
        reasons.append(f"topology {describe_mapping(mapping)} is not DEP{DEP_SIZES}")
        if getattr(mapping, "enable_attention_dp", False) and adp_group_tp(mapping, environ) > 1:
            reasons.append(
                f"attention-DP groups of {adp_group_tp(mapping, environ)} ranks (TRTLLM_ADPTP_ATTN_TP) run on the "
                "built-in implementation, not on this target"
            )
    if getattr(mapping, "enable_lm_head_tp_in_adp", False):
        reasons.append(
            "enable_lm_head_tp_in_adp is set (the DFlash drafter shares the target head; a vocab-sharded head "
            "under attention DP is not validated on this target)"
        )
    if compute_capability is not None and tuple(compute_capability) != SM:
        reasons.append(f"compute capability {tuple(compute_capability)}, not {SM}")
    if _name(moe_backend).upper() not in MOE_BACKENDS:
        reasons.append(f"moe_backend {_name(moe_backend)}, not one of {MOE_BACKENDS}")
    if _name(quant_algo) != "NVFP4":
        reasons.append(f"checkpoint quantization {_name(quant_algo)}, not NVFP4")
    if _name(kv_cache_quant_algo) != "FP8":
        reasons.append(f"KV cache {_name(kv_cache_quant_algo)}, not FP8")
    if low_precision_combine:
        reasons.append("use_low_precision_moe_combine is set (a quantized combine is extra quantization)")
    if spec_decoding_type is not None and spec_decoding_type not in SPEC_TYPES:
        reasons.append(f"speculative decoding {spec_decoding_type}, not one of {SPEC_TYPES} or none")
    lossy = lossy_levers(environ)
    if lossy:
        reasons.append(f"unapproved quantization levers set: {', '.join(lossy)}")
    return "; ".join(reasons) or None


@dataclass(frozen=True)
class MoeLayerIdentity:
    """What one MoE layer's experts run, as the identity log prints it."""

    impl: str
    identity: str
    comm: str


def _layer_moe(layer: Any) -> Any:
    return getattr(layer, "feed_forward", None)


def moe_engagement(
    layers: Sequence[Any], bf16_layers: Iterable[int]
) -> Tuple[List[MoeLayerIdentity], List[Any]]:
    """The identity of every layer's MoE, and each layer's communication object; raises unless all of them are the
    target's.

    Every decoder layer of this checkpoint carries a MoE (``feed_forward``). Per layer: the backend's declared
    identity is ``IDENTITY_BF16`` on ``bf16_layers`` and ``IDENTITY_NVFP4`` elsewhere (matched by the declared
    identity, never by family membership: the resolver serves a layer every TRTLLM leaf rejects with a CUTLASS
    fallback that finalizes internally); its scheduler is ``SCHEDULER``; its communication strategy is one of
    ``COMMS`` and supports finalize-before-combine; and the MoE's ``unfinalized_combine_fn`` is the layer's own
    ``finalize`` (the per-expert post-norm on the dispatched rows, before the combine).
    """
    bf16 = frozenset(bf16_layers)
    if not layers:
        raise RuntimeError("the Muse Spark Open DEP target found no decoder layer")
    identities, comms, refused = [], [], []
    for idx in sorted(bf16 - set(range(len(layers)))):
        refused.append(f"layer {idx}: named BF16 but not built ({len(layers)} layers)")
    for idx, layer in enumerate(layers):
        moe = _layer_moe(layer)
        experts = getattr(moe, "experts", None)
        if experts is None:
            refused.append(f"layer {idx}: no MoE experts")
            comms.append(None)
            continue
        backend = getattr(experts, "backend", experts)
        impl = type(backend)
        declared = str(getattr(getattr(impl, "descriptor", None), "identity", None))
        want = IDENTITY_BF16 if idx in bf16 else IDENTITY_NVFP4
        scheduler = _name(getattr(backend, "scheduler_kind", None))
        comm = getattr(experts, "comm", None)
        comm_name = type(comm).__name__ if comm is not None else "None"
        reasons = []
        if declared != want:
            reasons.append(f"{impl.__name__} identity {declared}, not {want}")
        if scheduler != SCHEDULER:
            reasons.append(f"scheduler {scheduler}, not {SCHEDULER}")
        if comm_name not in COMMS:
            reasons.append(f"communication {comm_name}, not one of {COMMS}")
        else:
            supports = getattr(comm, "supports_finalize_before_combine", None)
            if supports is None or not supports():
                reasons.append(f"communication {comm_name} does not support finalize-before-combine")
        finalize = getattr(moe, "finalize", None)
        registered = getattr(experts, "unfinalized_combine_fn", None)
        if finalize is None or registered is None or registered != finalize:
            reasons.append("the layer's finalize is not the MoE's unfinalized_combine_fn")
        comms.append(comm)
        if reasons:
            refused.append(f"layer {idx}: " + ", ".join(reasons))
            continue
        identities.append(MoeLayerIdentity(impl=impl.__name__, identity=declared, comm=comm_name))
    if refused:
        raise RuntimeError(
            "the Muse Spark Open DEP target requires every MoE layer on TRTLLM-Gen (NVFP4, BF16 on the excluded "
            "layers) with an NVLink all-to-all and the model-owned finalize; refused: " + "; ".join(refused)
        )
    return identities, comms


def comm_drift(layers: Sequence[Any], comms: Sequence[Any]) -> Optional[str]:
    """Which layers' MoE communication object is no longer the one checked at construction, or None.

    ``ConfigurableMoE`` swaps a strategy for ``AllGatherReduceScatter`` at run time when a step's token counts do not
    fit the all-to-all workspace; this catches that swap on the next forward.
    """
    moved = [
        f"layer {idx}: {type(getattr(_layer_moe(layer).experts, 'comm', None)).__name__}"
        for idx, (layer, comm) in enumerate(zip(layers, comms))
        if getattr(_layer_moe(layer).experts, "comm", None) is not comm
    ]
    return "; ".join(moved) or None


def identity_lines(rank: int, world: int, identities: List[MoeLayerIdentity]) -> List[str]:
    """One log line per distinct layer identity, with its layer count."""
    counts = collections.Counter(identities)
    return [
        f"[MSO DEP] rank {rank}/{world} MoE {ident.identity} x{count} impl={ident.impl} comm={ident.comm}"
        for ident, count in counts.items()
    ]
