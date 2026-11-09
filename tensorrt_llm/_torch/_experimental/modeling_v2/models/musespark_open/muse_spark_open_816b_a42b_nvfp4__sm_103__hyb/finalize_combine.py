# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""E5: the built-in MoE's finalize stores BF16 straight into the one-sided combine's workspace
(``switches.HYB_FINALIZE_INTO_COMBINE``, default off).

Port of the DEP target's ``finalize_combine`` (itself a port of a DEP4
``dep4_finalize_into_combine``) onto the hybrid's group path, extended to the finalize kernel the hybrid actually runs.

On every all-to-all MoE layer the built-in call runs, after the experts, ``ExternalCommMoEScheduler
._finalize_before_combine``: the layer's ``finalize`` (per-expert post-norm + top-k sum on the ``ep_size x max tokens
per rank`` dispatched rows, FP32 out), then ``.to(bfloat16)`` (one cast kernel), then ``NVLinkOneSided.combine``
whose ``moeA2APrepareCombineKernel`` copies that BF16 tensor into this rank's combine payload region. With the switch:

1. ``FinalizeIntoCombine`` replaces ``experts.unfinalized_combine_fn``. It takes the combine payload region of this
   rank's workspace (``get_combine_payload_tensor_in_workspace``, BF16, ``[ep_size * t_max, hidden]``) and runs the
   built-in ``moe.finalize`` with BOTH of its kernel launches swapped, for this call only, for launches that store
   BF16 into that region: the tile kernel ``_post_expert_norm_combine_kernel`` (what the hybrid runs: S1 recipes leave
   ``MUSESPARK_OPEN_LARGE_FINALIZE_SPARSE`` off) and the sparse-slot kernel (the DEP port's case). Any other branch of
   the built-in (CPU / empty / non-row-major reference composition) is cast into the region (``out.copy_``).
   It marks the strategy armed and returns the region, so the scheduler's ``.to(bfloat16)`` is a no-op.
2. The layer's ``NVLinkOneSided`` is re-classed to a layout-compatible direct subclass whose ``combine`` runs with
   ``payload_in_workspace`` set when armed (restored in a ``finally``): the prepare kernel stages nothing.

Removes per layer: the FP32 -> BF16 cast kernel, the FP32 write + read of the finalize output, and the payload staging
copy of the prepare-combine kernel.

Numerics: bitwise. The kernels are the built-in ones, unchanged; only the output pointer's element type differs, and
Triton's FP32 -> BF16 store rounds to nearest even, as ``Tensor.to(bfloat16)`` does (device test
``test_mso_hyb_finalize_combine_device.py``: torch.equal vs the built-in finalize + cast).

Ownership of the region: the DEP port's argument (its module docstring) holds unchanged -- the hybrid's MoE is the
built-in one on its row slice, with the same scheduler, strategy and stream order; only the row count differs.
Refused at install: a low-precision combine, a CFT-capable workspace, a foreign finalize hook, no one-sided layer.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import triton

from tensorrt_llm._torch.models import modeling_musespark_open as _builtin

from .switches import DISABLE_PREFIX, ENABLE_PREFIX, HYB_FINALIZE_INTO_COMBINE

TAG = "[musespark_open hyb] finalize_into_combine"
DISABLE_HINT = (
    f"unset {ENABLE_PREFIX}{HYB_FINALIZE_INTO_COMBINE} (or set {DISABLE_PREFIX}{HYB_FINALIZE_INTO_COMBINE}=1) to keep "
    "the built-in finalize, cast and staged combine"
)
PAYLOAD_DTYPE = torch.bfloat16


class _IntoLaunch:
    """Stands in for one of the built-in finalize launches; runs the same Triton kernel into ``out``."""

    def __init__(self, out: torch.Tensor, sparse: bool) -> None:
        self.out = out
        self.sparse = sparse
        self.used = False

    def __call__(
        self,
        gemm2_output,
        expanded_idx_to_permuted_idx,
        routing_weights,
        norm_weight,
        eps,
        *,
        num_tokens: int,
        top_k: int,
        hidden_size: int,
        num_warps: int = _builtin._FINALIZE_NUM_WARPS,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        # out_dtype (hyb-glue's finalize dtype; the built-in passes FP32 when glue is off): ignored here, the
        # launch stores the payload's own BF16 (what the caller casts to anyway, so its cast stays a no-op).
        del out_dtype
        out = self.out
        if tuple(out.shape) != (num_tokens, hidden_size) or out.stride(0) != hidden_size or out.stride(1) != 1:
            raise RuntimeError(f"{TAG}: payload {tuple(out.shape)} for {num_tokens} x {hidden_size}")
        common = (
            out,
            gemm2_output,
            expanded_idx_to_permuted_idx.reshape(-1),
            routing_weights.reshape(-1),
            norm_weight,
            gemm2_output.stride(0),
            gemm2_output.shape[0],
            eps,
        )
        if self.sparse:
            _builtin._post_expert_norm_combine_sparse_kernel[(num_tokens,)](
                *common,
                TOP_K=top_k,
                HIDDEN=hidden_size,
                BLOCK_H=triton.next_power_of_2(hidden_size),
                num_warps=_builtin._SPARSE_FINALIZE_NUM_WARPS,
            )
        else:
            _builtin._post_expert_norm_combine_kernel[(num_tokens,)](
                *common,
                TOP_K=top_k,
                HIDDEN=hidden_size,
                BLOCK_K=triton.next_power_of_2(top_k),
                BLOCK_H=triton.next_power_of_2(hidden_size),
                num_warps=num_warps,
            )
        self.used = True
        return out


def finalize_into(moe, gemm2_output, expanded_idx_to_permuted_idx, routing_weights, rows: int, out: torch.Tensor):
    """``out.copy_(moe.finalize(...).to(out.dtype))`` without the FP32 intermediate when the built-in picks one of its
    two Triton kernels (both launches swapped for this call only, restored in a ``finally``). Returns ``out``."""
    tile, sparse = _IntoLaunch(out, sparse=False), _IntoLaunch(out, sparse=True)
    saved = (_builtin._fused_post_expert_norm_combine, _builtin._sparse_post_expert_norm_combine)
    _builtin._fused_post_expert_norm_combine = tile
    _builtin._sparse_post_expert_norm_combine = sparse
    try:
        combined = moe.finalize(gemm2_output, expanded_idx_to_permuted_idx, routing_weights, rows)
    finally:
        _builtin._fused_post_expert_norm_combine, _builtin._sparse_post_expert_norm_combine = saved
    if (tile.used or sparse.used) and combined is out:
        return out
    out.copy_(combined)
    return out


class FinalizeIntoCombine:
    """A layer's ``unfinalized_combine_fn`` under the switch (module docstring, step 1)."""

    def __init__(self, moe) -> None:
        self.moe = moe

    def __call__(
        self,
        gemm2_output: torch.Tensor,
        expanded_idx_to_permuted_idx: torch.Tensor,
        routing_weights: torch.Tensor,
        num_tokens: int,
        token_selected_slots: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del token_selected_slots  # the post-expert norm is the same for every expert (built-in finalize)
        moe = self.moe
        comm = moe.experts.comm
        state = getattr(comm, "_dispatch_state", None) or {}
        t_max = state.get("runtime_max_tokens_per_rank")
        if state.get("phase") != "dispatched" or t_max is None:
            raise RuntimeError(
                f"{TAG}: the finalize ran without a dispatched all-to-all (phase {state.get('phase')!r}); {DISABLE_HINT}"
            )
        t_max = int(t_max)
        if num_tokens != comm.ep_size * t_max:
            raise RuntimeError(
                f"{TAG}: {num_tokens} dispatched rows, not ep_size {comm.ep_size} x {t_max}; {DISABLE_HINT}"
            )
        hidden = moe.experts.hidden_size
        payload = comm.get_combine_payload_tensor_in_workspace(t_max, hidden, PAYLOAD_DTYPE).view(num_tokens, hidden)
        finalize_into(moe, gemm2_output, expanded_idx_to_permuted_idx, routing_weights, num_tokens, payload)
        comm._hyb_fic_armed = True
        return payload


_FIC_BASE = "_hyb_fic_base"
_CLASSES: dict = {}


def _with_mixin(base: type) -> type:
    """The direct single-inheritance subclass of ``base`` (``__slots__ = ()``, so ``obj.__class__`` assignment is
    accepted) whose ``combine`` claims an armed payload and whose ``reset_state`` disarms."""
    if _FIC_BASE in vars(base):
        return base
    mixed = _CLASSES.get(base)
    if mixed is not None:
        return mixed

    def combine(self, final_hidden_states, **kwargs):
        prior = self.payload_in_workspace
        armed = self._hyb_fic_armed
        self._hyb_fic_armed = False
        self.payload_in_workspace = bool(prior or armed)
        try:
            return base.combine(self, final_hidden_states, **kwargs)
        finally:
            self.payload_in_workspace = prior

    def reset_state(self):
        self._hyb_fic_armed = False
        base.reset_state(self)

    namespace = {
        "__module__": __name__,
        "__qualname__": base.__qualname__ + "HybFinalizeIntoCombine",
        "__slots__": (),
        _FIC_BASE: base,
        "_hyb_fic_armed": False,
        "combine": combine,
        "reset_state": reset_state,
    }
    mixed = type(base)(base.__name__ + "HybFinalizeIntoCombine", (base,), namespace)
    _CLASSES[base] = mixed
    return mixed


def _one_sided_class():
    from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided

    return NVLinkOneSided


def refusals(text_model, one_sided: Optional[type] = None):
    """``(chosen, reasons)``: the ``(moe, experts, comm)`` of every hookable layer, and why any layer cannot take it."""
    one_sided = _one_sided_class() if one_sided is None else one_sided
    chosen, refused = [], []
    for idx, layer in enumerate(text_model.layers):
        moe = getattr(layer, "feed_forward", None)
        experts = getattr(moe, "experts", None)
        comm = getattr(experts, "comm", None)
        if not isinstance(comm, one_sided):
            continue
        why = []
        if getattr(comm, "use_low_precision_combine", False):
            why.append("a low-precision combine")
        if getattr(comm, "can_use_cft_counted_writes", False):
            why.append("a CFT-capable workspace (counted-write combine)")
        if not hasattr(comm, "__dict__"):
            why.append(f"a {type(comm).__name__} without an instance __dict__")
        hook = getattr(experts, "unfinalized_combine_fn", None)
        if hook is None or hook != getattr(moe, "finalize", None):
            why.append("its unfinalized_combine_fn is not the layer's finalize")
        if getattr(experts, "hidden_size", None) != getattr(moe, "expert_hidden_size", None):
            why.append(
                f"experts hidden {getattr(experts, 'hidden_size', None)} != finalize hidden "
                f"{getattr(moe, 'expert_hidden_size', None)}"
            )
        if why:
            refused.append(f"layer {idx}: " + ", ".join(why))
        else:
            chosen.append((moe, experts, comm))
    if not chosen and not refused:
        refused.append("no MoE layer has a one-sided all-to-all")
    return chosen, refused


def install(text_model, one_sided: Optional[type] = None) -> str:
    """Hook every one-sided layer (all or none). Returns the engagement-log summary.

    Raises:
        ValueError: naming every refused layer (nothing is changed then) and ``DISABLE_HINT``.
    """
    chosen, refused = refusals(text_model, one_sided)
    if refused:
        raise ValueError(f"{TAG} cannot hook: " + "; ".join(refused) + f"; {DISABLE_HINT}")
    for moe, experts, comm in chosen:
        mixed = _with_mixin(type(comm))
        if type(comm) is not mixed:
            comm.__class__ = mixed
        comm._hyb_fic_armed = False
        experts.unfinalized_combine_fn = FinalizeIntoCombine(moe)
    return f"on ({len(chosen)} a2a MoE layers)"
