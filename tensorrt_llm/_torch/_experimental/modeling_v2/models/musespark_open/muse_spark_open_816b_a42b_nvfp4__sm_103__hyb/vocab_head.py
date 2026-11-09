# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""E3 group vocabulary head (opt-in, ``TRTLLM_MSO_ENABLE_HYB_VOCAB_HEAD=1``): the LM head split over the vocabulary
across the ranks of each attention-DP group instead of replicated on every rank.

Under attention-DP groups every rank of a group runs the LM head on the same rows (the group's requests), and the
built-in head is replicated (``LMHead`` drops tensor parallelism under attention DP), so each rank reads the whole
``vocab x hidden`` BF16 weight twice a decode step: once for the target's verify logits, once for the DFlash drafter,
which borrows the target's ``lm_head`` module. On GB300 DP4TP4-EP16 at 2 users/GPU that is two 64-row
``nvjet 448x64`` GEMMs of 0.55 ms each (GB300 profile).

With the switch on, after the checkpoint load each rank keeps rows ``[r * s, (r + 1) * s)`` of the head weight
(``s = ceil(vocab / t)``, ``r`` = the rank's place in its group of ``t``; the tail shard zero-padded) and the head's
``forward`` becomes:

1. ``Linear``'s own GEMM on the shard (same dispatch as the built-in head: low-M / cuBLASLt), ``[n, s]`` BF16;
2. one NCCL all-gather over the group (``distributed.ops.allgather`` on the group view), ``[t * n, s]``;
3. one copy that lays the shards side by side and widens to FP32, ``[n, vocab]`` (the built-in ``LogitsProcessor``
   widens to FP32 right after the head, so its ``.float()`` becomes a no-op).

Numerics: every logit is the dot product of the same BF16 row of the weight with the same hidden row, accumulated in
FP32 and rounded to BF16, as in the built-in head; only the GEMM kernel cuBLAS (or the low-M dispatcher) picks for the
narrower ``N`` may differ, which can change the accumulation order over ``hidden`` (reduction order only). The
gathered logits are identical on every rank of a group (the replicated head could differ by a per-rank autotuned
kernel; the DFlash leader copy (review M1) stays in place either way).

Collective discipline: the all-gather is over the rank's group only; every rank of a group runs the head on the same
rows (the target on the group's requests, the drafter on the group's generation requests), so the group's ranks
reach it together. Zero rows run no collective. The head is captured in the CUDA graphs like the rest of the step.

``out_features`` / ``vocab_size_padded`` / ``num_embeddings`` are unchanged (the executor and the sampler read them);
only ``weight`` (now the shard) and ``forward`` change. The embedding is untouched: a tied embedding keeps its own
reference to the full table.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch.nn import Parameter

TAG = "[musespark_open hyb]"
#: The attribute marking an installed head (the install is idempotent per module).
MARK = "_hyb_vocab_head"


def refusal(lm_head: Any, group_size: int) -> Optional[str]:
    """Why ``lm_head`` cannot be split over a group of ``group_size`` ranks (None: it can). Structural, so every rank
    sees the same answer."""
    from tensorrt_llm._torch.modules.embedding import LMHead

    if group_size < 2:
        return f"group of {group_size} rank(s)"
    if not isinstance(lm_head, LMHead):
        return f"lm_head is a {type(lm_head).__name__}, not an LMHead"
    if getattr(lm_head, MARK, None) is not None:
        return None
    if getattr(lm_head, "has_any_quant", False):
        return "quantized LM head"
    if getattr(lm_head, "tp_mode", None) is not None:
        return f"LM head already tensor-parallel ({lm_head.tp_mode})"
    if getattr(lm_head, "enable_lm_head_tp_in_adp", False):
        return "enable_lm_head_tp_in_adp is set"
    if getattr(lm_head, "bias", None) is not None:
        return "LM head has a bias"
    weight = getattr(lm_head, "weight", None)
    if weight is None or weight.dim() != 2 or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return f"LM head weight {None if weight is None else (tuple(weight.shape), weight.dtype)}"
    if int(weight.shape[0]) != int(lm_head.out_features):
        return f"LM head weight rows {weight.shape[0]} != out_features {lm_head.out_features}"
    return None


def shard_bounds(vocab: int, group_size: int, group_rank: int):
    """``(lo, hi, shard)``: the vocabulary rows ``[lo, hi)`` rank ``group_rank`` keeps, in a shard of ``shard`` rows
    (``ceil(vocab / group_size)``; the tail shard is zero-padded past ``hi``)."""
    shard = -(-int(vocab) // int(group_size))
    lo = min(int(vocab), int(group_rank) * shard)
    hi = min(int(vocab), lo + shard)
    return lo, hi, shard


def _forward(self, input: torch.Tensor, *, all_reduce_params=None, mapping_lm_head_tp=None,
             is_spec_decoding_head: bool = False) -> torch.Tensor:
    """The group vocabulary head: shard GEMM, group all-gather, one copy into ``[*, vocab]`` FP32 logits."""
    from tensorrt_llm._torch.distributed.ops import allgather

    state = getattr(self, MARK)
    vocab, shard, t = state["vocab"], state["shard"], state["group_size"]
    lead = input.shape[:-1]
    x = input.reshape(-1, input.shape[-1])
    rows = int(x.shape[0])
    if rows == 0:
        return torch.empty((*lead, vocab), dtype=torch.float32, device=input.device)
    # Linear's forward (not LMHead's): the built-in head's own GEMM dispatch, on the shard.
    local = state["linear_forward"](self, x)
    gathered = allgather(local.contiguous(), state["mapping"], dim=0)  # [t * rows, shard], rank-major
    out = torch.empty((rows, t * shard), dtype=torch.float32, device=x.device)
    out.view(rows, t, shard).copy_(gathered.view(t, rows, shard).transpose(0, 1))
    if t * shard != vocab:
        out = out[:, :vocab].contiguous()
    return out.view(*lead, vocab)


def install(lm_head: Any, group_mapping: Any) -> str:
    """Split ``lm_head`` over ``group_mapping``'s TP group (the hybrid's group view): keep this rank's vocabulary
    shard of the loaded weight and swap in the gathering forward. Idempotent. Returns the engagement-log text.

    Raises:
        ValueError: when the head cannot be split (``refusal``).
    """
    from tensorrt_llm._torch.modules.linear import Linear

    t = int(group_mapping.tp_size)
    why = refusal(lm_head, t)
    if why is not None:
        raise ValueError(f"vocab head: {why}")
    state = getattr(lm_head, MARK, None)
    if state is not None:
        return state["describe"]
    r = int(group_mapping.tp_rank)
    full = lm_head.weight
    vocab, hidden = int(full.shape[0]), int(full.shape[1])
    lo, hi, shard = shard_bounds(vocab, t, r)
    with torch.no_grad():
        part = torch.zeros((shard, hidden), dtype=full.dtype, device=full.device)
        if hi > lo:
            part[: hi - lo].copy_(full[lo:hi])
    # Rebind (never resize the old tensor in place: a tied embedding may hold it).
    lm_head.weight = Parameter(part, requires_grad=False)
    del full
    describe = (
        f"vocab head on: rows [{lo}, {hi}) of {vocab} (shard {shard} x {hidden}) on group rank {r} of {t}, "
        f"group {list(group_mapping.tp_group)}"
    )
    setattr(
        lm_head,
        MARK,
        {
            "vocab": vocab,
            "shard": shard,
            "group_size": t,
            "group_rank": r,
            "lo": lo,
            "hi": hi,
            "mapping": group_mapping,
            "linear_forward": Linear.forward,
            "describe": describe,
        },
    )
    base = type(lm_head)
    lm_head.__class__ = type(f"HybVocab{base.__name__}", (base,), {"forward": _forward, "__module__": __name__})
    torch.cuda.empty_cache()
    return describe
