# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""hyb3-draft D1: the DFlash 2 drafter's head, soft cap and candidate top-k on each rank's vocabulary shard
(opt-in, ``TRTLLM_MSO_ENABLE_HYB_DRAFT_TOPK=1``; needs E3 ``HYB_VOCAB_HEAD``).

With E3 the drafter's head call (``draft_model.logits_processor``, a plain ``LogitsProcessor`` on the shared, now
vocabulary-split ``lm_head``) all-gathers the group's shards into ``[rows, vocab]`` FP32; the worker then soft-caps
the whole row in four elementwise kernels (``apply_draft_logit_transform``), takes ``torch.topk(row, 16)`` over the
202048-wide row (``mbtopk``: 0.59 ms per step at 8 users/GPU on GB300), fills a
full-vocabulary ``-inf`` tensor, scatters the selector's realized scores into it and argmaxes it.

With this switch:

* the drafter's processor runs the shard GEMM only (``Linear.forward`` on the shard, then ``.float()``: the built-in
  processor's statements on ``[rows, shard]``) -- no gather, no layout copy;
* ``apply_draft_logit_transform`` runs unchanged on the shard (the same in-place torch statements per element);
* the candidate top-k is ``torch.topk(shard, k, sorted=False)`` per rank, a ``[rows, 2k]`` FP32 all-gather of the
  (value, global id) pairs over the group, and one ``torch.topk`` of the ``t * k`` candidates laid out in ascending
  vocabulary order (``merge_topk``);
* the argmax drafting path (``_apply_dflash2_selector`` + ``sample_draft_tokens``) runs the selector and the walk on
  the candidates as the built-in does and takes the argmax over the ``k`` realized scores in ascending vocabulary
  order (``compact_argmax``) instead of over a full-vocabulary ``-inf`` row.

Numerics (claimed bitwise; verified by the device test ``test_mso_hyb_draft_head_gpu.py``):

* soft cap: the same torch statements on the same FP32 values;
* top-k: ``torch.topk`` selects every value above the k-th, then the ties of the k-th in index order (lowest index
  first), and sorts the k selected values with a sort that is a function of that index-ordered sequence. Every
  element of the full row's top-k is in its shard's top-k under the same order, so the ``t * k`` candidates in
  ascending vocabulary order contain the row's top-k, and the merge ``torch.topk`` sees exactly the sequence the full
  row's selection produced (greater values in index order, then the k-th's ties in index order); the merge builds
  that sequence explicitly (``stock_order_topk``) and runs the stock sort stage on it: the same values, ids and order,
  ties included, at every row count;
* argmax: ``torch.argmax`` returns the first maximal index (NaN counts as maximal). In the built-in row everything
  but the candidates is ``-inf``, so the row's argmax is the first maximal candidate in vocabulary order -- or index
  0 when every candidate is ``-inf`` (then the whole row is ``-inf``).

The advanced (rejection) draft path (``_sample_dflash2_block``) reads only the candidates (``_dflash2_global_top_k``),
so it takes the sharded top-k too. The drafts only steer acceptance; the group still verifies its leader's drafts.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch

TAG = "[musespark_open hyb]"
#: The attribute holding the installed state on the drafter's processor and on the spec worker.
MARK = "_hyb_draft_topk"


def merge_topk(
    local: torch.Tensor, k: int, lo: int, gather, group_size: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The group's top-k of ``[rows, shard]`` shards: ``(values [rows, k], global ids int64 [rows, k])``.

    ``lo`` is this rank's first vocabulary id; ``gather(packed)`` all-gathers ``[rows, 2k]`` FP32 over the group
    along dim 0 (rank-major, ranks in ascending vocabulary order). Bitwise ``torch.topk(full_row, k)`` (module doc).
    """
    rows = int(local.shape[0])
    values, index = torch.topk(local, k, dim=-1, sorted=False)
    index, order = torch.sort(index, dim=-1)
    values = values.gather(-1, order)
    # Ids are below 2**24, exact in FP32 (the built-in sharded path packs them the same way).
    packed = torch.cat([values.float(), (index + lo).to(torch.float32)], dim=-1)
    gathered = gather(packed.contiguous()).view(group_size, rows, 2 * k)
    cand_values = gathered[..., :k].transpose(0, 1).reshape(rows, group_size * k)
    cand_ids = gathered[..., k:].transpose(0, 1).reshape(rows, group_size * k)
    if values.dtype != torch.float32:
        raise RuntimeError(f"{TAG} draft_topk: shard logits are {values.dtype}, the stock-order merge needs FP32")
    return stock_order_topk(cand_values, cand_ids, k)


_U32 = 0xFFFFFFFF
_SIGN = 0x80000000


def radix_key(values: torch.Tensor) -> torch.Tensor:
    """CUDA topk's ordering key of FP32 ``values`` (``TopKTypeConfig<float>::convert``) as int64.

    Positive floats get the sign bit set, negative floats are bit-inverted, NaN maps to the maximum: so ``-0.0`` sorts
    below ``+0.0`` and NaN above everything, exactly as the selection kernels compare.
    """
    bits = values.contiguous().view(torch.int32).to(torch.int64) & _U32
    key = torch.where(bits >= _SIGN, bits ^ _U32, bits ^ _SIGN)
    return torch.where(values != values, torch.full_like(key, _U32), key)


def stock_selection(cand_values: torch.Tensor, cand_ids: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """The sequence CUDA ``torch.topk``'s selection kernel writes for the full row, from an ascending-id superset.

    Every candidate whose radix key is above the k-th's, in candidate (= id) order, then the k-th's ties in id order
    until k are written. ``(values [rows, k], ids [rows, k])``.
    """
    rows = int(cand_values.shape[0])
    key = radix_key(cand_values)
    kth = torch.topk(key, k, dim=-1).values[:, k - 1 : k]
    greater = key > kth
    equal = key == kth
    n_greater = greater.sum(-1, keepdim=True)
    pos = torch.where(greater, greater.cumsum(-1) - 1, n_greater + equal.cumsum(-1) - 1)
    pos = torch.where((greater | equal) & (pos < k), pos, torch.full_like(pos, k))  # slot k: discarded
    seq_values = cand_values.new_empty((rows, k + 1)).scatter_(-1, pos, cand_values)[:, :k].contiguous()
    seq_ids = cand_ids.new_empty((rows, k + 1)).scatter_(-1, pos, cand_ids)[:, :k].contiguous()
    return seq_values, seq_ids


def stock_order_topk(cand_values: torch.Tensor, cand_ids: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """``torch.topk(full_row, k)`` (largest, sorted, CUDA) from a candidate superset laid out in ascending id order.

    CUDA ``torch.topk`` (torch 2.14, ``TensorTopK.cu``) runs in two stages, both independent of the row count
    (checked on GB300: batch == single-row results, sorted == re-sort of ``sorted=False``, 1..384
    rows): the selection kernel (``sbtopk`` / ``mbtopk``) writes ``stock_selection``'s sequence, then the sort stage
    (``sortKeyValueInplace`` -> ``SmallBitonicSort`` for k <= 32) permutes it by value. Here the sequence is built
    explicitly and ``torch.sort(descending, unstable)`` runs the same ``SmallBitonicSort`` on it. A ``torch.topk``
    over the candidates is not used: its own selection sequence need not be the full row's (hyb3-draft D1's merge
    ordered ties differently above 128 rows).
    """
    seq_values, seq_ids = stock_selection(cand_values, cand_ids, k)
    top_values, order = torch.sort(seq_values, dim=-1, descending=True)
    return top_values, seq_ids.gather(-1, order).to(torch.long)


def compact_argmax(candidate_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """``torch.argmax`` of the full-vocabulary row that is ``-inf`` except ``scores`` at ``candidate_ids`` (int64).

    ``candidate_ids`` are distinct per row. The first maximal candidate in vocabulary order; 0 when every candidate
    is ``-inf`` (the row is then all ``-inf`` and its first index wins).
    """
    ids, order = torch.sort(candidate_ids, dim=-1)
    vals = scores.gather(-1, order)
    token = ids.gather(-1, torch.argmax(vals, dim=-1, keepdim=True)).squeeze(-1)
    all_neg_inf = (vals == float("-inf")).all(dim=-1)
    return torch.where(all_neg_inf, torch.zeros_like(token), token)


class DraftTopkState:
    """What the drafter's processor and the worker share: the shard geometry and the step's pending shard."""

    def __init__(self, head_state: dict) -> None:
        self.vocab = int(head_state["vocab"])
        self.shard = int(head_state["shard"])
        self.group_size = int(head_state["group_size"])
        self.lo = int(head_state["lo"])
        self.mapping = head_state["mapping"]
        self.linear_forward = head_state["linear_forward"]
        self.pending: Optional[torch.Tensor] = None
        self.tokens: Optional[torch.Tensor] = None
        self.marker: Optional[torch.Tensor] = None
        self.calls = 0

    def gather(self, packed: torch.Tensor) -> torch.Tensor:
        from tensorrt_llm._torch.distributed.ops import allgather

        return allgather(packed, self.mapping, dim=0)

    def owns(self, logits: Any) -> bool:
        """Whether ``logits`` is (a view of) this step's pending shard."""
        p = self.pending
        return (
            p is not None
            and isinstance(logits, torch.Tensor)
            and logits.shape[-1] == self.shard
            and logits.numel() == p.numel()
            and logits.data_ptr() == p.data_ptr()
        )

    def topk(self, gen_logits: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(candidate_ids, unary_logits)`` of the pending shard, shaped like ``torch.topk(full, k)``'s."""
        lead = gen_logits.shape[:-1]
        values, ids = merge_topk(gen_logits.reshape(-1, self.shard), k, self.lo, self.gather, self.group_size)
        self.calls += 1
        return ids.view(*lead, k), values.view(*lead, k)


class HybDraftLogitsProcessor(torch.nn.Module):
    """Mixin for the drafter's ``LogitsProcessor`` instance: block calls stop at the FP32 shard (no gather)."""

    def forward(self, hidden_states, lm_head, attn_metadata, return_context_logits: bool = False):
        state: DraftTopkState = getattr(self, MARK)
        if not return_context_logits or hidden_states.dim() != 2 or hidden_states.shape[0] == 0:
            return super().forward(hidden_states, lm_head, attn_metadata, return_context_logits)
        # The built-in processor's statements (lm_head(...), then .float()) with the shard GEMM for lm_head(...).
        logits = state.linear_forward(lm_head, hidden_states).float()
        state.pending = logits
        state.tokens = None
        state.marker = None
        return logits


class HybDraftTopkWorker:
    """Mixin for the DFlash worker: the drafter's candidate top-k and argmax on the pending shard."""

    def _dflash2_global_top_k(self, gen_logits, spec_metadata, top_k: int, full_vocab: int):
        state: DraftTopkState = getattr(self, MARK)
        if not state.owns(gen_logits):
            return super()._dflash2_global_top_k(gen_logits, spec_metadata, top_k, full_vocab)
        if full_vocab != state.vocab:
            raise RuntimeError(f"{TAG} draft_topk: selector vocabulary {full_vocab} != head vocabulary {state.vocab}")
        candidate_ids, unary_logits = state.topk(gen_logits, top_k)
        return candidate_ids, unary_logits, None

    def _apply_dflash2_selector(self, draft_model, gen_logits, block_hidden_states, anchor_tokens, spec_metadata):
        state: DraftTopkState = getattr(self, MARK)
        if not state.owns(gen_logits):
            return super()._apply_dflash2_selector(
                draft_model, gen_logits, block_hidden_states, anchor_tokens, spec_metadata
            )
        from tensorrt_llm._torch.models.modeling_dflash import dflash2_walk_candidate_paths

        selector = draft_model.candidate_selector
        candidate_ids, unary_logits, _ = self._dflash2_global_top_k(
            gen_logits, spec_metadata, top_k=selector.top_k, full_vocab=selector.predecessor_codebook.shape[0]
        )
        # select_candidate_path's statements, without the full-vocabulary -inf row.
        edge_scores = selector(candidate_ids, unary_logits, block_hidden_states, anchor_tokens.long())
        realized = dflash2_walk_candidate_paths(candidate_ids, edge_scores)
        tokens = compact_argmax(candidate_ids, realized.to(gen_logits.dtype))
        state.pending = None
        state.tokens = tokens
        # A zero-stride stand-in of the built-in [B, K, vocab] block logits: its width is what the worker reads.
        marker = tokens.new_empty((1,), dtype=gen_logits.dtype).expand(*tokens.shape, state.vocab)
        state.marker = marker
        return marker

    def sample_draft_tokens(self, logits, spec_metadata, batch_size, *, num_contexts=0, draft_step=None,
                            mapping_lm_head_tp=None):
        state: DraftTopkState = getattr(self, MARK)
        if state.marker is not None and logits is state.marker:
            tokens = state.tokens
            state.tokens = None
            state.marker = None
            if self._d2t is not None:
                tokens = self._d2t[tokens] + tokens
            return tokens.type(torch.int32)
        if state.owns(logits):
            raise RuntimeError(f"{TAG} draft_topk: the drafter's shard logits reached the draft sampler unselected")
        return super().sample_draft_tokens(
            logits, spec_metadata, batch_size, num_contexts=num_contexts, draft_step=draft_step,
            mapping_lm_head_tp=mapping_lm_head_tp,
        )


#: Worker methods the built-in path between the drafter head and the draft sampler must leave as the stock ones.
_STOCK_WORKER_METHODS = (
    "_refine_block_logits",
    "_dflash2_global_top_k",
    "_apply_dflash2_selector",
    "sample_draft_tokens",
    "_sample_dflash2_block",
)


def refusal(worker: Any, draft_model: Any, lm_head: Any) -> Optional[str]:
    """Why D1 cannot be installed (None: it can). Structural, so every rank sees the same answer."""
    from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    from . import vocab_head as _vocab_head

    head = getattr(lm_head, _vocab_head.MARK, None)
    if head is None:
        return "the LM head is not the E3 group vocabulary head (TRTLLM_MSO_ENABLE_HYB_VOCAB_HEAD=1)"
    if head["vocab"] != head["shard"] * head["group_size"]:
        return f"vocabulary {head['vocab']} is not {head['group_size']} equal shards"
    if not isinstance(worker, DFlashWorker):
        return f"the spec worker is {type(worker).__name__}, not a DFlashWorker"
    if getattr(worker, MARK, None) is None:
        for name in _STOCK_WORKER_METHODS:
            if getattr(type(worker), name) is not getattr(DFlashWorker, name):
                return f"the spec worker class {type(worker).__name__} overrides {name}"
    if draft_model is None or getattr(draft_model, "candidate_selector", None) is None:
        return "the drafter has no DFlash 2 candidate selector"
    if getattr(draft_model, "lm_head", None) is not lm_head:
        return "the drafter does not share the target's LM head"
    processor = getattr(draft_model, "logits_processor", None)
    if getattr(processor, MARK, None) is None and type(processor) is not LogitsProcessor:
        return f"the drafter's logits processor is {type(processor).__name__}, not the built-in LogitsProcessor"
    if getattr(worker, "_d2t", None) is not None:
        return "the drafter maps its vocabulary (d2t)"
    selector = draft_model.candidate_selector
    if int(selector.predecessor_codebook.shape[0]) != int(head["vocab"]):
        return f"selector vocabulary {selector.predecessor_codebook.shape[0]} != head vocabulary {head['vocab']}"
    return None


def install(worker: Any, draft_model: Any, lm_head: Any) -> str:
    """Re-class the drafter's processor and the worker for D1; idempotent. Returns the engagement text.

    Raises:
        ValueError: when ``refusal`` names a reason.
    """
    from . import vocab_head as _vocab_head

    why = refusal(worker, draft_model, lm_head)
    if why is not None:
        raise ValueError(f"{TAG} draft_topk: {why}")
    state = getattr(worker, MARK, None)
    if state is None:
        state = DraftTopkState(getattr(lm_head, _vocab_head.MARK))
        processor = draft_model.logits_processor
        base = type(processor)
        processor.__class__ = type(f"HybDraft{base.__name__}", (HybDraftLogitsProcessor, base), {"__module__": __name__})
        setattr(processor, MARK, state)
        wbase = type(worker)
        worker.__class__ = type(f"HybDraftTopk{wbase.__name__}", (HybDraftTopkWorker, wbase), {"__module__": __name__})
        setattr(worker, MARK, state)
    return (
        f"draft_topk on: drafter head on the shard [{state.lo}, {state.lo + state.shard}) of {state.vocab}, "
        f"top-{draft_model.candidate_selector.top_k} merged over a group of {state.group_size}"
    )
