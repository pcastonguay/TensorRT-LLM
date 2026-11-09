# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""hyb3-draft D2: the target's verify sampler on the gathered BF16 row with the soft cap in registers
(opt-in, ``TRTLLM_MSO_ENABLE_HYB_SPLIT_SAMPLER=1``; needs E3 ``HYB_VOCAB_HEAD``).

With E3 the target head all-gathers the group's BF16 shards and widens them into ``[rows, vocab]`` FP32 (one layout
copy), the processor soft-caps the row in four elementwise kernels (``x * m``, ``/ cap``, ``tanh``, ``cap * t``) and
the DFlash worker samples it with the shipped fused sampler. On GB300 at 8 users/GPU (256 rows) that is a 0.17 ms
FP32 layout copy plus 0.24 ms of cap kernels before the 0.17 ms sampler.

This is the TEP target's ``split_sampler`` / ``wide_split_sampler`` (``tep/kernels/split_sampler/target_head.py``,
``tep/ops/spec/head_sampler.py``) on the group view: the processor leaves the step's gathered **BF16** row pending
(the E3 shard GEMM, the group all-gather, one BF16 layout copy; no widening, no cap) and the worker samples it with
``head_sampler.split_sample`` -- the shipped sampler's per-thread folds and draw with the cap computed in registers
by the torch chain's rounding statements, bitwise the built-in cap + ``fused_sample_from_logits`` (TEP device
tests; re-checked on the hybrid layout by ``test_mso_hyb_draft_head_gpu.py``). Up to ``WIDE_MAX_ROWS`` (1024) rows:
the 512-thread narrow block above 128 rows, as the shipped sampler. Every other consumer (greedy batches, rejection
sampling, penalties, prefill) first materializes the built-in FP32 capped row from the BF16 row with the built-in
statements (``TargetHead.materialize``), so it reads the same logits.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

TAG = "[musespark_open hyb]"


def _tep():
    from ..muse_spark_open_816b_a42b_nvfp4__sm_103__tep.kernels.split_sampler import target_head as _th
    from ..muse_spark_open_816b_a42b_nvfp4__sm_103__tep.ops.spec import head_sampler as _hs

    return _th, _hs


def gather_bf16(lm_head: Any, hidden_states: torch.Tensor) -> torch.Tensor:
    """The E3 head's logits as ``[rows, vocab]`` BF16 (the E3 forward without the FP32 widening)."""
    from tensorrt_llm._torch.distributed.ops import allgather

    from . import vocab_head as _vocab_head

    state = getattr(lm_head, _vocab_head.MARK)
    t, shard = state["group_size"], state["shard"]
    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    rows = int(x.shape[0])
    local = state["linear_forward"](lm_head, x)
    gathered = allgather(local.contiguous(), state["mapping"], dim=0)  # [t * rows, shard], rank-major
    out = torch.empty((rows, t * shard), dtype=local.dtype, device=x.device)
    out.view(rows, t, shard).copy_(gathered.view(t, rows, shard).transpose(0, 1))
    return out


def _head_class():
    _th, _ = _tep()

    class HybTargetHead(_th.TargetHead):
        """``TargetHead`` whose pending row is the E3 group gather (no inbox, no vocabulary-parallel path)."""

        def produce(self, hidden_states: torch.Tensor, lm_head) -> torch.Tensor:
            if self.pending is not None:
                raise RuntimeError(
                    f"{TAG} split_sampler: the previous head call's logits row was neither sampled nor drained"
                )
            logits = gather_bf16(lm_head, hidden_states)
            self.pending_inbox = False
            self.pending_local = None
            self.pending = logits
            return logits

    return HybTargetHead


def refusal(llm: Any) -> Optional[str]:
    """Why D2 cannot be installed (None: it can). Structural, so every rank sees the same answer."""
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenLogitsProcessor

    from . import vocab_head as _vocab_head

    _th, _hs = _tep()
    processor = getattr(llm, "logits_processor", None)
    lm_head = getattr(llm, "lm_head", None)
    worker = getattr(llm, "spec_worker", None)
    if type(processor) is not MuseSparkOpenLogitsProcessor:
        return f"the target logits processor is {type(processor).__name__}"
    state = getattr(lm_head, _vocab_head.MARK, None)
    if state is None:
        return "the LM head is not the E3 group vocabulary head (TRTLLM_MSO_ENABLE_HYB_VOCAB_HEAD=1)"
    vocab = int(state["vocab"])
    if vocab != state["shard"] * state["group_size"]:
        return f"vocabulary {vocab} is not {state['group_size']} equal shards"
    if lm_head.weight.dtype != torch.bfloat16:
        return f"the LM head weight is {lm_head.weight.dtype}, not BF16"
    if vocab % 4 or vocab // 4 > _hs.WALK_VECTORS * _hs.VIRTUAL_THREADS:
        return f"vocabulary {vocab} does not fit the split sampler"
    reason = _th.worker_unsupported_reason(worker)
    if reason is not None:
        return reason
    if getattr(getattr(llm, "draft_model", None), "logits_processor", None) is processor:
        return "the drafter shares the target logits processor"
    return None


def install(llm: Any, group_mapping: Any) -> str:
    """Install D2 on the target's processor and DFlash worker. Collective over the group (the sampler library's
    load and its agreement). Idempotent. Returns the engagement text.

    Raises:
        ValueError: when ``refusal`` names a reason (every rank alike).
    """
    _th, _hs = _tep()
    if _th.installed(llm):
        return llm.logits_processor._split_head.describe
    why = refusal(llm)
    if why is not None:
        raise ValueError(f"{TAG} split_sampler: {why}")
    processor, worker, lm_head = llm.logits_processor, llm.spec_worker, llm.lm_head
    head = _head_class()(processor, lm_head, worker, group_mapping, gather=False)
    # wide_split_sampler: steps of up to 1024 rows (128 requests of a K=7 block); the scratch above 128 rows is
    # allocated at the first eager step of that size (TargetHead._has_wide_states).
    head.max_rows = _hs.WIDE_MAX_ROWS
    processor.__class__ = _th.SplitSamplerLogitsProcessor
    processor._split_head = head
    composed = _th.attach_worker(worker, head)
    head.describe = (
        f"split_sampler on: verify row gathered BF16 over group {list(group_mapping.tp_group)}, soft cap in "
        f"registers, up to {head.max_rows} rows; library {head.library} (load {head.load_seconds:.2f} s); worker "
        f"class {composed.__name__}"
    )
    return head.describe
