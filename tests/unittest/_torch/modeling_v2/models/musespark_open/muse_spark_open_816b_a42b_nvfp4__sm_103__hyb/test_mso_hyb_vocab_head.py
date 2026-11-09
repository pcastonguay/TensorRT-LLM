# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""E3 group vocabulary head (``hyb/vocab_head.py``) on CPU: shard bounds, refusals, the switch, and the forward of
``t`` installed heads (one per simulated group rank, the group all-gather simulated in process) against the built-in
replicated head. The real NCCL all-gather and CUDA graphs are covered by the 4-GPU device test
(``multi_gpu/test_mso_hyb_vocab_head_gpu.py``)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    modeling as hyb,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    switches as hyb_switches,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    vocab_head,
)
from tensorrt_llm._torch.distributed import ops as dist_ops
from tensorrt_llm._torch.modules.embedding import LMHead
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor

pytestmark = pytest.mark.cpu_only

HIDDEN = 64


def _ints(*shape, seed):
    """Small integers in FP32: every dot product is exact, so any GEMM blocking gives the same bits (the GPU test
    checks the real BF16 numerics)."""
    return torch.randint(-4, 5, shape, generator=torch.Generator().manual_seed(seed)).float()


def _head(vocab, seed=0, dtype=torch.float32):
    head = LMHead(vocab, HIDDEN, dtype=dtype)
    with torch.no_grad():
        head.weight.copy_(_ints(vocab, HIDDEN, seed=seed).to(dtype))
    return head


def _view(t, r):
    return SimpleNamespace(tp_size=t, tp_rank=r, tp_group=list(range(t)))


@pytest.mark.parametrize("vocab,t", [(1000, 4), (1001, 4), (1003, 4), (7, 4), (1000, 2), (1000, 8)])
def test_shard_bounds_cover_the_vocabulary_once(vocab, t):
    seen = []
    for r in range(t):
        lo, hi, shard = vocab_head.shard_bounds(vocab, t, r)
        assert shard == -(-vocab // t) and 0 <= hi - lo <= shard
        seen.extend(range(lo, hi))
    assert seen == list(range(vocab))


def test_refusals():
    head = _head(100)
    assert vocab_head.refusal(head, 4) is None
    assert "group of 1" in vocab_head.refusal(head, 1)
    assert "not an LMHead" in vocab_head.refusal(torch.nn.Linear(4, 4), 4)
    head.enable_lm_head_tp_in_adp = True
    assert "enable_lm_head_tp_in_adp" in vocab_head.refusal(head, 4)
    with pytest.raises(ValueError, match="vocab head"):
        vocab_head.install(head, _view(4, 0))


def _group_heads(vocab, t, seed=0):
    """``t`` replicas of one loaded head, each installed as group rank r, plus the untouched reference."""
    ref = _head(vocab, seed)
    heads = []
    for r in range(t):
        h = _head(vocab, seed)
        text = vocab_head.install(h, _view(t, r))
        assert f"group rank {r} of {t}" in text
        heads.append(h)
    return ref, heads


def _run_group(heads, x):
    """Run every rank's head on the same rows, the all-gather simulated: rank-major concatenation of the locals."""
    t = len(heads)
    locals_ = [None] * t

    def fake_allgather(local, mapping, dim=-1, sizes=None):
        assert dim == 0
        locals_[mapping.tp_rank] = local.clone()
        if any(v is None for v in locals_):
            raise _NotYet()
        return torch.cat(locals_, dim=0)

    class _NotYet(Exception):
        pass

    # First pass: every rank's local shard (the gather raises until all are known); second pass: the real outputs.
    with mock.patch.object(dist_ops, "allgather", fake_allgather):
        for h in heads[:-1]:
            with pytest.raises(_NotYet):
                h(x)
        outs = [h(x) for h in reversed(heads)]
    return outs[::-1]


@pytest.mark.parametrize("vocab", [1000, 1003])
@pytest.mark.parametrize("rows", [1, 7, 56, 64])
def test_group_forward_equals_replicated_head(vocab, rows):
    t = 4
    ref, heads = _group_heads(vocab, t)
    x = _ints(rows, HIDDEN, seed=rows)
    want = ref(x).float()
    outs = _run_group(heads, x)
    for out in outs:
        assert out.dtype == torch.float32 and out.shape == (rows, vocab) and out.is_contiguous()
        assert torch.equal(out, want)
    # Interface the executor / sampler read is unchanged; the weight is the shard.
    h = heads[1]
    lo, hi, shard = vocab_head.shard_bounds(vocab, t, 1)
    assert h.out_features == vocab and h.vocab_size_padded == vocab and h.num_embeddings == vocab
    assert tuple(h.weight.shape) == (shard, HIDDEN) and torch.equal(h.weight[: hi - lo], ref.weight[lo:hi])
    tail = heads[-1]
    lo, hi, shard = vocab_head.shard_bounds(vocab, t, t - 1)
    assert torch.count_nonzero(tail.weight[hi - lo :]) == 0


def test_logits_processor_and_3d_rows():
    vocab, t = 1000, 4
    ref, heads = _group_heads(vocab, t, seed=3)
    x = _ints(2, 5, HIDDEN, seed=9)
    want = LogitsProcessor()(x, ref, None, True)
    outs = _run_group(heads, x)
    for out in outs:
        assert out.shape == (2, 5, vocab) and torch.equal(out, want)
    # LogitsProcessor's .float() is a no-op on the head's FP32 output.
    with mock.patch.object(dist_ops, "allgather", lambda local, m, dim=0: torch.cat([local] * t, 0)):
        lp = LogitsProcessor()(x, heads[0], None, True)
    assert lp.dtype == torch.float32


def test_zero_rows_run_no_collective():
    _, heads = _group_heads(100, 4)
    with mock.patch.object(dist_ops, "allgather", side_effect=AssertionError("collective on 0 rows")):
        out = heads[0](torch.empty(0, HIDDEN))
    assert out.shape == (0, 100) and out.dtype == torch.float32


def test_install_is_idempotent_and_rebinds_the_weight():
    head = _head(100)
    tied = head.weight
    text = vocab_head.install(head, _view(4, 2))
    assert head.weight is not tied and tied.shape == (100, HIDDEN)  # a tied embedding keeps the full table
    assert vocab_head.install(head, _view(4, 2)) == text
    assert type(head).__name__ == "HybVocabLMHead" and isinstance(head, LMHead)


def test_switch_default_off_and_on(monkeypatch):
    assert hyb_switches.HYB_VOCAB_HEAD in hyb_switches.ITEMS
    monkeypatch.setattr(hyb_switches, "_ENABLED", frozenset())
    monkeypatch.setattr(hyb_switches, "_DISABLED", frozenset())
    assert not hyb.vocab_head_on()
    monkeypatch.setattr(hyb_switches, "_ENABLED", frozenset({hyb_switches.HYB_VOCAB_HEAD}))
    assert hyb.vocab_head_on()
    monkeypatch.setattr(hyb_switches, "_DISABLED", frozenset({hyb_switches.HYB_VOCAB_HEAD}))
    assert not hyb.vocab_head_on()
    env = {"TRTLLM_MSO_ENABLE_HYB_VOCAB_HEAD": "1"}
    assert hyb_switches.scan(env)[0] == frozenset({hyb_switches.HYB_VOCAB_HEAD})
    assert hyb_switches.unknown_items(env) == ()


def _shell(head, view, world_rank=0):
    shell = SimpleNamespace(llm=SimpleNamespace(lm_head=head), _group_view=view,
                            _hyb_world=SimpleNamespace(rank=world_rank))
    return shell


def test_shell_install_agrees_over_the_world(monkeypatch):
    calls = []
    monkeypatch.setattr(hyb, "_agree_stage", lambda world, stage, err: calls.append((stage, err)))
    monkeypatch.setattr(hyb, "vocab_head_on", lambda: False)
    head = _head(100)
    shell = _shell(head, _view(4, 1))
    assert hyb.ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Hyb._install_vocab_head(shell) == "off"
    assert calls == [] and type(head) is LMHead
    monkeypatch.setattr(hyb, "vocab_head_on", lambda: True)
    text = hyb.ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Hyb._install_vocab_head(shell)
    assert "group rank 1 of 4" in text and calls[-1][1] is None and "vocab_head" in calls[-1][0]
    # A refusal reaches the agreement as the stage's error (the agreement raises on every rank).
    bad = _shell(torch.nn.Linear(4, 4), _view(4, 0))
    hyb.ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Hyb._install_vocab_head(bad)
    assert isinstance(calls[-1][1], ValueError)
