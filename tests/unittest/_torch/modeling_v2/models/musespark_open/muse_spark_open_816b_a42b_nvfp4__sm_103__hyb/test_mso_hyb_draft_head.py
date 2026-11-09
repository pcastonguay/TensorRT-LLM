# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""hyb3-draft D1 (``hyb/draft_head.py``) and D2 (``hyb/split_head.py``) on CPU.

* ``merge_topk``: the group merge of per-shard top-k against the full row's top-k, on tie-heavy rows (BF16-quantized
  values, whole runs of equal values, ties straddling the k-th place and the shard boundaries, -inf and NaN);
* ``compact_argmax`` against ``torch.argmax`` of the built-in ``-inf`` row with the scores scattered in (ties,
  -inf, all -inf, NaN);
* the worker / processor path end to end with a real DFlash 2 candidate selector: ``t`` simulated group ranks
  (all-gather simulated in process) give the built-in worker's draft tokens and candidates;
* refusals and the switch items.

CUDA's ``torch.topk`` (radix select, index-ordered gather, bitonic sort) is what the served path must match bit for
bit, ties included; the CPU kernel's tie order is not that one, so here the merge is checked against the definition
the CUDA kernel implements (values descending, ties by lowest index, set exact) and the device test
(``multi_gpu/test_mso_hyb_draft_head_gpu.py``) checks it against CUDA ``torch.topk`` itself.
"""

from __future__ import annotations

import types
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    draft_head,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    switches as hyb_switches,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    vocab_head,
)

pytestmark = pytest.mark.cpu_only


def _reference_topk(full: torch.Tensor, k: int):
    """Top-k by (value descending, index ascending): the selection CUDA ``torch.topk`` makes (no NaN here)."""
    order = torch.sort(full, dim=-1, descending=True, stable=True).indices[:, :k]
    return full.gather(-1, order), order


def _tie_rows(rows, vocab, seed):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(rows, vocab, generator=g) * 3).to(torch.bfloat16).float()  # BF16 grid: many equal values
    # Rows with long runs of the maximum, a tie across every shard boundary, and -inf / NaN.
    x[0, :] = 1.0
    x[1, ::7] = x[1].max()
    x[2, :] = float("-inf")
    x[2, 3] = 0.5
    if rows > 3:
        x[3, vocab // 2 :] = float("-inf")
    return x


def _merge_all_ranks(full: torch.Tensor, k: int, t: int):
    """``merge_topk`` on every simulated rank of a group of ``t``; returns each rank's (values, ids)."""
    shard = full.shape[1] // t
    packs = []

    def record(packed):
        packs.append(packed)
        return packed.repeat(t, 1)

    for r in range(t):
        draft_head.merge_topk(full[:, r * shard : (r + 1) * shard], k, r * shard, record, t)
    out = []
    for r in range(t):
        out.append(
            draft_head.merge_topk(
                full[:, r * shard : (r + 1) * shard], k, r * shard, lambda p: torch.cat(packs, 0), t
            )
        )
    return out


@pytest.mark.parametrize("t,k,vocab", [(4, 16, 4096), (4, 16, 256), (2, 8, 64), (4, 4, 32)])
def test_merge_topk_selects_the_full_rows_topk(t, k, vocab):
    full = _tie_rows(6, vocab, seed=vocab + k)
    ref_v, ref_i = _reference_topk(full, k)
    for values, ids in _merge_all_ranks(full, k, t):
        # Same values in the same (descending) order. Which tied ids are kept is the topk kernel's rule: CUDA keeps the
        # lowest (checked against CUDA torch.topk by the device test); the CPU kernel does not, so here the id sets
        # are compared only where the k-th value is not tied past the k-th place, and every id must carry its value.
        assert torch.equal(values, ref_v)
        assert torch.equal(full.gather(-1, ids), values)
        for r in range(full.shape[0]):
            kth = ref_v[r, -1]
            if int((full[r] == kth).sum()) == int((ref_v[r] == kth).sum()):
                assert sorted(ids[r].tolist()) == sorted(ref_i[r].tolist()), r


def test_merge_topk_distinct_values_match_torch_topk():
    g = torch.Generator().manual_seed(3)
    full = torch.randperm(4 * 1024, generator=g).float().view(1, -1).repeat(5, 1) + torch.arange(5)[:, None] * 0.25
    tv, ti = torch.topk(full, 16, dim=-1)
    for values, ids in _merge_all_ranks(full, 16, 4):
        assert torch.equal(values, tv) and torch.equal(ids, ti)


def _py_radix_key(v: float) -> int:
    import struct

    if v != v:
        return 0xFFFFFFFF
    bits = struct.unpack("<I", struct.pack("<f", v))[0]
    return bits ^ 0xFFFFFFFF if bits & 0x80000000 else bits ^ 0x80000000


def _py_selection(values, ids, k):
    """CUDA topk's selection sequence, from TensorTopK.cu read literally: keys above the k-th's in index order, then
    the k-th's ties in index order until k."""
    keys = [_py_radix_key(v) for v in values]
    kth = sorted(keys, reverse=True)[k - 1]
    seq = [i for i, key in enumerate(keys) if key > kth]
    seq += [i for i, key in enumerate(keys) if key == kth][: k - len(seq)]
    return [values[i] for i in seq], [ids[i] for i in seq]


def test_radix_key_orders_like_the_cuda_selection():
    vals = torch.tensor([float("-inf"), -3.5, -0.0, 0.0, 1e-30, 2.0, float("inf"), float("nan")])
    keys = draft_head.radix_key(vals).tolist()
    assert keys == [_py_radix_key(v) for v in vals.tolist()]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)  # -0.0 below +0.0, NaN on top


@pytest.mark.parametrize("seed", range(6))
def test_stock_selection_is_the_cuda_selection_sequence(seed):
    g = torch.Generator().manual_seed(seed)
    rows, width, k = 40, 64, 16
    x = (torch.randn(rows, width, generator=g) * 2).to(torch.bfloat16).float()  # BF16 grid: dense ties
    x[0] = 1.0  # all tied
    x[1, ::5] = x[1].max()  # ties of the maximum
    x[2, 10:30] = -0.0
    x[2, 30:50] = 0.0
    x[3, 7] = float("nan")
    x[3, 40] = float("nan")
    x[4, :] = float("-inf")
    x[5, :50] = float("-inf")
    ids = torch.sort(torch.randperm(1 << 20, generator=g)[: rows * width].view(rows, width), -1).values.float()
    sv, si = draft_head.stock_selection(x, ids, k)
    for r in range(rows):
        rv, ri = _py_selection(x[r].tolist(), ids[r].tolist(), k)
        got_v = sv[r].tolist()
        assert [_py_radix_key(v) for v in got_v] == [_py_radix_key(v) for v in rv], r  # bitwise incl. -0.0 / NaN
        assert si[r].tolist() == ri, r


def _full_row_argmax(candidate_ids, scores, vocab):
    row = torch.full((*candidate_ids.shape[:-1], vocab), float("-inf"))
    row.scatter_(-1, candidate_ids, scores)
    return torch.argmax(row, dim=-1)


def test_compact_argmax_equals_the_built_in_row_argmax():
    g = torch.Generator().manual_seed(5)
    vocab, k = 500, 16
    for trial in range(40):
        ids = torch.stack([torch.randperm(vocab, generator=g)[:k] for _ in range(12)]).view(3, 4, k)
        scores = torch.randint(-3, 3, (3, 4, k), generator=g).float()  # many ties
        if trial % 4 == 1:
            scores[0, 0] = float("-inf")  # every candidate -inf: the row argmax is 0
        if trial % 4 == 2:
            scores[1, 2, 5] = float("nan")
            scores[1, 2, 9] = float("nan")
        if trial % 4 == 3:
            scores[2, 1, :8] = float("-inf")
            ids[2, 1, 0] = 0
        assert torch.equal(draft_head.compact_argmax(ids, scores), _full_row_argmax(ids, scores, vocab))


# ---- end to end: the built-in worker path vs the D1 path with simulated group ranks ----


def _selector(vocab, rank, hidden, top_k, seed=0):
    from tensorrt_llm._torch.models.modeling_dflash import DFlash2CandidateSelector

    g = torch.Generator().manual_seed(seed)
    return DFlash2CandidateSelector(
        (torch.randn(vocab, rank, generator=g) * 0.5).to(torch.bfloat16).float(),
        (torch.randn(vocab, rank, generator=g) * 0.5).to(torch.bfloat16).float(),
        torch.randn(rank, hidden, generator=g) * 0.1,
        top_k,
        vocab,
        rank,
    )


class _FakeHead(torch.nn.Module):
    """An E3-installed head on ``[lo, lo + shard)``: ``linear_forward`` is the shard product."""

    def __init__(self, weight_full, t, r):
        super().__init__()
        vocab = weight_full.shape[0]
        lo, hi, shard = vocab_head.shard_bounds(vocab, t, r)
        self.weight = torch.nn.Parameter(weight_full[lo:hi].clone(), requires_grad=False)
        setattr(
            self,
            vocab_head.MARK,
            {
                "vocab": vocab,
                "shard": shard,
                "group_size": t,
                "group_rank": r,
                "lo": lo,
                "hi": hi,
                "mapping": SimpleNamespace(tp_size=t, tp_rank=r, tp_group=list(range(t))),
                "linear_forward": lambda head, x: x @ head.weight.t(),
                "describe": "fake",
            },
        )


def _worker():
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    w = object.__new__(DFlashWorker)
    torch.nn.Module.__init__(w)
    w._d2t = None
    w.mapping = None
    w.spec_config = SimpleNamespace(use_rejection_sampling=False)
    return w


def _draft_model(selector, lm_head):
    from tensorrt_llm._torch.models.modeling_dflash import DFlashForCausalLM
    from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor

    m = torch.nn.Module()
    m.candidate_selector = selector
    m.lm_head = lm_head
    m.logits_processor = LogitsProcessor()
    m.logit_multiplier, m.logit_softcap = 0.1767766952966369, 20.0

    def transform(logits):
        logits = logits.float()
        logits.mul_(m.logit_multiplier)
        logits.div_(m.logit_softcap).tanh_().mul_(m.logit_softcap)
        return logits

    m.apply_draft_logit_transform = transform
    m.select_candidate_path = types.MethodType(DFlashForCausalLM.select_candidate_path, m)
    return m


def _drafts(worker, draft_model, hidden, anchors, num_gens, K):
    """The worker's statements from the drafter head call to the group-agreed draft tokens (argmax drafting)."""
    gen_logits = draft_model.logits_processor(hidden, draft_model.lm_head, None, True)
    gen_logits = draft_model.apply_draft_logit_transform(gen_logits)
    vocab_size = gen_logits.shape[-1]
    gen_logits = gen_logits.reshape(num_gens, K, vocab_size)
    meta = SimpleNamespace(wants_advanced_draft_sampling=False)
    block = worker._apply_dflash2_selector(draft_model, gen_logits, hidden.view(num_gens, K, -1), anchors, meta)
    assert block.shape[-1] == draft_model.candidate_selector.predecessor_codebook.shape[0]
    return worker.sample_draft_tokens(block, meta, num_gens, num_contexts=0)


@pytest.mark.parametrize("t", [4, 2])
def test_d1_drafts_equal_the_built_in_drafts(t, monkeypatch):
    from tensorrt_llm._torch.distributed import ops as dist_ops

    vocab, hidden, rank, top_k, num_gens, K = 512, 32, 8, 16, 5, 7
    g = torch.Generator().manual_seed(11)
    # Tie-free FP32 logits: the CPU torch.topk orders ties its own way (the tie order is the device test's job).
    weight = torch.randn(vocab, hidden, generator=g) * 0.25
    x = torch.randn(num_gens * K, hidden, generator=g)
    anchors = torch.randint(0, vocab, (num_gens,), generator=g)
    selector = _selector(vocab, rank, hidden, top_k)

    ref_head = torch.nn.Module()
    ref_head.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
    ref_head.forward = lambda inp: inp @ ref_head.weight.t()
    ref_model = _draft_model(selector, ref_head)
    expected = _drafts(_worker(), ref_model, x, anchors, num_gens, K)

    heads = [_FakeHead(weight, t, r) for r in range(t)]
    models = [_draft_model(selector, h) for h in heads]
    workers = [_worker() for _ in range(t)]
    for w, m, h in zip(workers, models, heads):
        assert "draft_topk on" in draft_head.install(w, m, h)
        assert "draft_topk on" in draft_head.install(w, m, h)  # idempotent

    # Phase 1 records every rank's packed candidates; phase 2 hands each rank the group's gather.
    packs = {}

    def record(tensor, mapping, dim=0, sizes=None):
        packs[mapping.tp_rank] = tensor
        return tensor.repeat(mapping.tp_size, 1)

    monkeypatch.setattr(dist_ops, "allgather", record)
    for w, m in zip(workers, models):
        _drafts(w, m, x, anchors, num_gens, K)
    monkeypatch.setattr(
        dist_ops, "allgather", lambda tensor, mapping, dim=0, sizes=None: torch.cat([packs[r] for r in range(t)], 0)
    )
    for w, m in zip(workers, models):
        got = _drafts(w, m, x, anchors, num_gens, K)
        assert got.dtype == expected.dtype == torch.int32
        assert torch.equal(got, expected)
        assert getattr(w, draft_head.MARK).calls == 2


def test_d1_refusals():
    selector = _selector(64, 4, 16, 4)
    weight = torch.randn(64, 16)
    head = _FakeHead(weight, 4, 0)
    model = _draft_model(selector, head)
    w = _worker()
    assert draft_head.refusal(w, model, head) is None
    plain = torch.nn.Linear(16, 64)
    assert "E3" in draft_head.refusal(w, _draft_model(selector, plain), plain)
    odd = _FakeHead(torch.randn(66, 16), 4, 0)
    assert "equal shards" in draft_head.refusal(w, _draft_model(_selector(66, 4, 16, 4), odd), odd)
    model.candidate_selector = None
    assert "candidate selector" in draft_head.refusal(w, model, head)
    model.candidate_selector = selector
    w._d2t = torch.zeros(64, dtype=torch.long)
    assert "d2t" in draft_head.refusal(w, model, head)
    w._d2t = None
    model.logits_processor = torch.nn.Identity()
    assert "logits processor" in draft_head.refusal(w, model, head)
    assert "not a DFlashWorker" in draft_head.refusal(object(), model, head)
    with pytest.raises(ValueError, match="draft_topk"):
        draft_head.install(w, model, head)


def test_d1_non_block_and_foreign_logits_take_the_built_in_path():
    selector = _selector(64, 4, 16, 4)
    head = _FakeHead(torch.randn(64, 16), 4, 0)
    model = _draft_model(selector, head)
    w = _worker()
    draft_head.install(w, model, head)
    state = getattr(w, draft_head.MARK)
    # return_context_logits=False keeps the built-in (last-token) processor statements.
    assert not state.owns(torch.empty(3, 16))
    foreign = torch.randn(2, 3, 64)
    meta = SimpleNamespace(wants_advanced_draft_sampling=False)
    tokens = w.sample_draft_tokens(foreign, meta, 2, num_contexts=0)
    assert torch.equal(tokens, torch.argmax(foreign, dim=-1).int())


def test_switch_items():
    assert {"HYB_DRAFT_TOPK", "HYB_SPLIT_SAMPLER"} <= hyb_switches.ITEMS
    env = {"TRTLLM_MSO_ENABLE_HYB_DRAFT_TOPK": "1", "TRTLLM_MSO_ENABLE_HYB_SPLIT_SAMPLER": "1"}
    enabled, disabled, bad = hyb_switches.scan(env)
    assert {"HYB_DRAFT_TOPK", "HYB_SPLIT_SAMPLER"} <= enabled and not disabled and not bad


def test_d2_refusals():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
        split_head,
    )

    llm = SimpleNamespace(logits_processor=torch.nn.Identity(), lm_head=None, spec_worker=None)
    assert "target logits processor" in split_head.refusal(llm)
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenLogitsProcessor

    llm.logits_processor = MuseSparkOpenLogitsProcessor(0.1767766952966369, 20.0)
    assert "E3" in split_head.refusal(llm)
    head = _FakeHead(torch.randn(64, 16).to(torch.bfloat16), 4, 0)
    llm.lm_head = head
    assert "DFlashWorker" in split_head.refusal(llm)
    llm.spec_worker = _worker()
    assert split_head.refusal(llm) is None
    llm.draft_model = SimpleNamespace(logits_processor=llm.logits_processor)
    assert "shares the target logits processor" in split_head.refusal(llm)


def test_gather_bf16_lays_the_shards_out_in_vocabulary_order(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
        split_head,
    )
    from tensorrt_llm._torch.distributed import ops as dist_ops

    t, vocab, hidden, rows = 4, 64, 16, 5
    weight = torch.randint(-3, 4, (vocab, hidden)).to(torch.bfloat16)
    x = torch.randint(-3, 4, (rows, hidden)).to(torch.bfloat16)
    heads = [_FakeHead(weight, t, r) for r in range(t)]
    locals_ = [x @ h.weight.t() for h in heads]
    monkeypatch.setattr(dist_ops, "allgather", lambda tensor, mapping, dim=0, sizes=None: torch.cat(locals_, 0))
    out = split_head.gather_bf16(heads[1], x)
    assert out.dtype == torch.bfloat16 and torch.equal(out, x @ weight.t())
