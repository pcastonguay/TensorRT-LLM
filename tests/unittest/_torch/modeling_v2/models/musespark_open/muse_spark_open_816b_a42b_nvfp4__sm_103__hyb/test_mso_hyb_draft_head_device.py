# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""hyb3-draft D1 / D2 on one GB300 GPU at the Muse Spark Open head geometry (vocab 202048, hidden 8192, group of 4).

Logits: the real LM head (``MSO_MODEL_DIR``: ``lm_head.weight`` read from the checkpoint's safetensors) times
BF16 hidden rows (random, RMS 1), so the logits sit on the head's real BF16 grid and the top-k has the real tie
pattern; without ``MSO_MODEL_DIR`` a random BF16 head stands in. Every logits tensor is dumped once per row count to
``MSO_DUMP_DIR`` (if set) for replay. The group all-gathers are emulated in process (the shards are concatenated in
rank order, which is what the NCCL all-gather over the group returns).

D1 (draft_topk), against the built-in CUDA path, bitwise:
* the soft cap of the shard == the slice of the full row's soft cap;
* ``merge_topk`` == ``torch.topk(full_row, 16)``: values, ids and order, ties included (rows with forced ties across
  the four shard boundaries and a 30-way tie of the maximum are added);
* ``compact_argmax`` == ``torch.argmax`` of the built-in ``-inf`` row (ties, -inf, NaN);
* end to end: candidates + selector + walk + argmax == the built-in ``select_candidate_path`` + argmax draft tokens.

D2 (split_sampler), bitwise: the tokens ``split_sample`` draws from the gathered BF16 row == the built-in processor's
FP32 cap of the E3 FP32 row + ``fused_sample_from_logits`` at 8..384 rows (temperature 1, top-p 0.95, as served;
plus unfiltered rows), and the materialized FP32 row == the built-in processor's row.
"""

from __future__ import annotations

import json
import os

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    draft_head,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

T = 4
VOCAB = 202048
HIDDEN = 8192
K = 16
DRAFT_M, DRAFT_CAP = 0.1767766952966369, 20.0
ROWS = (8, 16, 32, 56, 64, 112, 128, 129, 136, 168, 192, 200, 224, 256, 288, 320, 336, 384)
DEV = "cuda"


def _lm_head_weight() -> torch.Tensor:
    d = os.environ.get("MSO_MODEL_DIR")
    if d:
        from safetensors import safe_open

        index = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        key = next(k for k in index if k.endswith("lm_head.weight"))
        with safe_open(os.path.join(d, index[key]), framework="pt", device="cpu") as f:
            w = f.get_tensor(key)
        assert tuple(w.shape) == (VOCAB, HIDDEN), w.shape
        print(f"[d1d2] real LM head {key} from {index[key]}")
        return w.to(DEV, torch.bfloat16)
    g = torch.Generator(device=DEV).manual_seed(0)
    return (torch.randn(VOCAB, HIDDEN, generator=g, device=DEV) * 0.02).to(torch.bfloat16)


@pytest.fixture(scope="module")
def weight():
    return _lm_head_weight()


def _target_constants():
    d = os.environ.get("MSO_MODEL_DIR")
    if d:
        cfg = json.load(open(os.path.join(d, "config.json")))
        for c in (cfg, cfg.get("text_config", {})):
            for mk, ck in (("metap_multiplier", "output_soft_cap_temp"), ("output_multiplier", "final_logit_softcapping")):
                if mk in c and ck in c:
                    print(f"[d1d2] target cap constants {mk}={c[mk]!r} {ck}={c[ck]!r}")
                    return float(c[mk]), float(c[ck])
        print("[d1d2] target cap constants not in config.json; using the drafter's")
    return DRAFT_M, DRAFT_CAP


def _hidden(rows, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(rows, HIDDEN, generator=g, device=DEV)
    return (x / x.pow(2).mean(-1, keepdim=True).sqrt()).to(torch.bfloat16)


def _draft_transform(logits):
    # DFlashForCausalLM.apply_draft_logit_transform's statements.
    logits = logits.float()
    logits.mul_(DRAFT_M)
    logits.div_(DRAFT_CAP).tanh_().mul_(DRAFT_CAP)
    return logits


def _shards(weight, x):
    s = VOCAB // T
    return [x @ weight[r * s : (r + 1) * s].t() for r in range(T)]  # what each rank's E3 shard GEMM gives


def _dump(name, t):
    d = os.environ.get("MSO_DUMP_DIR")
    if d:
        os.makedirs(d, exist_ok=True)
        torch.save(t.cpu(), os.path.join(d, f"{name}.pt"))


def _merge(locals_capped):
    s = VOCAB // T
    packs = []

    def record(p):
        packs.append(p)
        return p.repeat(T, 1)

    for r, loc in enumerate(locals_capped):
        draft_head.merge_topk(loc, K, r * s, record, T)
    return draft_head.merge_topk(locals_capped[0], K, 0, lambda p: torch.cat(packs, 0), T)


def _force_ties(full):
    s = VOCAB // T
    rows = full.shape[0]
    top = full.max(dim=-1).values
    full[0, 1000:1030] = top[0]  # a 30-way tie of the maximum inside one shard
    for r in range(T):  # the same value at the start of every shard and just before its end
        full[1, r * s] = top[1] + 1
        full[1, r * s + s - 1] = top[1] + 1
    if rows > 2:  # the k-th value tied across shards
        kth = torch.topk(full[2], K).values[K - 1]
        for r in range(T):
            full[2, r * s + 7] = kth
    return full


@pytest.mark.parametrize("rows", ROWS)
def test_d1_cap_and_topk_bitwise(weight, rows):
    x = _hidden(rows, seed=rows)
    shards = _shards(weight, x)
    full_bf16 = torch.cat(shards, dim=1)
    _dump(f"draft_logits_bf16_r{rows}", full_bf16)
    full = _draft_transform(full_bf16)  # the built-in: E3 FP32 row, then the transform
    capped = [_draft_transform(sh) for sh in shards]  # D1: the same statements on each shard
    assert torch.equal(torch.cat(capped, dim=1), full)
    for forced in (False, True):
        f = _force_ties(full.clone()) if forced else full
        locs = [c.clone() for c in f.split(VOCAB // T, dim=1)] if forced else capped
        ref_v, ref_i = torch.topk(f, K, dim=-1)
        got_v, got_i = _merge(locs)
        ties = int(sum(int(torch.unique(ref_v[i]).numel() < K) for i in range(rows)))
        print(f"[d1d2] D1 topk rows {rows} forced {forced}: rows with ties in the top-{K} {ties}/{rows}")
        # Bitwise: values, ids AND order (ties included) at every row count.
        order = int((got_i != ref_i).any(-1).sum())
        print(f"[d1d2] D1 topk rows {rows} forced {forced}: rows whose tied candidates are ordered differently "
              f"{order}/{rows}")
        assert torch.equal(got_v, ref_v)
        assert torch.equal(got_i, ref_i)
        # The selection stage: stock_selection on the ascending-id candidate superset == CUDA topk(sorted=False).
        uv, ui = torch.topk(f, K, dim=-1, sorted=False)
        cand_i = torch.sort(torch.topk(f, 4 * K, dim=-1).indices, dim=-1).values
        sv, si = draft_head.stock_selection(f.gather(-1, cand_i), cand_i.float(), K)
        assert torch.equal(si.long(), ui) and torch.equal(sv, uv)


def test_d1_compact_argmax_cuda():
    g = torch.Generator(device=DEV).manual_seed(1)
    for trial in range(20):
        ids = torch.stack([torch.randperm(VOCAB, generator=g, device=DEV)[:K] for _ in range(64)]).view(8, 8, K)
        scores = torch.randint(-3, 3, (8, 8, K), generator=g, device=DEV).float()
        scores[0, 0] = float("-inf")
        scores[1, 1, 3] = float("nan")
        scores[2, 2, :10] = float("-inf")
        row = torch.full((8, 8, VOCAB), float("-inf"), device=DEV)
        row.scatter_(-1, ids, scores)
        assert torch.equal(draft_head.compact_argmax(ids, scores), torch.argmax(row, dim=-1))


@pytest.mark.parametrize("rows", (56, 112, 168, 224, 280, 336, 385))
def test_d1_drafts_end_to_end(weight, rows):
    from tensorrt_llm._torch.models.modeling_dflash import DFlash2CandidateSelector, dflash2_walk_candidate_paths

    g = torch.Generator(device=DEV).manual_seed(7)
    rank = 256
    sel = DFlash2CandidateSelector(
        (torch.randn(VOCAB, rank, generator=g, device=DEV) * 0.05).to(torch.bfloat16),
        (torch.randn(VOCAB, rank, generator=g, device=DEV) * 0.05).to(torch.bfloat16),
        (torch.randn(rank, HIDDEN, generator=g, device=DEV) * 0.01).to(torch.bfloat16),
        K, VOCAB, rank,
    ).to(DEV)
    B, KD = rows // 7, 7
    x = _hidden(B * KD, seed=100 + rows)
    shards = _shards(weight, x)
    full = _draft_transform(torch.cat(shards, dim=1)).view(B, KD, VOCAB)
    anchors = torch.randint(0, VOCAB, (B,), generator=g, device=DEV)
    hid = x.view(B, KD, HIDDEN)
    # The built-in: torch.topk on the full row, select_candidate_path's statements, argmax.
    uv, ci = torch.topk(full, K, dim=-1)
    edge = sel(ci, uv, hid, anchors)
    realized = dflash2_walk_candidate_paths(ci, edge)
    block = full.clone()
    block.fill_(float("-inf"))
    block.scatter_(-1, ci, realized.to(block.dtype))
    ref = torch.argmax(block, dim=-1).int()
    # D1.
    v, i = _merge([_draft_transform(sh) for sh in shards])
    i, v = i.view(B, KD, K), v.view(B, KD, K)
    assert torch.equal(v, uv) and torch.equal(i, ci)  # candidates bitwise, order included
    realized2 = dflash2_walk_candidate_paths(i, sel(i, v, hid, anchors))
    got = draft_head.compact_argmax(i, realized2.to(torch.float32)).int()
    # Also the built-in statements on D1's candidates (isolates compact_argmax from the candidate order).
    block2 = full.clone()
    block2.fill_(float("-inf"))
    block2.scatter_(-1, i, realized2.to(block2.dtype))
    assert torch.equal(got, torch.argmax(block2, dim=-1).int())
    print(f"[d1d2] D1 drafts rows {rows}: candidate order differs in {int((i != ci).any(-1).sum())}/{B * KD} "
          f"positions; draft tokens differ in {int((got != ref).sum())}/{B * KD}")
    assert torch.equal(got, ref)


@pytest.fixture(scope="module")
def hs():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.ops.spec import (  # noqa: E501
        head_sampler,
    )

    head_sampler.load_library()
    return head_sampler


@pytest.mark.parametrize("rows", (8, 32, 64, 128, 256, 384))
@pytest.mark.parametrize("filtered", (True, False))
def test_d2_split_sampler_bitwise(weight, hs, rows, filtered):
    m, cap = _target_constants()
    x = _hidden(rows, seed=1000 + rows)
    shards = _shards(weight, x)
    # D2's pending row (split_head.gather_bf16: the gathered shards in vocabulary order, BF16).
    bf16_row = torch.cat(shards, dim=1).contiguous()
    _dump(f"target_logits_bf16_r{rows}", bf16_row)
    # The built-in: E3's FP32 row, then MuseSparkOpenLogitsProcessor's statements.
    e3 = torch.empty((rows, VOCAB), dtype=torch.float32, device=DEV)
    e3.copy_(bf16_row)
    logits = e3.float()
    logits = logits.float() * m
    builtin = cap * torch.tanh(logits / cap)
    assert torch.equal(hs.reference_capped(bf16_row, m, cap), builtin)  # D2's materialize path
    g = torch.Generator(device=DEV).manual_seed(rows)
    temps = torch.ones(rows, device=DEV)
    top_ks = torch.zeros(rows, dtype=torch.int32, device=DEV)
    top_ps = torch.full((rows,), 0.95 if filtered else 1.0, device=DEV)
    min_ps = torch.zeros(rows, device=DEV)
    states = hs.new_states(rows, torch.device(DEV))
    mismatches = 0
    for trial in range(8):
        seed = torch.randint(0, 2**62, (rows,), generator=g, device=DEV)
        offset = torch.randint(0, 2**20, (rows,), generator=g, device=DEV)
        ref = torch.ops.trtllm.fused_sample_from_logits(builtin, temps, top_ks, top_ps, min_ps, seed, offset)
        got = hs.split_sample(bf16_row, temps, top_ks, top_ps, min_ps, seed, offset, m, cap, states, pdl=False)
        mismatches += int((got.to(ref.dtype) != ref).sum())
    print(f"[d1d2] D2 split_sample rows {rows} top_p {'0.95' if filtered else '1.0'}: {mismatches} token mismatches")
    assert mismatches == 0
