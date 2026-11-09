# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attention-DP groups (``TRTLLM_ADPTP_ATTN_TP``) on Muse Spark Open's built-in model, CPU only (torch + the
tensorrt_llm package; no CUDA device; collectives are simulated in-process).

* MoE row slice (``MuseSparkOpenMoE._forward_group_rows``): every rank of a group sends its ``1/t`` row slice through
  the whole MoE block (router, pool, pre-norm, experts, per-expert post-norm + top-k sum, unpool) and the group
  all-gathers the unpooled rows. Simulated over every rank of a group, the gathered rows equal the stock block on
  all rows: exactly for a row-wise stand-in block, and to fp32 GEMM reduction order through the real MoE module.
* The other modules a group touches: the vision tower's attention reduces over the group, the KV-head duplication
  of the weight mappers splits over the group.
* CUDA graphs: the attention-DP graph padding (``CUDAGraphRunner._get_padded_batch``) pads every rank of a group to
  the same captured size, the same size as one rank per group would, and the MoE slices of a padded DFlash batch
  need no pad rows.

With the switch unset every path is the stock one.
"""

import os
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from tensorrt_llm._torch import adp_groups
from tensorrt_llm._torch.models import modeling_musespark_open as mso
from tensorrt_llm.mapping import Mapping

WORLD, T = 8, 4  # DP2TP4


@pytest.fixture
def clean_env():
    with mock.patch.dict(os.environ, {}, clear=False):
        for name in (adp_groups.ENV, adp_groups.LEGACY_ENV, adp_groups.CHECK_ENV, adp_groups.LEGACY_CHECK_ENV):
            os.environ.pop(name, None)
        yield


@pytest.fixture
def grouped(clean_env):
    os.environ[adp_groups.ENV] = str(T)
    yield


def adp_mapping(rank, world=WORLD):
    return Mapping(world_size=world, tp_size=world, moe_ep_size=world, rank=rank, gpus_per_node=4,
                   enable_attention_dp=True)


def _rowwise(x):
    """A row-wise stand-in for the MoE block: each output row depends on its input row only (exact on CPU)."""
    return torch.tanh(x) * 3 + x.sum(-1, keepdim=True)


def _slice(hidden, t, r):
    start, stop, width = adp_groups.row_slice(hidden.shape[0], t, r)
    local = hidden[start:stop]
    if stop - start < width:
        local = torch.cat([local, local.new_zeros(width - (stop - start), hidden.shape[1])])
    return local


class _GroupGather:
    """Stands in for ``distributed.allgather`` over a group mapping: rebuilds the group's gather by running every
    rank's slice through ``block`` (the same function every rank runs) and checks this rank's own contribution."""

    def __init__(self, hidden, t, block, exact=True):
        self.hidden, self.t, self.block, self.calls, self.exact = hidden, t, block, [], exact

    def __call__(self, out, mapping, dim=0):
        assert dim == 0 and mapping.tp_size == self.t and not mapping.enable_attention_dp
        self.calls.append((mapping.rank, list(mapping.tp_group)))
        parts = [self.block(_slice(self.hidden, self.t, r)) for r in range(self.t)]
        if self.exact:
            assert torch.equal(out, parts[mapping.tp_rank]), "this rank's slice output is not its group share"
        else:  # CPU GEMM libraries may pick a different blocking per call
            torch.testing.assert_close(out, parts[mapping.tp_rank], rtol=1e-5, atol=1e-6)
        return torch.cat(parts, dim=0)


class _Meta:

    def __init__(self, all_rank_num_tokens):
        self.all_rank_num_tokens = all_rank_num_tokens


def _stand_in(rank, t, block, seen):
    """A MuseSparkOpenMoE stand-in: the real ``_forward_group_rows`` / ``forward`` bound to it, ``_forward_rows``
    replaced by ``block`` (recording the per-rank token counts the expert dispatch would see)."""
    me = SimpleNamespace(_adp_group_tp=t, mapping=adp_mapping(rank), nvtx=mso.LayerNvtx("moe", 0, ("group_gather", )))
    me._adp_group_mapping = mso.adp_group_mapping(me.mapping, t) if t > 1 else None

    def forward_rows(x, attn_metadata):
        seen.append((x.shape[0], attn_metadata.all_rank_num_tokens if attn_metadata is not None else None))
        return block(x)

    me._forward_rows = forward_rows
    me._forward_group_rows = mso.MuseSparkOpenMoE._forward_group_rows.__get__(me)
    return me


class TestMoeRowSlice:

    @pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 8, 10, 16, 37, 64])
    def test_group_gather_equals_the_block_on_all_rows(self, grouped, rows):
        torch.manual_seed(rows)
        hidden = torch.randn(rows, 16)
        want = _rowwise(hidden)
        stock_tokens = [rows] * T + [7] * T  # group 0 holds `rows`, group 1 another batch
        for rank in range(T):
            seen = []
            me = _stand_in(rank, T, _rowwise, seen)
            meta = _Meta(list(stock_tokens))
            gather = _GroupGather(hidden, T, _rowwise)
            with mock.patch.object(mso, "allgather", gather):
                got = mso.MuseSparkOpenMoE.forward(me, hidden, meta)
            assert torch.equal(got, want)
            width = adp_groups.row_slice(rows, T, 0)[2]
            # the dispatch saw this rank's slice and every rank's slice width; the metadata is restored after
            assert seen == [(width, [width] * T + [2] * T)]
            assert meta.all_rank_num_tokens == stock_tokens
            assert gather.calls == [(rank, list(range(T)))]

    def test_pad_rows_are_zero_and_dropped(self, grouped):
        hidden = torch.randn(5, 8)  # width 2: rank 2 holds row 4 + one pad row, rank 3 two pad rows
        assert torch.equal(_slice(hidden, T, 2)[1], torch.zeros(8))
        assert torch.equal(_slice(hidden, T, 3), torch.zeros(2, 8))
        seen = []
        me = _stand_in(3, T, _rowwise, seen)
        with mock.patch.object(mso, "allgather", _GroupGather(hidden, T, _rowwise)):
            got = mso.MuseSparkOpenMoE.forward(me, hidden, _Meta([5] * WORLD))
        assert got.shape == (5, 8) and torch.equal(got, _rowwise(hidden))

    def test_metadata_restored_on_error(self, grouped):

        def boom(x):
            raise RuntimeError("expert failure")

        me = _stand_in(1, T, boom, [])
        meta = _Meta([8] * WORLD)
        with pytest.raises(RuntimeError, match="expert failure"):
            mso.MuseSparkOpenMoE.forward(me, torch.randn(8, 4), meta)
        assert meta.all_rank_num_tokens == [8] * WORLD

    def test_no_metadata_passes_none(self, grouped):
        seen = []
        me = _stand_in(0, T, _rowwise, seen)
        hidden = torch.randn(4, 4)
        with mock.patch.object(mso, "allgather", _GroupGather(hidden, T, _rowwise)):
            mso.MuseSparkOpenMoE.forward(me, hidden, None)
        assert seen == [(1, None)]

    def test_group_ranks_must_agree_on_rows(self, grouped):
        me = _stand_in(0, T, _rowwise, [])
        with pytest.raises(ValueError, match="group 0 ranks report different row counts"):
            mso.MuseSparkOpenMoE.forward(me, torch.randn(4, 4), _Meta([4, 4, 4, 3, 1, 1, 1, 1]))

    def test_sequence_parallel_is_refused_under_groups(self, grouped):
        me = _stand_in(0, T, _rowwise, [])
        with pytest.raises(ValueError, match="exclusive"):
            mso.MuseSparkOpenMoE.forward(me, torch.randn(4, 4), _Meta([4] * WORLD), sp_num_tokens=4)

    def test_stock_forward_untouched(self, clean_env):
        """t == 1, a module built without __init__, or the group's own re-entry: forward goes straight into the
        stock body (whose first read is ``self.experts``), never the group path."""
        never = mock.Mock(side_effect=AssertionError("group path taken"))
        for me, kw in ((_stand_in(0, 1, _rowwise, []), {}), (SimpleNamespace(), {}),
                       (SimpleNamespace(_adp_group_tp=T), {"_group_slice": True})):
            me._forward_group_rows = never
            for sp in (None, 24):
                with pytest.raises(AttributeError, match="experts"):
                    mso.MuseSparkOpenMoE.forward(me, torch.randn(6, 4), _Meta([6] * WORLD), sp_num_tokens=sp, **kw)
        never.assert_not_called()


class TestGroupMapping:

    @pytest.mark.parametrize("world", [8, 16, 32])
    def test_group_mapping_is_plain_tp_over_the_group(self, world):
        for rank in range(world):
            m = mso.adp_group_mapping(adp_mapping(rank, world), T)
            assert (m.tp_size, m.tp_rank, m.pp_size) == (T, rank % T, world // T)
            assert list(m.tp_group) == adp_groups.group_tp_ranks(rank // T, T)
            assert not m.enable_attention_dp and m.world_size == world


# ---------------------------------------------------------------------------------------------------------------
# The real MuseSparkOpenMoE (tiny fp32 shapes; the expert backend and the all-reduce are stubbed)
# ---------------------------------------------------------------------------------------------------------------
HID, EXP_HID, EXPERTS, TOPK = 64, 32, 8, 2


class _FakeAllReduce:

    def __init__(self, mapping=None, strategy=None, dtype=None, **kwargs):
        self.mapping = mapping


class _FakeExperts:
    """An attention-DP expert layer with a communication strategy: returns the finalized, combined rows of this
    rank's tokens (a row-wise function of the pooled row and its router logits), as ExternalCommMoEScheduler does."""

    def __init__(self, routing_method, **kwargs):
        self.routing_method = routing_method
        self.comm = object()
        self.unfinalized_combine_fn = None
        self.calls = []
        self.proj = torch.randn(EXP_HID, EXP_HID, generator=torch.Generator().manual_seed(7)) / EXP_HID**0.5

    def __call__(self, x, router_logits, *, do_finalize, output_dtype, all_rank_num_tokens, use_dp_padding):
        assert not do_finalize and not use_dp_padding
        self.calls.append((x.shape[0], all_rank_num_tokens))
        return torch.tanh(x @ self.proj) * router_logits.softmax(-1).max(-1, keepdim=True).values


def _moe(mapping):
    config = SimpleNamespace(hidden_size=HID, expert_hidden_size=EXP_HID, num_experts=EXPERTS, moe_topk=TOPK,
                             metap_multiplier=0.5, rms_norm_eps=1e-6, rms_post_norm_eps=1e-6,
                             torch_dtype=torch.float32, router_score_division_eps=1e-20, intermediate_size=EXP_HID)
    model_config = SimpleNamespace(pretrained_config=config, mapping=mapping, quant_config=None)
    with mock.patch.object(mso, "create_moe", side_effect=lambda **kw: _FakeExperts(**kw)), \
            mock.patch.object(mso, "AllReduce", _FakeAllReduce):
        moe = mso.MuseSparkOpenMoE(model_config, layer_idx=3)
    gen = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for linear in (moe.router, moe.pooler, moe.unpooler):
            linear.weight.copy_(torch.randn(linear.weight.shape, generator=gen) / linear.weight.shape[1]**0.5)
        moe.pre_expert_norm.weight.copy_(torch.randn(EXP_HID, generator=gen) * 0.1)
    return moe


class TestMoeModule:

    def test_init_grouped(self, grouped):
        for rank in (0, 5):
            moe = _moe(adp_mapping(rank))
            assert moe._adp_group_tp == T
            assert list(moe._adp_group_mapping.tp_group) == adp_groups.group_tp_ranks(rank // T, T)
            # the model-owned finalize is still the combine hook (attention-DP wide-EP layout)
            assert moe.experts.unfinalized_combine_fn == moe.finalize

    def test_init_unset_is_stock(self, clean_env):
        moe = _moe(adp_mapping(5))
        assert moe._adp_group_tp == 1 and moe._adp_group_mapping is None

    @pytest.mark.parametrize("rows", [3, 8, 16])
    def test_grouped_equals_stock_block(self, clean_env, rows):
        """The real block on group slices + the group gather == the real block on every row (fp32, reduction order
        of the CPU GEMMs at different M only)."""
        hidden = torch.randn(rows, HID, generator=torch.Generator().manual_seed(rows))
        stock = _moe(adp_mapping(0))
        with torch.no_grad():
            want = stock(hidden, _Meta([rows] * WORLD))
        assert stock.experts.calls == [(rows, [rows] * WORLD)]
        os.environ[adp_groups.ENV] = str(T)
        moe = _moe(adp_mapping(0))
        moe.load_state_dict(stock.state_dict())
        block = lambda x: moe._forward_rows(x, _Meta(None))  # noqa: E731  (the group gather's re-run)
        width = adp_groups.row_slice(rows, T, 0)[2]
        for rank in range(T):
            moe.mapping = adp_mapping(rank)
            moe._adp_group_mapping = mso.adp_group_mapping(moe.mapping, T)  # as __init__ builds it on `rank`
            moe.experts.calls.clear()
            with torch.no_grad(), mock.patch.object(mso, "allgather", _GroupGather(hidden, T, block, exact=False)):
                got = moe(hidden, _Meta([rows] * WORLD))
            assert moe.experts.calls[0] == (width, [width] * WORLD)
            assert got.shape == want.shape
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------------------------------------------
# Other modules under groups
# ---------------------------------------------------------------------------------------------------------------
class TestVisionAttention:

    def _attn(self, mapping):
        import tensorrt_llm._torch.attention.attention as attention_mod
        import tensorrt_llm._torch.distributed as dist_mod
        from tensorrt_llm._torch.model_config import ModelConfig
        from tensorrt_llm._torch.models.musespark_open_vision import MuseSparkOpenVisionAttention

        config = ModelConfig(mapping=mapping, skip_create_weights_in_init=True,
                             pretrained_config=SimpleNamespace(torch_dtype=torch.bfloat16))
        backend = mock.MagicMock()
        backend.support_fused_qkv.return_value = True
        with mock.patch.object(dist_mod, "AllReduce", _FakeAllReduce), \
                mock.patch.object(attention_mod, "create_attention", return_value=backend):
            return MuseSparkOpenVisionAttention(config, layer_idx=0, hidden_size=1024, num_heads=16)

    def test_grouped_reduces_over_the_group(self, grouped):
        attn = self._attn(adp_mapping(6))
        assert (attn.tp_size, attn.num_heads) == (T, 16 // T)
        assert attn.o_proj.all_reduce is not None
        assert list(attn.o_proj.all_reduce.mapping.tp_group) == [4, 5, 6, 7]

    def test_stock_adp_and_tp(self, clean_env):
        attn = self._attn(adp_mapping(6))
        assert (attn.tp_size, attn.num_heads) == (1, 16)
        assert attn.o_proj.all_reduce is None
        tp = self._attn(Mapping(world_size=4, tp_size=4, rank=1, gpus_per_node=4))
        assert tp.tp_size == 4 and tp.o_proj.all_reduce is not None

    @pytest.mark.parametrize("env", [None, "1", "4"])
    def test_predicate_reduces_to_stock(self, clean_env, env):
        if env is not None:
            os.environ[adp_groups.ENV] = env
        for m in (adp_mapping(3), Mapping(world_size=4, tp_size=4, rank=1), Mapping(world_size=1, tp_size=1)):
            stock = not m.enable_attention_dp and m.tp_size > 1
            new = adp_groups.attn_tp_size(m) > 1
            assert new == (stock or (m.enable_attention_dp and env == "4"))


class TestKvDuplicationTp:
    """The weight mappers duplicate KV heads for the attention TP the heads are split over."""

    def _tp(self, mapping):
        from tensorrt_llm._torch.model_config import ModelConfig
        from tensorrt_llm._torch.models.checkpoints.hf.weight_mapper import HfWeightMapper

        mapper = HfWeightMapper()
        config = ModelConfig(mapping=mapping, skip_create_weights_in_init=True)
        mapper.init_model_and_config(SimpleNamespace(model_config=config, config=SimpleNamespace()), config)
        return mapper._tp_size

    def test_values(self, clean_env):
        assert self._tp(adp_mapping(3)) == 1
        assert self._tp(Mapping(world_size=4, tp_size=4, rank=1)) == 4
        os.environ[adp_groups.ENV] = str(T)
        assert self._tp(adp_mapping(3)) == T
        assert self._tp(Mapping(world_size=4, tp_size=4, rank=1)) == 4

    def test_drafter_with_fewer_kv_heads_than_the_group(self, grouped):
        """A drafter with 2 KV heads under groups of 4 duplicates each head twice (one per group rank), as TEP4."""
        from tensorrt_llm._torch.models.modeling_utils import duplicate_kv_weight

        w = torch.arange(2 * 3 * 5, dtype=torch.float32).reshape(2 * 3, 5)  # 2 heads of dim 3
        dup = duplicate_kv_weight(w, num_kv_heads=2, tensor_parallel_size=self._tp(adp_mapping(1)))
        assert dup.shape == (4 * 3, 5)


# ---------------------------------------------------------------------------------------------------------------
# CUDA graphs under groups
# ---------------------------------------------------------------------------------------------------------------
GRAPH_SIZES = [1, 2, 4, 8, 16, 32]


class _Batch:

    def __init__(self, n, can_run=True):
        self.generation_requests = [SimpleNamespace(py_request_id=i) for i in range(n)]
        self.context_requests = []
        self.can_run_cuda_graph = can_run

    @property
    def batch_size(self):
        return len(self.generation_requests) + len(self.context_requests)


def _graph_runner(rank, rows_per_rank):
    """A CUDAGraphRunner stand-in on ``rank`` whose ADP gather returns every rank's (can_run, batch size, tier)."""
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner

    class _Dist:

        def tp_allgather_int64(self, values):
            return np.asarray([[int(c), b, values[2]] for c, b in rows_per_rank], dtype=np.int64)

    me = SimpleNamespace(
        enabled=True, padding_enabled=True, max_supported_batch_size=GRAPH_SIZES[-1],
        enable_encoder_decoder_mixed_cuda_graph=False,
        config=SimpleNamespace(enable_attention_dp=True, mapping=adp_mapping(rank), dist=_Dist(),
                               batch_size=GRAPH_SIZES[-1]),
        padding_dummy_requests={},
        _round_up_batch_size_with_draft_len=lambda bs, k: GRAPH_SIZES[np.searchsorted(GRAPH_SIZES, bs)],
        _get_or_create_padding_dummy=lambda rm, k: SimpleNamespace(py_request_id=-1, is_cuda_graph_dummy=True))
    for name in ("_can_run_cuda_graph_batch", "_gather_adp_graph_batch_info", "_get_padded_batch"):
        setattr(me, name, getattr(CUDAGraphRunner, name).__get__(me))
    return me


class TestCudaGraphPadding:
    K = 7  # DFlash draft length: 1 + K rows per request

    def _padded(self, rows_per_rank):
        out = []
        for rank, (can_run, bs) in enumerate(rows_per_rank):
            batch = _Batch(bs, can_run)
            _graph_runner(rank, rows_per_rank)._get_padded_batch(batch, None, self.K)
            out.append(batch.batch_size)
        return out

    @pytest.mark.parametrize("group_bs", [(3, 5), (8, 8), (1, 16), (13, 2)])
    def test_groups_pad_alike_and_like_one_rank_per_group(self, grouped, group_bs):
        grouped_rows = [(True, bs) for bs in group_bs for _ in range(T)]
        padded = self._padded(grouped_rows)
        assert len(set(padded)) == 1  # one captured size on every rank: the graph keys agree
        collapsed = [(True, bs) for bs in group_bs]
        dp_only = []
        for rank, (can_run, bs) in enumerate(collapsed):
            batch = _Batch(bs, can_run)
            _graph_runner(rank, collapsed)._get_padded_batch(batch, None, self.K)
            dp_only.append(batch.batch_size)
        assert padded[0] == dp_only[0]
        # the MoE slices of a padded DFlash step need no pad rows: (1 + K) rows per request, divisible by T
        tokens = [padded[0] * (1 + self.K)] * WORLD
        widths = adp_groups.sliced_rank_tokens(tokens, T)
        assert all(w * T == tokens[0] for w in widths)

    def test_one_group_eager_pads_each_group_alike(self, grouped):
        """A group that cannot replay: no rank pads to the fleet maximum; the stock local rounding still applies,
        identically on every rank of a group (the ranks of a group keep one batch)."""
        rows = [(True, 3)] * T + [(False, 5)] * T
        padded = self._padded(rows)
        assert padded == [4] * T + [5] * T
