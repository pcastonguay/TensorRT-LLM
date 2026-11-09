# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attention-DP groups (``TRTLLM_ADPTP_ATTN_TP``): the review fixes, CPU only (torch + the tensorrt_llm package; no
CUDA device; collectives are stubbed or simulated in-process).

* B1: a drafter backbone built from a stock decoder layer (the MSO DFlash 2 checkpoint resolves to
  ``Qwen3ForCausalLM``) keeps its attention output all-reduce over the group: ``Qwen3DecoderLayer`` and
  ``LlamaDecoderLayer`` no longer take the "attention DP needs no reduce" shortcut when grouped, and ``Attention``
  refuses the shortcut at build time (``reduce_output=False``) and at forward time (``enable_allreduce=False``).
* M1: the DFlash worker gives every rank of a group the group leader's drafts (and accepted tokens) through one
  all-gather over the group (``DFlashWorker._group_leader_copy``).
* M2: the executor refuses a KV connector or the disaggregated KV transceiver in group mode.

With the switch unset every path is the stock one.
"""

import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tensorrt_llm._torch import adp_groups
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


def group_of(rank, t=T):
    return list(range(rank // t * t, rank // t * t + t))


class _FakeAllReduce:
    """Stands in for distributed.AllReduce (its workspace needs CUDA IPC); records the mapping it reduces over."""

    def __init__(self, mapping=None, strategy=None, dtype=None, **kwargs):
        self.mapping = mapping


def _stubbed(build):
    """Run ``build`` with the attention backend and the all-reduce workspace stubbed (CPU)."""
    import tensorrt_llm._torch.attention.attention as attention_mod
    import tensorrt_llm._torch.distributed as dist_mod

    backend = mock.MagicMock()
    backend.support_fused_qkv.return_value = True
    # RotaryEmbedding builds its cos/sin table on the device (unfused RoPE, e.g. Qwen3's QK-norm attention).
    with mock.patch.object(dist_mod, "AllReduce", _FakeAllReduce), \
            mock.patch.object(attention_mod, "create_attention", return_value=backend), \
            mock.patch.object(attention_mod, "RotaryEmbedding", mock.MagicMock()):
        return build()


# --------------------------------------------------------------------------------------------------- B1: backbones
# The MSO DFlash 2 drafter (Muse-Spark-Open-DFlash2/config.json): model_type qwen3, 64 Q / 8 KV heads of 64.
D_HEADS, D_KV, D_DIM, D_HIDDEN = 64, 8, 64, 4096


def _qwen3_layer(mapping):
    from transformers import Qwen3Config

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_qwen3 import Qwen3DecoderLayer

    cfg = Qwen3Config(hidden_size=D_HIDDEN, num_attention_heads=D_HEADS, num_key_value_heads=D_KV, head_dim=D_DIM,
                      intermediate_size=2 * D_HIDDEN, num_hidden_layers=2, max_position_embeddings=4096,
                      torch_dtype=torch.bfloat16)
    config = ModelConfig(mapping=mapping, pretrained_config=cfg, skip_create_weights_in_init=True)
    # QKNormRoPEAttention allocates an aux CUDA stream + events in __init__.
    with mock.patch("torch.cuda.Stream", mock.MagicMock()), mock.patch("torch.cuda.Event", mock.MagicMock()):
        return _stubbed(lambda: Qwen3DecoderLayer(config, layer_idx=0))


def _llama_layer(mapping):
    from transformers import LlamaConfig

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_llama import LlamaDecoderLayer

    cfg = LlamaConfig(hidden_size=D_HIDDEN, num_attention_heads=D_HEADS, num_key_value_heads=D_KV, head_dim=D_DIM,
                      intermediate_size=2 * D_HIDDEN, num_hidden_layers=2, max_position_embeddings=4096,
                      torch_dtype=torch.bfloat16)
    config = ModelConfig(mapping=mapping, pretrained_config=cfg, skip_create_weights_in_init=True)
    return _stubbed(lambda: LlamaDecoderLayer(config, layer_idx=0))


class TestQwen3DrafterBackbone:
    """B1: the drafter's backbone layer (Qwen3) under groups is a TP-t attention rank that all-reduces over the group;
    its MLP stays replicated (no reduce)."""

    @pytest.mark.parametrize("rank", [0, 5, 7])
    def test_grouped_reduces_over_the_group(self, grouped, rank):
        layer = _qwen3_layer(adp_mapping(rank))
        attn = layer.self_attn
        assert (attn.tp_size, attn.num_heads, attn.num_key_value_heads) == (T, D_HEADS // T, D_KV // T)
        assert attn.o_proj.reduce_output
        assert attn.o_proj.all_reduce is not None
        assert list(attn.o_proj.all_reduce.mapping.tp_group) == group_of(rank)
        assert not layer.disable_attn_allreduce
        assert layer.disable_mlp_allreduce  # MLP replicated under attention DP (overridden tp 1)

    def test_unset_is_stock_adp(self, clean_env):
        layer = _qwen3_layer(adp_mapping(5))
        attn = layer.self_attn
        assert (attn.tp_size, attn.num_heads) == (1, D_HEADS)
        assert not attn.o_proj.reduce_output and attn.o_proj.all_reduce is None
        assert layer.disable_attn_allreduce and layer.disable_mlp_allreduce

    def test_plain_tp_is_stock(self, clean_env):
        layer = _qwen3_layer(Mapping(world_size=4, tp_size=4, rank=2, gpus_per_node=4))
        assert layer.self_attn.o_proj.reduce_output and not layer.disable_attn_allreduce

    @pytest.mark.parametrize("env", [None, "1", "4"])
    def test_predicates_reduce_to_stock(self, clean_env, env):
        """needs_tp_reduce / can_skip_attn_for_dp equal the stock expressions unless grouped."""
        if env is not None:
            os.environ[adp_groups.ENV] = env
        for m in (adp_mapping(3), Mapping(world_size=4, tp_size=4, rank=1), Mapping(world_size=1, tp_size=1)):
            grouped_now = m.enable_attention_dp and env == "4"
            stock_reduce = not m.enable_attention_dp and m.tp_size > 1
            assert (adp_groups.attn_tp_size(m) > 1) == (stock_reduce or grouped_now)
            stock_skip = m.enable_attention_dp
            assert (m.enable_attention_dp and not adp_groups.is_grouped(m)) == (stock_skip and not grouped_now)


class TestLlamaBackbone:

    def test_grouped_keeps_attention_allreduce(self, grouped):
        layer = _llama_layer(adp_mapping(6))
        assert not layer.disable_attn_allreduce
        assert list(layer.self_attn.o_proj.all_reduce.mapping.tp_group) == group_of(6)

    def test_unset_is_stock(self, clean_env):
        layer = _llama_layer(adp_mapping(6))
        assert layer.disable_attn_allreduce


class TestAttentionGuard:
    """B1 guard: under groups the built-in Attention refuses a skipped output all-reduce."""

    def _attention(self, mapping, **kwargs):
        import tensorrt_llm._torch.attention.attention as attention_mod
        from tensorrt_llm._torch.model_config import ModelConfig

        config = ModelConfig(mapping=mapping, skip_create_weights_in_init=True)
        return _stubbed(lambda: attention_mod.Attention(
            hidden_size=D_HIDDEN, num_attention_heads=D_HEADS, num_key_value_heads=D_KV, max_position_embeddings=4096,
            bias=False, layer_idx=3, dtype=torch.bfloat16, config=config, head_dim=D_DIM, **kwargs))

    def test_build_refuses_reduce_output_false(self, grouped):
        with pytest.raises(ValueError, match="reduce_output=False"):
            self._attention(adp_mapping(1), reduce_output=False)

    def test_build_stock_allows_reduce_output_false(self, clean_env):
        attn = self._attention(adp_mapping(1), reduce_output=False)
        assert not attn._adp_grouped
        attn = self._attention(Mapping(world_size=4, tp_size=4, rank=1, gpus_per_node=4), reduce_output=False)
        assert not attn._adp_grouped and attn.o_proj.all_reduce is None

    def _forward(self, attn, params):
        """Attention.forward with the projections / backend stubbed; returns what o_proj was called with."""
        from tensorrt_llm._torch.distributed import AllReduceParams

        calls = []

        def o_proj(x, all_reduce_params=None, **kwargs):
            calls.append(all_reduce_params)
            return x

        # Plain attributes shadow the registered submodules (instance __dict__ wins over nn.Module.__getattr__).
        object.__setattr__(attn, "qkv_proj", lambda h: h)
        object.__setattr__(attn, "o_proj", o_proj)
        object.__setattr__(attn, "preprocess_qkv", lambda qkv, pos: (qkv, None, None, None))
        object.__setattr__(attn, "convert_qkv", lambda q, k, v: (q, k, v))
        object.__setattr__(attn, "forward_impl", lambda q, *a, **k: q)
        attn.sparse_attn_hooks = None
        meta = SimpleNamespace()
        out = attn.forward(None, torch.zeros(2, 8), meta,
                           all_reduce_params=None if params is None else AllReduceParams(enable_allreduce=params))
        assert out.shape == (2, 8)
        return calls

    def test_forward_refuses_disabled_allreduce(self, grouped):
        attn = self._attention(adp_mapping(2))
        with pytest.raises(RuntimeError, match="disabled the attention output all-reduce"):
            self._forward(attn, False)
        assert len(self._forward(attn, True)) == 1
        assert self._forward(attn, None) == [None]

    def test_forward_stock_allows_disabled_allreduce(self, clean_env):
        attn = self._attention(adp_mapping(2))
        calls = self._forward(attn, False)
        assert len(calls) == 1 and not calls[0].enable_allreduce

    def test_forward_without_init_is_stock(self, clean_env):
        """Stand-ins built without __init__ have no _adp_grouped: the guard reads it with getattr."""
        attn = self._attention(adp_mapping(2))
        del attn.__dict__["_adp_grouped"]
        assert len(self._forward(attn, False)) == 1


# ------------------------------------------------------------------------------------------- M1: leader's drafts
def _worker(group_mapping):
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    w = DFlashWorker.__new__(DFlashWorker)
    torch.nn.Module.__init__(w)
    w._adp_group_mapping = group_mapping
    return w


def _simulated_group_gather(per_rank_inputs, calls):
    """allgather over a group, simulated: rank i of the group contributed per_rank_inputs[i] (a list of tensors)."""

    def allgather(tensors, mapping, dim=0):
        calls.append((mapping.tp_size, list(mapping.tp_group)))
        assert dim == 0 and isinstance(tensors, list)
        return [torch.cat([per_rank_inputs[i][j] for i in range(mapping.tp_size)], dim=0)
                for j in range(len(tensors))]

    return allgather


class TestGroupLeaderCopy:

    def _group_mapping(self, rank):
        from tensorrt_llm._torch.models.modeling_musespark_open import adp_group_mapping

        return adp_group_mapping(adp_mapping(rank), T)

    @pytest.mark.parametrize("rank", [4, 5, 6, 7])
    def test_every_rank_gets_the_leaders_drafts(self, grouped, rank):
        import tensorrt_llm._torch.distributed.ops as ops

        gens, K, top_k = 3, 7, 4
        g = torch.Generator().manual_seed(0)
        per_rank = [[torch.randint(0, 1000, (gens, K), dtype=torch.int32, generator=g),
                     torch.rand(gens, K, top_k, generator=g),
                     torch.randint(0, 1000, (gens, K, top_k), generator=g)] for _ in range(T)]
        mine = per_rank[rank % T]
        calls = []
        with mock.patch.object(ops, "allgather", _simulated_group_gather(per_rank, calls)):
            out = _worker(self._group_mapping(rank))._group_leader_copy(*mine)
        assert calls == [(T, group_of(rank))]  # one gather over this rank's group
        for got, lead in zip(out, per_rank[0]):
            assert torch.equal(got, lead)

    def test_stock_is_identity_without_a_collective(self, clean_env):
        import tensorrt_llm._torch.distributed.ops as ops

        x = torch.arange(6, dtype=torch.int32).reshape(2, 3)
        with mock.patch.object(ops, "allgather", side_effect=AssertionError("no collective when stock")):
            (y,) = _worker(None)._group_leader_copy(x)
            # a stand-in built without __init__ (no attribute at all) is stock too
            from tensorrt_llm._torch.speculative.dflash import DFlashWorker
            bare = DFlashWorker.__new__(DFlashWorker)
            torch.nn.Module.__init__(bare)
            (z,) = bare._group_leader_copy(x)
        assert y is x and z is x

    def test_worker_builds_the_group_mapping(self, grouped):
        """DFlashWorker.__init__: the group mapping is the plain TP mapping over this rank's group (None when stock)."""
        from tensorrt_llm._torch.speculative import interface
        from tensorrt_llm._torch.speculative.dflash import DFlashWorker

        spec = mock.MagicMock(max_draft_len=7, attention_backend="AUTO")
        with mock.patch.object(interface.SpecWorkerBase, "__init__",
                               lambda self, *a, **k: torch.nn.Module.__init__(self)):
            w = DFlashWorker(spec, adp_mapping(6))
            assert w._adp_group_mapping.tp_size == T
            assert list(w._adp_group_mapping.tp_group) == group_of(6)
            assert w._adp_group_mapping.tp_rank == 6 % T
            os.environ.pop(adp_groups.ENV)
            assert DFlashWorker(spec, adp_mapping(6))._adp_group_mapping is None
            assert DFlashWorker(spec, Mapping(world_size=4, tp_size=4, rank=1))._adp_group_mapping is None

    def test_forward_wiring(self):
        """The worker takes the leader's copy at the three places a group could diverge: the argmax drafts, the
        DFlash 2 sampled path (tokens + proposal + candidate ids, before draft_probs is written) and the accepted
        tokens (in place)."""
        import inspect

        from tensorrt_llm._torch.speculative.dflash import DFlashWorker

        src = inspect.getsource(DFlashWorker)
        assert "(gen_draft_tokens,) = self._group_leader_copy(gen_draft_tokens)" in src
        assert "tokens, proposal, candidate_ids = self._group_leader_copy(tokens, proposal, candidate_ids)" in src
        assert "accepted_tokens.copy_(lead_tokens)" in src and "num_accepted_tokens.copy_(lead_counts)" in src
        block = inspect.getsource(DFlashWorker._sample_dflash2_block)
        assert block.index("_group_leader_copy") < block.index("draft_probs[slots")


# ---------------------------------------------------------------------------------- M2: refuse unsupported features
class TestUnsupportedWithGroups:

    def test_reasons(self):
        assert adp_groups.unsupported_with_groups() is None
        assert "connector" in adp_groups.unsupported_with_groups(kv_connector=True)
        assert "transceiver" in adp_groups.unsupported_with_groups(kv_transceiver=True)
        both = adp_groups.unsupported_with_groups(kv_connector=True, kv_transceiver=True)
        assert "connector" in both and "transceiver" in both

    def _executor(self, **kwargs):
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

        dist = SimpleNamespace(rank=1, mapping=adp_mapping(1), tp_size=WORLD, tp_rank=1)
        engine = mock.MagicMock(enable_attention_dp=True)
        with mock.patch("torch.cuda.current_device", return_value=0), \
                mock.patch("torch.cuda.Stream", mock.MagicMock()):
            return PyExecutor(mock.MagicMock(), mock.MagicMock(), engine, mock.MagicMock(), dist, 16,
                              start_worker=False, **kwargs)

    @pytest.mark.parametrize("kw,match", [({"kv_connector_manager": object()}, "connector"),
                                          ({"kv_cache_transceiver": object()}, "transceiver")])
    def test_executor_refuses_in_group_mode(self, grouped, kw, match):
        with pytest.raises(ValueError, match=match):
            self._executor(**kw)
