# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""E2 (drafter under groups): the hybrid's drafter MLP TP over the group and the fused block convolution, on CPU.

* ``HYB_DRAFTER_TP``: every drafter layer's replicated ``GatedMLP`` is rebuilt TP4 over the rank's group (real
  ``GatedMLP`` / ``Linear`` modules, weights created and loaded per rank): each rank holds its gate / up rows and down
  columns, and the four ranks' partial outputs sum to the replicated MLP's output; the down projection reduces on the
  ``o_proj``'s ``AllReduce``; refusals for every structural precondition.
* ``HYB_DRAFTER_CONV``: the install re-classes the built-in ``DFlash2BlockConv`` modules (the kernel's bitwise
  equality is the TEP target's device test); the shell installs it once, only after the drafter's DFlash 2 modules
  exist, and only when switched on.
* Both switches are hybrid items, default off.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    drafter as hyb_drafter,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    modeling as hyb,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    switches as hyb_switches,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep import (  # noqa: E501
    modeling as tep,
)
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_dflash import DFlash2BlockConv
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

T = 4
WORLD = 8
HIDDEN = 64
INTER = 256
LAYERS = 2


def adp_world(rank):
    return Mapping(world_size=WORLD, rank=rank, gpus_per_node=4, tp_size=WORLD, enable_attention_dp=True)


def replicated_mlp(config, layer_idx):
    """The built-in drafter layer's MLP under attention DP (``Qwen3DecoderLayer``: ``overridden_tp_size=1``)."""
    return GatedMLP(
        hidden_size=HIDDEN,
        intermediate_size=INTER,
        bias=False,
        dtype=torch.float32,
        overridden_tp_size=1,
        config=config,
        layer_idx=layer_idx,
    )


def fake_drafter(rank, o_tp=T):
    world = adp_world(rank)
    config = ModelConfig(mapping=world, skip_create_weights_in_init=True)
    o_mapping = hyb_drafter.group_tp_mapping(world, o_tp) if o_tp > 1 else world
    layers = []
    for index in range(LAYERS):
        o_proj = SimpleNamespace(all_reduce=object(), tp_size=o_tp, mapping=o_mapping)
        layers.append(
            SimpleNamespace(
                mlp=replicated_mlp(config, index),
                self_attn=SimpleNamespace(o_proj=o_proj),
                disable_mlp_allreduce=True,
            )
        )
    return SimpleNamespace(model_config=config, model=SimpleNamespace(layers=layers)), world


def full_weights(layer_idx):
    g = torch.Generator().manual_seed(1234 + layer_idx)
    gate = torch.randn(INTER, HIDDEN, generator=g)
    up = torch.randn(INTER, HIDDEN, generator=g)
    down = torch.randn(HIDDEN, INTER, generator=g)
    return gate, up, down


def reference(x, gate, up, down):
    return (F.silu(x @ gate.T) * (x @ up.T)) @ down.T


def test_switches_are_items_default_off():
    assert {hyb_switches.HYB_DRAFTER_TP, hyb_switches.HYB_DRAFTER_CONV} <= hyb_switches.ITEMS
    enabled, disabled, malformed = hyb_switches.scan({})
    assert not enabled and not disabled and not malformed
    enabled, _, _ = hyb_switches.scan(
        {"TRTLLM_MSO_ENABLE_HYB_DRAFTER_TP": "1", "TRTLLM_MSO_ENABLE_HYB_DRAFTER_CONV": "on"}
    )
    assert enabled == {"HYB_DRAFTER_TP", "HYB_DRAFTER_CONV"}
    assert hyb_switches.unknown_items({"TRTLLM_MSO_ENABLE_HYB_DRAFTER_TP": "1"}) == ()


def test_group_tp_mapping_is_the_attention_group():
    for rank in range(WORLD):
        m = hyb_drafter.group_tp_mapping(adp_world(rank), T)
        assert m.tp_size == T and not m.enable_attention_dp
        assert list(m.tp_group) == list(range(rank // T * T, rank // T * T + T))
        assert m.tp_rank == rank % T


def test_install_shards_and_partials_sum_to_replicated():
    x = torch.randn(16, HIDDEN, generator=torch.Generator().manual_seed(7))
    partial_sums = [torch.zeros(16, HIDDEN, dtype=torch.float32) for _ in range(LAYERS)]
    for rank in range(T):  # group 0
        draft, world = fake_drafter(rank)
        o_reduces = [layer.self_attn.o_proj.all_reduce for layer in draft.model.layers]
        assert hyb_drafter.install_mlp_tp(draft, world, T) == LAYERS
        for index, layer in enumerate(draft.model.layers):
            mlp = layer.mlp
            assert type(mlp) is GatedMLP
            assert mlp.gate_up_proj.tp_size == T and mlp.down_proj.tp_size == T
            assert mlp.gate_up_proj.tp_rank == rank and mlp.down_proj.tp_rank == rank
            assert mlp.gate_up_proj.out_features == 2 * INTER // T
            assert mlp.down_proj.in_features == INTER // T
            assert mlp.down_proj.all_reduce is o_reduces[index]
            assert mlp.down_proj.reduce_output
            assert layer.disable_mlp_allreduce is False
            gate, up, down = full_weights(index)
            # The slices the loader takes for this rank (``load_weights_fused_gate_up_helper`` / the ROW load; the
            # CPU harness has no device to copy them to).
            cpu = torch.device("cpu")
            w = torch.cat(
                [
                    mlp.gate_up_proj.load_shard({"weight": gate}, "weight", device=cpu, name="gate"),
                    mlp.gate_up_proj.load_shard({"weight": up}, "weight", device=cpu, name="up"),
                ]
            )
            d = mlp.down_proj.load_shard({"weight": down}, "weight", device=cpu)
            n = INTER // T
            assert tuple(w.shape) == (2 * n, HIDDEN) and tuple(d.shape) == (HIDDEN, n)
            assert torch.equal(w[:n], gate[rank * n : (rank + 1) * n])
            assert torch.equal(w[n:], up[rank * n : (rank + 1) * n])
            assert torch.equal(d, down[:, rank * n : (rank + 1) * n])
            partial_sums[index] += (F.silu(x @ w[:n].T) * (x @ w[n:].T)) @ d.T
    for index in range(LAYERS):
        gate, up, down = full_weights(index)
        torch.testing.assert_close(partial_sums[index], reference(x, gate, up, down), rtol=1e-4, atol=1e-3)


def test_factory_receives_the_old_mlp_geometry():
    draft, world = fake_drafter(5)
    calls = []

    def factory(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(down_proj=SimpleNamespace(all_reduce=None))

    assert hyb_drafter.install_mlp_tp(draft, world, T, factory=factory) == LAYERS
    assert [c["layer_idx"] for c in calls] == list(range(LAYERS))
    for c in calls:
        assert (c["hidden_size"], c["intermediate_size"], c["bias"], c["dtype"]) == (
            HIDDEN, INTER, False, torch.float32
        )
        assert c["activation"] is F.silu
        assert c["reduce_output"] is False  # no AllReduce of its own: it takes the o_proj's
        assert c["config"].mapping.tp_size == T and list(c["config"].mapping.tp_group) == [4, 5, 6, 7]
        assert c["config"].extra_attrs is draft.model_config.extra_attrs


@pytest.mark.parametrize(
    "case,needle",
    [
        ("none", "no drafter"),
        ("tp1", "attention TP per group is 1"),
        ("no_layers", "no backbone layers"),
        ("not_gated", "not the built-in GatedMLP"),
        ("already_tp", "already runs TP"),
        ("o_proj_tp1", "does not all-reduce over a TP4 group"),
        ("o_proj_none", "does not all-reduce over a TP4 group"),
    ],
)
def test_refusals(case, needle):
    draft, world = fake_drafter(0)
    attn_tp = T
    if case == "none":
        draft = None
    elif case == "tp1":
        attn_tp = 1
    elif case == "no_layers":
        draft.model.layers = []
    elif case == "not_gated":
        draft.model.layers[1].mlp = torch.nn.Identity()
    elif case == "already_tp":
        draft.model.layers[0].mlp.down_proj.tp_size = T
    elif case == "o_proj_tp1":
        draft.model.layers[0].self_attn.o_proj.tp_size = 1
    elif case == "o_proj_none":
        draft.model.layers[1].self_attn.o_proj.all_reduce = None
    assert needle in hyb_drafter.mlp_tp_unsupported_reason(draft, attn_tp)
    with pytest.raises(ValueError, match="HYB_DRAFTER_TP"):
        hyb_drafter.install_mlp_tp(draft, world, attn_tp, factory=lambda **_: None)


def test_install_refuses_an_o_proj_on_another_group():
    draft, world = fake_drafter(0)
    draft.model.layers[0].self_attn.o_proj.mapping = hyb_drafter.group_tp_mapping(adp_world(4), T)
    with pytest.raises(ValueError, match="reduces over"):
        hyb_drafter.install_mlp_tp(draft, world, T, factory=lambda **_: None)


def block_conv():
    taps, group = 2, 16
    return DFlash2BlockConv(
        torch.zeros(2, taps, HIDDEN),
        torch.zeros(2 * taps * HIDDEN // group, HIDDEN),
        taps,
        group,
        HIDDEN,
    )


def test_block_conv_install_reclasses_and_is_idempotent():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.kernels.drafter_block_decode import (  # noqa: E501
        block_decode,
    )

    draft = SimpleNamespace(attention_convs=[block_conv(), block_conv()], mlp_convs=[block_conv()])
    assert hyb_drafter.install_block_conv(draft) == 3
    assert all(
        type(c) is block_decode.FusedDFlash2BlockConv for c in draft.attention_convs + draft.mlp_convs
    )
    assert hyb_drafter.install_block_conv(draft) == 3
    assert hyb_drafter.install_block_conv(None) == 0


def _shell(draft_model):
    """A hybrid shell object without its construction (no model is built; the metaclass post-init is skipped)."""
    cls = hyb.ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Hyb
    shell = cls.__new__(cls)
    torch.nn.Module.__init__(shell)
    shell.__dict__["llm"] = SimpleNamespace(draft_model=draft_model)
    return shell


@pytest.mark.parametrize("on", [False, True])
def test_shell_installs_conv_once_after_load(on):
    draft = SimpleNamespace(attention_convs=None, mlp_convs=None)
    shell = _shell(draft)
    flags = {hyb_switches.HYB_DRAFTER_CONV: on}
    with mock.patch.object(
        tep.ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep, "_install_draft_features", lambda self: None
    ), mock.patch.object(hyb._switches, "enabled", lambda item: flags.get(item, False)), mock.patch.object(
        hyb._drafter, "install_block_conv", wraps=hyb_drafter.install_block_conv
    ) as install:
        shell._install_draft_features()  # before the drafter loads: no DFlash 2 modules yet
        assert install.call_count == 0
        draft.attention_convs = [block_conv()]
        draft.mlp_convs = [block_conv()]
        shell._install_draft_features()
        shell._install_draft_features()  # the other load hooks: no second install
        assert install.call_count == (1 if on else 0)
    assert (type(draft.attention_convs[0]) is DFlash2BlockConv) is (not on)
