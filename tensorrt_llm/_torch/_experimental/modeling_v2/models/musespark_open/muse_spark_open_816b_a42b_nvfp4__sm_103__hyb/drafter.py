# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""E2 (H3 design S1a, first pieces): the built-in DFlash drafter under attention-DP groups, cut toward TEP4's.

Under groups the built-in drafter (a ``Qwen3`` backbone in ``DFlashForCausalLM``) runs its attention tensor-parallel
over the group (H0 sub-mapping; review B1 all-reduces its ``o_proj`` over the group), but every rank of a group runs
the whole MLP on every row of the group: ``Qwen3DecoderLayer`` builds ``GatedMLP(overridden_tp_size=1)`` under
attention DP. On the MSO DFlash 2 drafter (5 layers, hidden 8192, intermediate 28672, BF16) that is 7 GB of weights
read per step by every rank -- the largest item of the profile's "drafter under groups" bucket.

Two default-off items of this target (``switches``):

* ``HYB_DRAFTER_TP`` (``TRTLLM_MSO_ENABLE_HYB_DRAFTER_TP=1``): every drafter layer's MLP is rebuilt, before its
  weights are created and loaded, as a TP4 ``GatedMLP`` over the rank's attention group (gate/up column-sharded,
  down row-sharded, all-reduced over the group on the drafter ``o_proj``'s own ``AllReduce``: same group, same
  strategy). This is the TEP4 drafter's MLP layout. Numerics: reduction order (the down projection's K is split over
  the group and summed by the all-reduce), as TEP4's drafter. The drafts only steer acceptance; the group still
  verifies the leader's drafts (review M1), so the group stays consistent.
* ``HYB_DRAFTER_CONV`` (``TRTLLM_MSO_ENABLE_HYB_DRAFTER_CONV=1``): the DFlash 2 block convolutions on the TEP
  target's fused kernel (``drafter_block_conv``: ``FusedDFlash2BlockConv``, bitwise the built-in
  ``dflash2_grouped_conv``), installed after the drafter loads. Replaces the built-in's eager elementwise chain.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Optional

TAG = "[musespark_open hyb]"


def group_tp_mapping(world: Any, attn_tp: int):
    """The plain TP mapping over the rank's attention group (as ``Attention`` builds its ``mapping_o``)."""
    from tensorrt_llm.mapping import Mapping

    world_size = int(world.world_size)
    return Mapping(
        world_size=world_size,
        rank=int(world.rank),
        gpus_per_node=int(world.gpus_per_node),
        tp_size=attn_tp,
        pp_size=world_size // attn_tp,
    )


def _layers(draft_model: Any):
    model = getattr(draft_model, "model", None)
    return list(getattr(model, "layers", None) or ())


def mlp_tp_unsupported_reason(draft_model: Any, attn_tp: int) -> Optional[str]:
    """Why the drafter's MLPs cannot be rebuilt TP over the group, or None.

    Structural only (identical on every rank): a drafter whose layers each carry a replicated ``GatedMLP`` (TP 1)
    and a grouped attention whose ``o_proj`` all-reduces over a TP group of ``attn_tp`` ranks.
    """
    from tensorrt_llm._torch.modules.gated_mlp import GatedMLP

    if draft_model is None:
        return "no drafter"
    if attn_tp < 2:
        return f"attention TP per group is {attn_tp}"
    if getattr(draft_model, "model_config", None) is None:
        return f"the drafter ({type(draft_model).__name__}) has no model_config"
    layers = _layers(draft_model)
    if not layers:
        return f"the drafter ({type(draft_model).__name__}) has no backbone layers"
    for index, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if type(mlp) is not GatedMLP:
            return f"drafter layer {index}: mlp is {type(mlp).__name__}, not the built-in GatedMLP"
        if getattr(mlp, "split_gate_up", False) or getattr(mlp, "activation", None) is None:
            return f"drafter layer {index}: the MLP splits gate/up or has no activation"
        tp = int(getattr(mlp.down_proj, "tp_size", 0))
        if tp != 1:
            return f"drafter layer {index}: the MLP already runs TP {tp}"
        if mlp.intermediate_size % attn_tp:
            return f"drafter layer {index}: intermediate size {mlp.intermediate_size} is not a multiple of {attn_tp}"
        o_proj = getattr(getattr(layer, "self_attn", None), "o_proj", None)
        reduce = getattr(o_proj, "all_reduce", None)
        if reduce is None or int(getattr(o_proj, "tp_size", 0)) != attn_tp:
            return f"drafter layer {index}: the attention o_proj does not all-reduce over a TP{attn_tp} group"
    return None


def install_mlp_tp(draft_model: Any, world: Any, attn_tp: int, factory: Optional[Callable[..., Any]] = None) -> int:
    """Rebuild every drafter layer's MLP TP over the attention group; return how many.

    Must run before the drafter's weights are created and loaded (the shell calls it right after the built-in model
    is built): the new ``GatedMLP`` takes its rank's shard at load like any TP module. ``factory`` (tests) stands in
    for ``GatedMLP``.

    Raises:
        ValueError: when the drafter is not one this install takes (``mlp_tp_unsupported_reason``), or the group the
            new MLP would reduce over is not the ``o_proj``'s.
    """
    why = mlp_tp_unsupported_reason(draft_model, attn_tp)
    if why is not None:
        raise ValueError(f"{TAG} HYB_DRAFTER_TP: {why}")
    if factory is None:
        from tensorrt_llm._torch.modules.gated_mlp import GatedMLP as factory  # noqa: N813
    mapping = group_tp_mapping(world, attn_tp)
    config = dataclasses.replace(draft_model.model_config, mapping=mapping)
    # ModelConfig.extra_attrs is init=False: dataclasses.replace() does not carry the shared registries.
    config.extra_attrs = draft_model.model_config.extra_attrs
    installed = 0
    for layer in _layers(draft_model):
        old = layer.mlp
        o_proj = layer.self_attn.o_proj
        if list(o_proj.mapping.tp_group) != list(mapping.tp_group):
            raise ValueError(
                f"{TAG} HYB_DRAFTER_TP: the drafter o_proj reduces over {list(o_proj.mapping.tp_group)}, the group "
                f"mapping is {list(mapping.tp_group)}"
            )
        new = factory(
            hidden_size=old.hidden_size,
            intermediate_size=old.intermediate_size,
            bias=getattr(old.gate_up_proj, "bias", None) is not None,
            activation=old.activation,
            dtype=old.gate_up_proj.dtype,
            config=config,
            layer_idx=old.layer_idx,
            # No AllReduce of its own (a non-NCCL config strategy would allocate a workspace): the down projection
            # reduces on the drafter o_proj's -- same group and strategy, its MNNVL workspace shared per mapping.
            reduce_output=False,
        )
        new.down_proj.all_reduce = o_proj.all_reduce
        new.down_proj.reduce_output = True
        layer.mlp = new
        # The stock decoder-layer forward (not the block decode) must reduce the MLP now.
        if hasattr(layer, "disable_mlp_allreduce"):
            layer.disable_mlp_allreduce = False
        installed += 1
    return installed


def install_block_conv(draft_model: Any) -> int:
    """``drafter_block_conv`` (the TEP target's install) on the loaded drafter; return how many convolutions.

    Idempotent. A drafter without DFlash 2 block convolutions has none (0).
    """
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.kernels.drafter_block_decode import (  # noqa: E501
        block_decode as _draft,
    )

    if draft_model is None:
        return 0
    return _draft.install_fused_block_conv(draft_model)
