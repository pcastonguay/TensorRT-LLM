# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The weights this target expects: the Muse Spark Open NVFP4 checkpoint as the built-in hybrid model loads it.

The module tree is the built-in model's on the attention-DP mapping, so the built-in loader maps every tensor: the
attention shards of the rank's group (H0: TP4 heads, KV heads split over the group), the experts split over every
rank by expert parallelism, the replicated pool / unpool, embedding and head. S0 serves no lever that changes a weight
after the load (no expert, embedding or drafter lever). The drafter's weights come from the ``speculative_model``
checkpoint through the built-in draft loader.

hyb-skew: ``TRTLLM_MSO_ENABLE_HYB_EXPERT_PLACEMENT=1`` (+ ``TRTLLM_MSO_HYB_EXPERT_PLACEMENT_FILE``, default off): the
same built-in loader runs over ``expert_placement.PlacedWeights``, so each placed MoE layer's experts are relabelled by
the placement file (router rows, expert bias and every per-expert tensor permuted together; reduction-order class).
Off, ``load`` is exactly the built-in load.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from tensorrt_llm._torch.models.modeling_musespark_open_omni import (
    MuseSparkOpenOmniForConditionalGeneration,
)

from . import switches as _switches


def load(
    model: Any,
    weights: Any,
    weight_mapper: Optional[Any] = None,
    placement_file: Optional[str] = None,
) -> Dict[str, int]:
    """Load the checkpoint ``weights`` into ``model`` with the built-in loader; returns its key-accounting summary.

    ``placement_file`` (default: ``switches.expert_placement_file()``, None when the switch is off) relabels the
    experts by that placement.

    Raises:
        ValueError: when a placement is asked for and cannot apply (``expert_placement.apply``).
    """
    if placement_file is None:
        placement_file = _switches.expert_placement_file()
    if placement_file is None:
        return MuseSparkOpenOmniForConditionalGeneration.load_weights(model, weights, weight_mapper)

    from tensorrt_llm.logger import logger

    from . import expert_placement as _placement

    placement = _placement.read_placement(placement_file)
    config = getattr(getattr(model, "llm", model), "config", None) or model.config
    text_config = getattr(config, "text_config", config)
    num_experts = int(getattr(text_config, "num_experts"))
    hidden_size = int(getattr(text_config, "hidden_size"))
    placed = _placement.apply(model, weights, placement, num_experts, hidden_size)
    summary = MuseSparkOpenOmniForConditionalGeneration.load_weights(model, placed, weight_mapper)
    layers = sorted({int(k.split(".")[2]) for k in placed.served})
    missing = sorted(set(placement.new_to_old) - set(layers))
    if missing:
        raise RuntimeError(
            f"{_placement.TAG}: the loader never read the expert tensors of placed layers {missing[:8]}; "
            f"{_placement.DISABLE_HINT}"
        )
    model._mso_hyb_placement = placement
    logger.info(
        f"{_placement.TAG} {placement.path} (sha256 {placement.sha256[:16]}, EP{placement.ep_size}): relabelled "
        f"{len(layers)} MoE layers ({layers[0]}..{layers[-1]}), {len(placed.served)} expert tensors permuted"
    )
    return summary
