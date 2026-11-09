# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The weights this target expects: the Muse Spark Open NVFP4 checkpoint as the built-in hybrid model loads it.

The module tree is the built-in model's on the attention-DP mapping, so the built-in loader maps every tensor: the
attention shards of the rank's group (H0: TP4 heads, KV heads split over the group), the experts split over every
rank by expert parallelism, the replicated pool / unpool, embedding and head. S0 serves no lever that changes a weight
after the load (no expert, embedding or drafter lever). The drafter's weights come from the ``speculative_model``
checkpoint through the built-in draft loader.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from tensorrt_llm._torch.models.modeling_musespark_open_omni import (
    MuseSparkOpenOmniForConditionalGeneration,
)


def load(model: Any, weights: Any, weight_mapper: Optional[Any] = None) -> Dict[str, int]:
    """Load the checkpoint ``weights`` into ``model`` with the built-in loader; returns its key-accounting summary."""
    return MuseSparkOpenOmniForConditionalGeneration.load_weights(model, weights, weight_mapper)
