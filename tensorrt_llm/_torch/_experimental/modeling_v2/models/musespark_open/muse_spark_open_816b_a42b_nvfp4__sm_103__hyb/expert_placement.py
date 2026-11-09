# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static EP placement for the hybrid target (``TRTLLM_MSO_ENABLE_HYB_EXPERT_PLACEMENT=1`` + the placement file in
``TRTLLM_MSO_HYB_EXPERT_PLACEMENT_FILE``; hyb-skew).

Port of the DEP target's ``expert_placement.py`` (itself a port of a DEP8
``static_expert_placement``), unchanged but for the tag, the switch names and the default file (none: the hybrid
ships no placement, the file is required). Purpose here: cut the EP16 lockstep skew inside ``moeA2ACombineKernel``
(the wait above the min-over-ranks floor; +1.32 ms at 2 users/GPU) by giving every EP rank an even expected
expert load.

A placement relabels each listed layer's experts: new expert id ``j`` is checkpoint expert ``new_to_old[j]``, where
rank ``r`` owns new ids ``[r E / ep, (r + 1) E / ep)`` (the built-in contiguous split, unchanged) and gets the
checkpoint experts the file assigns it, in ascending checkpoint order. No replicas.

The built-in loader runs unchanged over ``PlacedWeights``, a view of the checkpoint mapping that serves each listed
layer's expert-indexed tensors with the expert axis permuted (``PlacedTensor``): ``feed_forward.router.weight``
(expert axis 0 or 1, whichever export), ``feed_forward.expert_bias`` and every ``feed_forward.experts.*`` stacked
tensor (weights, block scales, global scales, input scales). The loader's ``_slice_experts(start, end)`` then reads
the checkpoint rows ``new_to_old[start:end]`` (as contiguous runs of lazy slices), its ``_materialize`` the whole
permuted tensor; nothing else changes.

Exactness: routing is a function of (router row, bias) per expert, and every per-expert tensor moves with its id, so
the routed set, the routing weights and every expert's output are the same numbers under new labels (exact ties in
the selection key break by lowest id, so an exact tie may pick the other expert). What changes is the order of sums:
the per-rank finalize adds a token's local slots and the combine adds the ranks' partials, and which slots share a
rank is the placement; and above 128 rows the routing's TORCH_ORDER slot order follows the expert id. So:
**reduction-order class** (GSM8K + natural-AL gate before adoption).

Refusals (fail-closed, raised at load): the MoE's EP size is not the file's, an EPLB load balancer or slot count other
than the expert count, non-contiguous initial expert ownership, a file of another format / expert count, a layer
without an owner per expert or with unequal ranks.

This module is torch-free except ``PlacedTensor`` reads (torch is imported there).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

TAG = "[musespark_open hyb] expert_placement"
FORMAT = "dep8_eplb/v1"
#: The hybrid ships no placement: the file is required (``FILE_ENV``).
DEFAULT_FILE = None
SWITCH = "TRTLLM_MSO_ENABLE_HYB_EXPERT_PLACEMENT"
FILE_ENV = "TRTLLM_MSO_HYB_EXPERT_PLACEMENT_FILE"
DISABLE_HINT = f"unset {SWITCH} to keep the contiguous expert ownership"
#: The per-layer checkpoint keys whose expert axis a placement permutes (``{p}`` = ``model.layers.<i>.feed_forward``).
EXPERT_KEYS = (
    "{p}.router.weight",
    "{p}.expert_bias",
    "{p}.experts.w13_weight",
    "{p}.experts.w2_weight",
    "{p}.experts.w13_weight_scale",
    "{p}.experts.w2_weight_scale",
    "{p}.experts.w13_weight_scale_2",
    "{p}.experts.w2_weight_scale_2",
    "{p}.experts.w13_input_scale",
    "{p}.experts.w2_input_scale",
)
_KEY = re.compile(
    r"^model\.layers\.(\d+)\.feed_forward\.(router\.weight|expert_bias|experts\.\w+)$"
)


@dataclass(frozen=True)
class Placement:
    """A static expert placement: per layer, ``new_to_old[layer][j]`` is the checkpoint expert new id ``j`` is."""

    path: str
    sha256: str
    ep_size: int
    num_experts: int
    new_to_old: Dict[int, Tuple[int, ...]]

    @property
    def per_rank(self) -> int:
        return self.num_experts // self.ep_size

    def rank_experts(self, layer: int, rank: int) -> Tuple[int, ...]:
        """The checkpoint experts EP rank ``rank`` holds on ``layer`` (ascending)."""
        n = self.per_rank
        return self.new_to_old[layer][rank * n : (rank + 1) * n]


def owners_to_new_to_old(owner: Sequence[int], ep_size: int) -> Tuple[int, ...]:
    """``new_to_old`` of one layer from its owner list (rank r's experts in ascending checkpoint order, rank by
    rank)."""
    return tuple(e for r in range(ep_size) for e in range(len(owner)) if owner[e] == r)


def read_placement(path: Optional[Path] = None) -> Placement:
    """Read and check a placement file (required: the hybrid has no default).

    Raises:
        ValueError: for another format, an expert count that does not split over the ranks, a layer without an owner
            rank per expert, or a layer whose ranks own unequal counts.
    """
    if not path:
        raise ValueError(f"{TAG}: {SWITCH}=1 needs a placement file in {FILE_ENV}")
    path = Path(path)
    raw = path.read_bytes()
    doc = json.loads(raw)
    if doc.get("format") != FORMAT:
        raise ValueError(f"{TAG} placement {path}: format {doc.get('format')!r}, want {FORMAT!r}")
    num_experts, ep_size = int(doc["num_experts"]), int(doc["ep_size"])
    if ep_size < 2 or num_experts % ep_size:
        raise ValueError(
            f"{TAG} placement {path}: {num_experts} experts do not split over {ep_size} ranks"
        )
    per_rank = num_experts // ep_size
    new_to_old = {}
    for key, owner in doc["layers"].items():
        owner = [int(r) for r in owner]
        if len(owner) != num_experts or any(not 0 <= r < ep_size for r in owner):
            raise ValueError(
                f"{TAG} placement {path}: layer {key}: need {num_experts} owner ranks in [0, {ep_size})"
            )
        counts = [owner.count(r) for r in range(ep_size)]
        if any(c != per_rank for c in counts):
            raise ValueError(
                f"{TAG} placement {path}: layer {key}: every rank must own {per_rank} experts, got {counts}"
            )
        new_to_old[int(key)] = owners_to_new_to_old(owner, ep_size)
    return Placement(
        path=str(path),
        sha256=hashlib.sha256(raw).hexdigest(),
        ep_size=ep_size,
        num_experts=num_experts,
        new_to_old=new_to_old,
    )


def _attr(experts: Any, name: str, default=None):
    value = getattr(experts, name, None)
    if value is None:
        value = getattr(getattr(experts, "backend", None), name, None)
    return default if value is None else value


def refusal(experts: Any, num_experts: int, placement: Placement) -> Optional[str]:
    """Why ``placement`` cannot relabel an MoE layer whose experts module is ``experts``, or None: its experts must be
    expert-parallel over the file's EP size, with no load balancer, one slot per expert and the default contiguous
    ownership (the facts the relabelling is exact under)."""
    reasons = []
    ep_size = int(_attr(experts, "ep_size", 1))
    if ep_size != placement.ep_size:
        reasons.append(f"moe ep_size {ep_size} != placement ep_size {placement.ep_size}")
    if num_experts != placement.num_experts:
        reasons.append(f"num_experts {num_experts} != {placement.num_experts}")
    if _attr(experts, "layer_load_balancer") is not None:
        reasons.append("an MoE load balancer is configured")
    if int(_attr(experts, "num_slots", num_experts)) != num_experts:
        reasons.append("num_slots != num_experts")
    ids = list(_attr(experts, "initial_local_expert_ids", None) or [])
    if (
        not ids
        or ids != list(range(ids[0], ids[0] + len(ids)))
        or len(ids) != num_experts // max(ep_size, 1)
    ):
        reasons.append(
            f"expert ownership is not a contiguous range of {num_experts // max(ep_size, 1)} ({ids[:4]}..)"
        )
    return "; ".join(reasons) or None


def layer_refusals(layers: Sequence[Any], num_experts: int, placement: Placement) -> List[str]:
    """Per listed layer (``layers[i].feed_forward.experts``), why it cannot be relabelled; empty when every listed
    layer can. A placement listing a layer the model does not have is refused too."""
    out = []
    for idx in sorted(placement.new_to_old):
        if idx >= len(layers):
            out.append(f"layer {idx}: the model has {len(layers)} layers")
            continue
        experts = getattr(getattr(layers[idx], "feed_forward", None), "experts", None)
        why = "no MoE experts" if experts is None else refusal(experts, num_experts, placement)
        if why is not None:
            out.append(f"layer {idx}: {why}")
    return out


class PlacedTensor:
    """A stacked expert tensor of one layer with its expert axis permuted: row ``j`` is checkpoint row
    ``new_to_old[j]``. ``base`` is a lazy safetensors slice (``get_shape``, slicing reads) or a tensor.

    ``view[a:b]`` (expert axis 0) reads only the rows ``new_to_old[a:b]``, one base slice per contiguous run;
    ``view[:]``
    (and any other index, applied after) materializes the whole permuted tensor. ``get_shape`` makes the built-in
    ``_materialize`` take the ``[:]`` path."""

    def __init__(self, base: Any, new_to_old: Sequence[int], axis: int = 0):
        self.base = base
        self.new_to_old = tuple(int(e) for e in new_to_old)
        self.axis = axis

    def get_shape(self) -> List[int]:
        base = self.base
        shape = base.get_shape() if hasattr(base, "get_shape") else base.shape
        return list(shape)

    @property
    def shape(self):
        return tuple(self.get_shape())

    def _rows(self, ids: Sequence[int]):
        import torch

        if self.axis != 0:
            full = self.base[:] if hasattr(self.base, "get_shape") else self.base
            index = torch.tensor(list(ids), dtype=torch.long, device=full.device)
            return full.index_select(self.axis, index)
        parts, i = [], 0
        while i < len(ids):
            j = i + 1
            while j < len(ids) and ids[j] == ids[j - 1] + 1:
                j += 1
            parts.append(self.base[ids[i] : ids[j - 1] + 1])
            i = j
        if not parts:
            return self.base[0:0]
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def __getitem__(self, index):
        n = len(self.new_to_old)
        if isinstance(index, slice) and index.step in (None, 1):
            start, stop, _ = index.indices(n)
            if self.axis == 0 or (start, stop) == (0, n):
                ids = self.new_to_old[start:stop] if self.axis == 0 else self.new_to_old
                return self._rows(ids)
        full = self._rows(self.new_to_old)
        return full[index]


class PlacedWeights:
    """The checkpoint mapping with each placed layer's expert-indexed tensors served as ``PlacedTensor`` views (keys,
    membership, writes, deletes and every other attribute are the wrapped mapping's, so the built-in loader's in-place
    open-format rename and its consumption marks act on it)."""

    def __init__(self, weights: Any, placement: Placement, num_experts: int, hidden_size: int):
        if num_experts == hidden_size:
            raise ValueError(
                f"{TAG} placement: cannot tell the router's expert axis when experts == hidden size"
            )
        self._weights = weights
        self._placement = placement
        self._num_experts = num_experts
        self.served: Dict[str, int] = {}

    def _view(self, key: str, value: Any) -> Any:
        match = _KEY.match(key)
        if match is None:
            return value
        layer = int(match.group(1))
        new_to_old = self._placement.new_to_old.get(layer)
        if new_to_old is None:
            return value
        shape = list(value.get_shape() if hasattr(value, "get_shape") else value.shape)
        axis = 0
        if match.group(2) == "router.weight":
            if len(shape) != 2 or self._num_experts not in shape:
                raise ValueError(
                    f"{TAG} placement: {key} shape {shape} has no expert axis of {self._num_experts}"
                )
            axis = shape.index(self._num_experts)
        elif not shape or shape[0] != self._num_experts:
            raise ValueError(
                f"{TAG} placement: {key} shape {shape}: expert axis 0 is not {self._num_experts}"
            )
        self.served[key] = self.served.get(key, 0) + 1
        return PlacedTensor(value, new_to_old, axis)

    def __getitem__(self, key: str) -> Any:
        return self._view(key, self._weights[key])

    def get(self, key: str, default: Any = None) -> Any:
        if key not in self._weights:
            return default
        return self[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._weights[key] = value

    def __delitem__(self, key: str) -> None:
        del self._weights[key]

    def __contains__(self, key: object) -> bool:
        return key in self._weights

    def __len__(self) -> int:
        return len(self._weights)

    def __iter__(self) -> Iterator[str]:
        return iter(self._weights)

    def keys(self):
        return self._weights.keys()

    def items(self):
        return [(k, self[k]) for k in list(self._weights.keys())]

    def values(self):
        return [v for _, v in self.items()]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._weights, name)


def text_layers(model: Any) -> Sequence[Any]:
    """The decoder layers of the omni shell (``model.llm.model.layers``) or of a text model."""
    llm = getattr(model, "llm", model)
    inner = getattr(llm, "model", llm)
    return list(getattr(inner, "layers", []))


def apply(
    model: Any, weights: Any, placement: Placement, num_experts: int, hidden_size: int
) -> PlacedWeights:
    """Check every listed layer of ``model`` against ``placement`` and return the placed view of ``weights``.

    Raises:
        ValueError: on any layer refusal (``layer_refusals``), naming ``SWITCH``.
    """
    bad = layer_refusals(text_layers(model), num_experts, placement)
    if bad:
        raise ValueError(
            f"{TAG} expert placement {Path(placement.path).name} cannot apply: {' | '.join(bad[:4])}"
            f"{f' (+{len(bad) - 4} more)' if len(bad) > 4 else ''}; {DISABLE_HINT}"
        )
    return PlacedWeights(weights, placement, num_experts, hidden_size)
