# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: muse-spark-open-816b-a42b-nvfp4 / sm_107 / dep.

Muse Spark Open, NVFP4 export (62 decoder layers, hidden 8192, 128 query and 16 key-value heads of width 64, top-8
of 256 experts at half the residual width, a per-expert post-norm before the top-k sum), served as the generation
worker of a disaggregated deployment with attention data parallelism over every rank and the experts split over all
of them by expert parallelism: DEP4 / DEP8 / DEP16 / DEP32 on sm107. Speculation is DFlash, whose drafter is a
separate checkpoint, or none.

The shell is the built-in ``MuseSparkOpenOmniForConditionalGeneration``: the same module tree, weights, engine
preferences (KV cache manager V2, transceiver) and speculative-decoding path. Construction checks the deployment
(``engagement.deployment_mismatch``) before the built-in constructor runs, builds the built-in model, checks what
every MoE layer resolved to (``engagement.moe_engagement``: TRTLLM-Gen NVFP4 / BF16 leaves, an NVLink all-to-all,
the model-owned finalize run before the combine), logs each rank's MoE identity, and adopts the text model as
``MuseSparkOpenDepModelingV2``, whose forward hands each step to ``PrefillTarget`` or ``DecodeTarget``.

In this first form both targets run the built-in text-model forward (attention DP over the built-in attention, the
built-in pool / router / experts / finalize / unpool), so the target's numerics are the built-in DEP deployment's at
matched autotuner tactics. The DEP fast paths replace built-in calls inside ``DecodeTarget`` one at a time, each
under its own switch (``switches.py``); the op list follows the K1 design.

Executor hooks (``runtime_hooks``): none by default. ``TRTLLM_MSO_ENABLE_DEP_STEP_LOOP=1`` runs the overlap loop on
the execution stream.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenModel
from tensorrt_llm._torch.models.modeling_musespark_open_omni import (
    MuseSparkOpenOmniForConditionalGeneration,
)
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm.logger import logger

from . import engagement as _engagement
from . import switches as _switches
from . import weights as _weights

TAG = "[MSO DEP]"


def dep_runtime_hooks() -> Optional[RuntimeHooks]:
    """The executor hooks the target declares: None (the built-in loop) unless ``DEP_STEP_LOOP`` is enabled."""
    if _switches.enabled(_switches.DEP_STEP_LOOP):
        return RuntimeHooks(step_loop_on_execution_stream=True)
    return None


def device_compute_capability() -> Optional[Tuple[int, int]]:
    """This rank's compute capability, or None without a CUDA device."""
    if not torch.cuda.is_available():
        return None
    return tuple(torch.cuda.get_device_capability())


def _spec_decoding_type(spec_config) -> Optional[str]:
    if spec_config is None:
        return None
    mode = getattr(spec_config, "spec_dec_mode", None)
    if mode is not None and mode.is_dflash():
        return "DFlash"
    return getattr(mode, "name", type(spec_config).__name__)


def _bf16_layers(model_config: ModelConfig, num_layers: int):
    """The decoder layers whose experts the checkpoint keeps BF16 (excluded from quantization)."""
    quant = model_config.quant_config
    if quant is None or not quant.exclude_modules:
        return ()
    return tuple(
        idx
        for idx in range(num_layers)
        if quant.is_module_excluded_from_quantization(f"model.layers.{idx}")
    )


class MuseSparkOpenDepModelingV2(MuseSparkOpenModel):
    """The text model: the built-in ``MuseSparkOpenModel``, whose forward picks a target per step.

    Never constructed directly: ``adopt`` re-classes the built-in text model the shell has already built, so the
    module tree, the parameters and their names stay the built-in model's. The class adds methods and plain
    attributes only.
    """

    _prefill: "PrefillTarget"
    _decode: "DecodeTarget"
    _moe_comms: tuple = ()
    _comm_guard: bool = True

    @classmethod
    def adopt(cls, model: MuseSparkOpenModel, moe_comms) -> "MuseSparkOpenDepModelingV2":
        """Re-class the built-in text model as this core and build its two targets.

        Raises:
            TypeError: if ``model`` is not exactly the built-in ``MuseSparkOpenModel``.
        """
        if type(model) is not MuseSparkOpenModel:
            raise TypeError(
                f"{cls.__name__} adopts the built-in MuseSparkOpenModel, got {type(model).__name__}"
            )
        model.__class__ = cls
        model._moe_comms = tuple(moe_comms)
        model._comm_guard = not _switches.disabled(_switches.DEP_COMM_GUARD)
        model._prefill = PrefillTarget(model)
        model._decode = DecodeTarget(model)
        return model

    def _check_comms(self) -> None:
        """Raise when a MoE layer's communication strategy is no longer the one checked at construction
        (``engagement.comm_drift``). Host-side attribute reads only; a replayed CUDA graph never runs it."""
        if not self._comm_guard:
            return
        drift = _engagement.comm_drift(self.layers, self._moe_comms)
        if drift is not None:
            raise RuntimeError(
                f"{TAG} a MoE layer left the all-to-all checked at construction ({drift}); "
                "TRTLLM_MSO_DISABLE_DEP_COMM_GUARD=1 lets it run"
            )

    def _select_target(self, attn_metadata) -> "PrefillTarget | DecodeTarget":
        """Which target runs this step: decode when the step has no context rows, prefill otherwise."""
        return self._decode if attn_metadata.num_contexts == 0 else self._prefill

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = self._select_target(attn_metadata).forward(
            attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        self._check_comms()
        return hidden_states


class PrefillTarget:
    """The general case: context rows, and possibly generation rows beside them. A disaggregated generation worker
    runs no context rows; an aggregated server (the gen-only rulers, which prefill their shared prefix) does. Runs
    the built-in text-model forward."""

    def __init__(self, core: MuseSparkOpenDepModelingV2) -> None:
        self.core = core

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        return MuseSparkOpenModel.forward(
            self.core,
            attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )


class DecodeTarget:
    """The specialization: routed to only when a step has no context rows (each request's last accepted token and
    its drafts).

    Runs the built-in text-model forward for now. The DEP decode fast paths (attention over 16 KV heads per rank
    with per-step longest-first work lists, the low-latency NVFP4-dispatch / BF16-combine all-to-all with the
    per-expert norm folded before the combine, pinned dense GEMMs) replace built-in calls here, each under its own
    switch.
    """

    def __init__(self, core: MuseSparkOpenDepModelingV2) -> None:
        self.core = core

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        return MuseSparkOpenModel.forward(
            self.core,
            attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )


class ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep(MuseSparkOpenOmniForConditionalGeneration):
    """Muse-Spark-Open-816B-A42B-NVFP4 on sm_107 at DEP4/8/16/32: the built-in model, checked and identified,
    with this target's core."""

    #: The executor hooks this model declares (``dep_runtime_hooks``), read by ``runtime_hooks_of``.
    runtime_hooks = dep_runtime_hooks()

    def __init__(self, model_config: ModelConfig, *args, **kwargs):
        """Check the deployment, build the built-in model, check every MoE layer, adopt the text model.

        Raises:
            ValueError: for a deployment the target does not serve (``engagement.deployment_mismatch``).
            RuntimeError: for a MoE layer that is not the target's (``engagement.moe_engagement``).
        """
        mapping = model_config.mapping
        quant = model_config.quant_config
        mismatch = _engagement.deployment_mismatch(
            mapping,
            moe_backend=getattr(model_config, "moe_backend", None),
            quant_algo=getattr(quant, "quant_algo", None),
            kv_cache_quant_algo=getattr(quant, "kv_cache_quant_algo", None),
            low_precision_combine=bool(getattr(model_config, "use_low_precision_moe_combine", False)),
            spec_decoding_type=_spec_decoding_type(getattr(model_config, "spec_config", None)),
            compute_capability=device_compute_capability(),
            environ=os.environ,
        )
        if mismatch is not None:
            raise ValueError(
                f"the Muse Spark Open DEP target does not serve this deployment: {mismatch}"
            )
        super().__init__(model_config, *args, **kwargs)
        text = self.llm.model
        # The built-in constructor returns early when it is re-entered; check and adopt once.
        if isinstance(text, MuseSparkOpenDepModelingV2):
            return
        layers = list(text.layers)
        identities, comms = _engagement.moe_engagement(
            layers, _bf16_layers(model_config, len(layers))
        )
        for line in _engagement.identity_lines(mapping.rank, mapping.world_size, identities):
            logger.info(line)
        MuseSparkOpenDepModelingV2.adopt(text, comms)
        hooks = "built-in" if self.runtime_hooks is None else "step_loop_on_execution_stream"
        logger.info(
            f"{TAG} rank {mapping.rank}: hooks {hooks}; decode fast paths: none (built-in forward); "
            f"comm guard {'on' if text._comm_guard else 'off'}"
        )

    def load_weights(self, weights, weight_mapper=None):
        """The built-in load (``weights.load``)."""
        return _weights.load(self, weights, weight_mapper)
