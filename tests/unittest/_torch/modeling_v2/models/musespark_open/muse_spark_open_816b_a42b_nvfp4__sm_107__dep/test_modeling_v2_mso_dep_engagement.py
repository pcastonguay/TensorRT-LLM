# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Muse Spark Open DEP target's construction checks (engagement.py) and switches (switches.py), against stub
mappings and stub layers. CPU only, no torch.

Fail-closed: every deployment fact the target was not written for, and every MoE layer that resolved to another
implementation, scheduler or communication strategy, or lost the model-owned finalize, raises; the passing case
returns one identity per layer and logs one line per distinct identity.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mso_dep_load as _load  # noqa: E402

pytestmark = pytest.mark.cpu_only

_, E, SW = _load.load()


# ---------------------------------------------------------------------------------------------------------------
# deployment_mismatch
# ---------------------------------------------------------------------------------------------------------------
def _mapping(world=8, adp=True, **kw):
    fields = dict(
        world_size=world,
        tp_size=world,
        moe_ep_size=world,
        moe_tp_size=1,
        pp_size=1,
        cp_size=1,
        enable_attention_dp=adp,
        enable_lm_head_tp_in_adp=False,
    )
    fields.update(kw)
    return types.SimpleNamespace(**fields)


class _Algo:
    """Stands in for a QuantAlgo member (an enum whose ``value`` is its name)."""

    def __init__(self, value):
        self.value = value


_GOOD = dict(
    moe_backend="TRTLLM",
    quant_algo=_Algo("NVFP4"),
    kv_cache_quant_algo=_Algo("FP8"),
    low_precision_combine=False,
    spec_decoding_type="DFlash",
    compute_capability=(10, 7),
    environ={},
)


def _mismatch(mapping=None, **kw):
    return E.deployment_mismatch(_mapping() if mapping is None else mapping, **dict(_GOOD, **kw))


@pytest.mark.parametrize("world", E.DEP_SIZES)
def test_the_served_deployment_has_no_mismatch(world):
    assert _mismatch(_mapping(world)) is None


@pytest.mark.parametrize(
    "kw",
    [
        dict(spec_decoding_type=None),
        dict(compute_capability=None),
        dict(moe_backend="auto"),
        dict(quant_algo="NVFP4", kv_cache_quant_algo="FP8"),
        dict(environ={"MUSESPARK_OPEN_L061_EXPERTS_NVFP4": "0", "MUSESPARK_OPEN_CONTEXT_FP8_DENSE": ""}),
    ],
    ids=["no-spec", "no-device", "moe-auto", "plain-strings", "levers-unset"],
)
def test_accepted_variants(kw):
    assert _mismatch(**kw) is None


@pytest.mark.parametrize(
    "kw, needle",
    [
        (dict(mapping=_mapping(adp=False)), "is not DEP"),
        (dict(mapping=_mapping(world=2)), "is not DEP"),
        (dict(mapping=_mapping(moe_ep_size=4)), "is not DEP"),
        (dict(mapping=_mapping(enable_lm_head_tp_in_adp=True)), "enable_lm_head_tp_in_adp"),
        (dict(compute_capability=(10, 3)), "compute capability (10, 3)"),
        (dict(moe_backend="CUTLASS"), "moe_backend CUTLASS"),
        (dict(moe_backend="MEGAMOE_CUTEDSL"), "moe_backend MEGAMOE_CUTEDSL"),
        (dict(quant_algo=_Algo("FP8")), "checkpoint quantization FP8"),
        (dict(quant_algo=None), "checkpoint quantization None"),
        (dict(kv_cache_quant_algo=_Algo("NVFP4")), "KV cache NVFP4"),
        (dict(kv_cache_quant_algo=None), "KV cache None"),
        (dict(low_precision_combine=True), "use_low_precision_moe_combine"),
        (dict(spec_decoding_type="MTP"), "speculative decoding MTP"),
        (dict(environ={"MUSESPARK_OPEN_L061_EXPERTS_NVFP4": "1"}), "MUSESPARK_OPEN_L061_EXPERTS_NVFP4"),
        (dict(environ={"MUSESPARK_OPEN_CONTEXT_FP8_DENSE": "on"}), "MUSESPARK_OPEN_CONTEXT_FP8_DENSE"),
    ],
)
def test_every_mismatch_is_named(kw, needle):
    kw = dict(kw)
    mapping = kw.pop("mapping", None)
    reason = _mismatch(mapping, **kw)
    assert reason is not None and needle in reason


def test_all_mismatches_are_reported_together():
    reason = _mismatch(_mapping(adp=False), moe_backend="CUTLASS", kv_cache_quant_algo=_Algo("NVFP4"))
    assert reason.count(";") == 2


# ---------------------------------------------------------------------------------------------------------------
# moe_engagement / comm_drift / identity_lines
# ---------------------------------------------------------------------------------------------------------------
class _Id:
    def __init__(self, text):
        self.text = text

    def __str__(self):
        return self.text


def _leaf(name, identity, scheduler="external_comm"):
    descriptor = types.SimpleNamespace(identity=_Id(identity))
    kind = types.SimpleNamespace(value=scheduler)
    return type(name, (), {"descriptor": descriptor, "scheduler_kind": kind})


Nvfp4Leaf = _leaf("TrtllmTrtllmGenNvfp4Impl", E.IDENTITY_NVFP4)
Bf16Leaf = _leaf("FlashinferTrtllmGenBf16Impl", E.IDENTITY_BF16)
CutlassLeaf = _leaf("CutlassFusedMoE", "trtllm.cutlass.grouped_gemm.nvfp4")
FusedCommLeaf = _leaf("TrtllmTrtllmGenNvfp4Impl", E.IDENTITY_NVFP4, scheduler="fused_comm")


def _comm(name, finalize_before_combine=True):
    return type(name, (), {"supports_finalize_before_combine": lambda self: finalize_before_combine})()


class _Moe:
    """A MuseSparkOpenMoE stand-in: ``experts`` (ConfigurableMoE: backend, comm, unfinalized_combine_fn) and
    ``finalize``."""

    def __init__(self, leaf, comm, register=True):
        self.experts = types.SimpleNamespace(backend=leaf(), comm=comm, unfinalized_combine_fn=None)
        if register:
            self.experts.unfinalized_combine_fn = self.finalize

    def finalize(self, *args):
        return args


_BF16 = (0, 5)


def _layers(n=6, leaf=None, comm_name="NVLinkOneSided", overrides=None):
    """n decoder layers, BF16 experts on ``_BF16``; ``overrides`` maps a layer index to a replacement MoE."""
    out = []
    for idx in range(n):
        moe = (overrides or {}).get(idx)
        if moe is None:
            chosen = leaf or (Bf16Leaf if idx in _BF16 else Nvfp4Leaf)
            moe = _Moe(chosen, _comm(comm_name))
        out.append(types.SimpleNamespace(feed_forward=moe))
    return out


@pytest.mark.parametrize("comm_name", E.COMMS)
def test_the_target_moe_engages(comm_name):
    layers = _layers(comm_name=comm_name)
    identities, comms = E.moe_engagement(layers, _BF16)
    assert [i.identity for i in identities] == [
        E.IDENTITY_BF16 if idx in _BF16 else E.IDENTITY_NVFP4 for idx in range(6)
    ]
    assert comms == [layer.feed_forward.experts.comm for layer in layers]
    lines = E.identity_lines(3, 8, identities)
    assert len(lines) == 2
    assert any(f"{E.IDENTITY_NVFP4} x4" in line and f"comm={comm_name}" in line for line in lines)
    assert any(f"{E.IDENTITY_BF16} x2" in line and "rank 3/8" in line for line in lines)


@pytest.mark.parametrize(
    "overrides, needle",
    [
        ({2: _Moe(CutlassLeaf, _comm("NVLinkOneSided"))}, "layer 2: CutlassFusedMoE identity"),
        (
            {0: _Moe(Nvfp4Leaf, _comm("NVLinkOneSided"))},
            f"layer 0: TrtllmTrtllmGenNvfp4Impl identity {E.IDENTITY_NVFP4}",
        ),
        ({3: _Moe(Bf16Leaf, _comm("NVLinkOneSided"))}, f"not {E.IDENTITY_NVFP4}"),
        ({1: _Moe(FusedCommLeaf, _comm("NVLinkOneSided"))}, "scheduler fused_comm"),
        ({4: _Moe(Nvfp4Leaf, _comm("AllGatherReduceScatter"))}, "communication AllGatherReduceScatter"),
        ({4: _Moe(Nvfp4Leaf, _comm("NcclEP"))}, "communication NcclEP"),
        ({4: _Moe(Nvfp4Leaf, _comm("DeepEPLowLatency"))}, "communication DeepEPLowLatency"),
        ({4: _Moe(Nvfp4Leaf, None)}, "communication None"),
        ({4: _Moe(Nvfp4Leaf, _comm("NVLinkTwoSided", False))}, "does not support finalize-before-combine"),
        ({2: _Moe(Nvfp4Leaf, _comm("NVLinkOneSided"), register=False)}, "layer 2: the layer's finalize"),
        ({2: types.SimpleNamespace()}, "layer 2: no MoE experts"),
    ],
    ids=[
        "cutlass-fallback",
        "nvfp4-on-bf16-layer",
        "bf16-on-nvfp4-layer",
        "fused-comm",
        "allgather",
        "nccl-ep",
        "deepep-ll",
        "no-comm",
        "no-finalize-before-combine",
        "finalize-not-registered",
        "no-moe",
    ],
)
def test_a_refused_layer_raises_naming_it(overrides, needle):
    with pytest.raises(RuntimeError, match="refused") as err:
        E.moe_engagement(_layers(overrides=overrides), _BF16)
    assert needle in str(err.value)


def test_another_moes_finalize_is_refused():
    layers = _layers()
    other = _Moe(Nvfp4Leaf, _comm("NVLinkOneSided"))
    layers[3].feed_forward.experts.unfinalized_combine_fn = other.finalize
    with pytest.raises(RuntimeError, match="layer 3: the layer's finalize"):
        E.moe_engagement(layers, _BF16)


def test_every_refused_layer_is_reported():
    with pytest.raises(RuntimeError) as err:
        E.moe_engagement(_layers(leaf=CutlassLeaf), _BF16)
    assert str(err.value).count("CutlassFusedMoE identity") == 6


def test_a_bf16_layer_beyond_the_model_is_refused():
    with pytest.raises(RuntimeError, match="layer 9: named BF16 but not built"):
        E.moe_engagement(_layers(), (*_BF16, 9))


def test_no_layers_is_refused():
    with pytest.raises(RuntimeError, match="no decoder layer"):
        E.moe_engagement([], ())


def test_comm_drift_names_the_swapped_layers():
    layers = _layers()
    _, comms = E.moe_engagement(layers, _BF16)
    assert E.comm_drift(layers, comms) is None
    layers[4].feed_forward.experts.comm = _comm("AllGatherReduceScatter")
    assert E.comm_drift(layers, comms) == "layer 4: AllGatherReduceScatter"


# ---------------------------------------------------------------------------------------------------------------
# switches
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("value", ["1", "true", "ON", " yes "])
def test_set_values(value):
    assert SW.read({"TRTLLM_MSO_ENABLE_DEP": value}, SW.ENABLE_PREFIX) == {"DEP"}


@pytest.mark.parametrize("value", ["", "0", "false", "OFF", "no"])
def test_unset_values(value):
    assert SW.read({"TRTLLM_MSO_ENABLE_DEP": value}, SW.ENABLE_PREFIX) == frozenset()


def test_a_typo_raises_naming_the_variable():
    with pytest.raises(ValueError, match="TRTLLM_MSO_ENABLE_DEP='y'"):
        SW.read({"TRTLLM_MSO_ENABLE_DEP": "y"}, SW.ENABLE_PREFIX)


def test_other_variables_are_ignored():
    environ = {"TRTLLM_M31_ENABLE_DEP": "1", "MUSESPARK_OPEN_LEVER_X": "on", "TRTLLM_MSO_DISABLE_DEP": "1"}
    assert SW.read(environ, SW.ENABLE_PREFIX) == frozenset()
    assert SW.read(environ, SW.DISABLE_PREFIX) == {"DEP"}


def test_disable_wins_over_enable(monkeypatch):
    monkeypatch.setattr(SW, "_ENABLED", frozenset({"DEP", "DEP_STEP_LOOP"}))
    monkeypatch.setattr(SW, "_DISABLED", frozenset({"DEP"}))
    assert not SW.enabled(SW.DEP)
    assert SW.enabled(SW.DEP_STEP_LOOP)
    assert SW.disabled(SW.DEP)
    assert not SW.disabled(SW.DEP_COMM_GUARD)
