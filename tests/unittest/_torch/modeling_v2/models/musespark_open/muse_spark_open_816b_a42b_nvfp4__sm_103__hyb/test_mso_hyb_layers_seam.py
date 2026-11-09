# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TEP-side seams the hybrid target uses, and that they leave TEP unchanged. CPU only.

* ``layers.comm_mapping(model)``: ``model._comm_mapping`` when a shell set it, else ``model.layers[0].mapping``
  (the same object TEP read before).
* ``dense_gemms.install(tp=)``: the table keyed on the given TP size; at tp 4 with the replicated pool / unpool
  (attention DP) the TP4 table with the replicated cells.
* ``layers.adopt_model`` reads no ``layers[0].mapping`` directly any more.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep import (  # noqa: E501
    layers as tep_layers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.kernels.dense_gemms import (  # noqa: E501
    dispatcher as dense_gemms,
)

pytestmark = pytest.mark.cpu_only


class _Model:
    """Stands in for the text model: a ``layers`` list and a ``__dict__`` (what ``comm_mapping`` reads)."""

    def __init__(self, mapping):
        self.layers = [SimpleNamespace(mapping=mapping)]


def test_comm_mapping_is_the_layer_mapping_without_override():
    world = object()
    model = _Model(world)
    assert tep_layers.comm_mapping(model) is world
    assert tep_layers._comm_tp(model) is None


def test_comm_mapping_override():
    world, view = object(), SimpleNamespace(tp_size=4)
    model = _Model(world)
    model._comm_mapping = view
    assert tep_layers.comm_mapping(model) is view
    assert tep_layers._comm_tp(model) == 4


def test_comm_mapping_on_an_nn_module():
    import torch

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList()
    model.layers.append(torch.nn.Module())
    model.layers[0].mapping = "world"
    assert tep_layers.comm_mapping(model) == "world"
    model._comm_mapping = "view"
    assert tep_layers.comm_mapping(model) == "view"


def test_layers_module_reads_no_layer_mapping_directly():
    source = inspect.getsource(tep_layers)
    body = source.split("def comm_mapping", 1)[1].split("\n\n\n", 1)[1]
    assert "layers[0].mapping" not in body


def test_post_attention_hop_build_checks_the_group_join():
    source = inspect.getsource(tep_layers._build_post_attn_hop)
    assert "_join_groups(model, comm_mapping(model).tp_group)" in source
    assert "attention._group_join = True" in source


@pytest.mark.parametrize("capability", [(10, 3), (10, 7)])
def test_tp4_replicated_table(capability):
    replicated = dense_gemms.default_kernels(4, False, capability)
    sharded = dense_gemms.default_kernels(4, True, capability)
    cells = dense_gemms.TP4_REPLICATED_PROJECTION_KERNELS_BY_SM[capability]
    for site in ("pool", "unpool"):
        if site in cells:
            assert replicated[site] == tuple(dense_gemms._by_rows(cells[site]))
    for site in ("qkv", "o_proj"):
        assert replicated[site] == sharded[site]


def test_install_takes_tp():
    parameters = inspect.signature(dense_gemms.install).parameters
    assert "tp" in parameters and parameters["tp"].default is None
    source = inspect.getsource(dense_gemms.install)
    assert "int(tp) if tp is not None else int(model.layers[0].feed_forward.mapping.tp_size)" in source


def test_install_refuses_tp_with_sharded_projections(monkeypatch):
    monkeypatch.setattr(dense_gemms._low_m_gemm, "LOW_M_GEMM_ACTIVE", True)
    monkeypatch.setattr(dense_gemms, "device_capability", lambda: (10, 3))
    monkeypatch.setattr(dense_gemms, "sharded_projections", lambda model: True)
    with pytest.raises(ValueError, match="replicated pooler/unpooler"):
        dense_gemms.install(_Model(None), prefetch=False, tp=4)


def test_adopt_model_passes_the_group_tp_to_dense_gemms():
    source = inspect.getsource(tep_layers.adopt_model)
    assert "tp=_comm_tp(model)" in source
