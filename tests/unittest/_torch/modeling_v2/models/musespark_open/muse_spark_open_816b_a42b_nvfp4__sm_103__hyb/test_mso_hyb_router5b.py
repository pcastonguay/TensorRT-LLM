# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""E9: the built-in ``MUSESPARK_OPEN_SMALL_BF16X3_ROUTER`` (router 5b, DEP port) on the hybrid's row slice.

CPU only: switch parsing (default off), the TEP ``router_gemm`` op it resolves to on sm_103 / sm_107, the refusal on
uncertified devices, the row window (the DP4TP4 row slices of 16 / 32 rows at 2 / 4 users per GPU fall inside it), and
CPU tensors never reaching the op. The op itself is certified on sm_103 by the TEP target's device tests.
"""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch import adp_groups
from tensorrt_llm._torch.models import modeling_musespark_open as builtin
from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenMoE

SWITCH = "MUSESPARK_OPEN_SMALL_BF16X3_ROUTER"


@pytest.mark.parametrize(
    "value,expected",
    [(None, False), ("0", False), ("", False), ("1", True), ("true", True), ("ON", True), ("no", False)],
)
def test_switch_default_off(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(SWITCH, raising=False)
    else:
        monkeypatch.setenv(SWITCH, value)
    assert builtin._small_bf16x3_router_enabled() is expected


def test_off_or_without_cuda_resolves_nothing(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    assert builtin._small_bf16x3_router_op() is None
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert builtin._small_bf16x3_router_op() is None


@pytest.mark.parametrize("capability", [(10, 3), (10, 7)])
def test_resolves_tep_op(monkeypatch, capability):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: capability)
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.ops.moe import (  # noqa: E501
        router_gemm as tep_router_gemm,
    )

    assert builtin._small_bf16x3_router_op() is tep_router_gemm.router_gemm
    assert tep_router_gemm.MIN_ROWS <= builtin._SMALL_BF16X3_ROUTER_MIN_ROWS == 9
    assert builtin._SMALL_BF16X3_ROUTER_MAX_ROWS == 128 <= tep_router_gemm.MAX_ROWS


@pytest.mark.parametrize("capability", [(9, 0), (10, 0), (12, 0)])
def test_refuses_uncertified_device(monkeypatch, capability):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: capability)
    with pytest.raises(RuntimeError, match=SWITCH):
        builtin._small_bf16x3_router_op()


@pytest.mark.parametrize("requests_per_group", [8, 16])
def test_dp4tp4_row_slice_inside_window(requests_per_group):
    """DFlash K=7: 8 rows per request; t=4 slices of the group's rows land in 9..128 at 2 / 4 users per GPU."""
    rows = 8 * requests_per_group
    for rank in range(4):
        start, stop, width = adp_groups.row_slice(rows, 4, rank)
        assert width == stop - start
        assert builtin._SMALL_BF16X3_ROUTER_MIN_ROWS <= width <= builtin._SMALL_BF16X3_ROUTER_MAX_ROWS


def test_router_logits_cpu_keeps_fp32_linear():
    """A non-CUDA activation never reaches the op, armed or not."""
    mod = MuseSparkOpenMoE.__new__(MuseSparkOpenMoE)
    torch.nn.Module.__init__(mod)
    mod.router = torch.nn.Linear(8192, 256, bias=False, dtype=torch.float32)
    mod.metap_multiplier = 0.375

    def fail(*args):
        raise AssertionError("the BF16x3 op ran on a CPU tensor")

    mod._small_bf16x3_router = fail
    x = torch.randn(16, 8192, dtype=torch.bfloat16)
    out = mod.router_logits(x)
    assert torch.equal(out, mod.router(x.float()) * mod.metap_multiplier)
