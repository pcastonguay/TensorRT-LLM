# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for TLLM_MOE_A2A_FOLD_PREPARE (the device equivalence test is multi_gpu/test_moe_a2a_fold.py).

* Both Python wrappers parse the switch exactly like the C++ op ("1" only; default off).
* Under the fold, MoeAlltoAll.dispatch hands the sanitize options to moe_a2a_dispatch and launches no separate
  moe_a2a_sanitize_expert_ids; with the fold off it is the built-in behaviour (standalone sanitize).
* Drift guard: the C++ op reads the same variable name, refuses CFT / rank mask under the fold, and skips both
  prepare launches only under it.
"""
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tensorrt_llm._torch.moe.fused_moe.communication import moe_alltoall as ma
from tensorrt_llm._torch.moe.fused_moe.communication import nvlink_one_sided as nos

ENV = "TLLM_MOE_A2A_FOLD_PREPARE"
REPO = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize("val,on", [(None, False), ("0", False), ("1", True), ("true", False), ("", False)])
def test_switch_parse(val, on):
    env = dict(os.environ)
    env.pop(ENV, None)
    if val is not None:
        env[ENV] = val
    with mock.patch.dict(os.environ, env, clear=True):
        assert ma.a2a_fold_prepare_enabled() is on
        assert nos.a2a_fold_prepare_enabled() is on


def _fake_self():
    s = SimpleNamespace()
    s._require_mapped = lambda: None
    s._state = ma._A2AState()
    s._rank_mask_enabled = False
    s.max_num_tokens = 64
    s.use_cft_for_dispatch = lambda n: False
    s.can_use_cft_counted_writes = False
    s._workspace_state = {}
    s.enable_eplb = False
    s.workspace = torch.empty(0)
    s.metainfo = torch.empty(0)
    s.ep_rank, s.ep_size, s.top_k, s.num_experts = 0, 4, 8, 256
    coord = SimpleNamespace(capture_active_rank_mask=lambda m: SimpleNamespace(active_rank_mask=None),
                            watch_collective=lambda *a: None)
    s._watchdog_coordinator = coord
    s._alltoall_watchdog = None
    return s


@pytest.mark.parametrize("fold", [False, True])
def test_dispatch_sanitize_routing(fold):
    calls = {}

    def fake_dispatch(*args):
        calls["dispatch"] = args
        return [torch.zeros(4, 2, 8, dtype=torch.int32)] * 2, 0, torch.empty(0)

    def fake_sanitize(*args):
        calls["sanitize"] = args

    ops = SimpleNamespace(moe_a2a_dispatch=fake_dispatch, moe_a2a_sanitize_expert_ids=fake_sanitize)
    with mock.patch.dict(os.environ, {ENV: "1" if fold else "0"}), \
            mock.patch.object(ma, "reject_rank_mask_cuda_graph_capture", lambda *a: None), \
            mock.patch.object(torch.ops, "trtllm", ops, create=True):
        s = _fake_self()
        experts = torch.zeros(2, 8, dtype=torch.int32)
        ma.MoeAlltoAll.dispatch(s, experts, [torch.zeros(2, 16, dtype=torch.uint8), experts], 2,
                                invalid_token_expert_id=-1, expert_id_payload_index=1)
    args = calls["dispatch"]
    if fold:
        assert args[11] == 1 and args[12] == -1, args[10:13]
        assert "sanitize" not in calls
    else:
        assert args[11] is None and args[12] is None
        assert "sanitize" in calls


def test_cpp_drift_guard():
    op = (REPO / "cpp/tensorrt_llm/thop/moe/communication/moeAlltoAllOp.cpp").read_text()
    ker = (REPO / "cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.cu").read_text()
    assert f'std::getenv("{ENV}")' in op and 'std::string(v) == "1"' in op
    assert op.count("TLLM_MOE_A2A_FOLD_PREPARE=1 needs the fence dispatch without the rank mask") == 1
    assert op.count("TORCH_CHECK(!params.use_cft_for_combine && !enableRankMask") == 1
    assert "if (!params.fold_prepare)\n    {\n        moe_a2a_prepare_dispatch_launch(params);" in op
    assert "if (!params.fold_prepare || params.prepare_num_tokens > 0)" in op
    assert "params.sanitize_expert_ids = (useCftCountedWrites || params.fold_prepare) && sanitizeExpertIds;" in op
    # The fold tail stores the combine value (dispatch value + 1); prepare-combine bumps only when not folded.
    assert "*ptrs.flag_val = expected_value + 1U;" in ker
    assert "if (bump_flag && blockIdx.x == 0 && threadIdx.x == 0)" in ker
    assert "params.ep_rank, !params.fold_prepare);" in ker
