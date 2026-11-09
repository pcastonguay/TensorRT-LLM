# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for TLLM_MOE_A2A_DISPATCH_QUANT (device equivalence: multi_gpu/test_moe_a2a_dispatch_quant.py).

* switch parse; NVLinkOneSided keeps supports_post_quant_dispatch() True (linear SFs on the wire) and reports
  uses_internal_dispatch_quantization() only when switched on;
* dispatch_quant_scale refuses anything that would not be bitwise the backend's quantize_input;
* NVLinkOneSided.dispatch wiring: the op gets [bf16, slots, scales] + fp4_global_scale, the wire-indexed expert-id
  payload (2) and a region check over the FP4 / SF wire payloads; the returned (x, x_sf) are recv buffers 0 / 1;
* the scheduler passes dispatch_quant_backend only on its Dispatch -> (no) Quantize branch;
* C++ drift guard: schema arg, kernel uses fp4_quantize's own device function / config.
"""
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tensorrt_llm._torch.moe.fused_moe.communication import nvlink_one_sided as nos

ENV = "TLLM_MOE_A2A_DISPATCH_QUANT"
REPO = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize("val,on", [(None, False), ("0", False), ("1", True), ("yes", False)])
def test_switch(val, on):
    env = {k: v for k, v in os.environ.items() if k != ENV}
    if val is not None:
        env[ENV] = val
    with mock.patch.dict(os.environ, env, clear=True):
        assert nos.a2a_dispatch_quant_enabled() is on
        fake = SimpleNamespace(_rank_mask_enabled=False)
        assert nos.NVLinkOneSided.uses_internal_dispatch_quantization(fake) is on
        assert nos.NVLinkOneSided.supports_post_quant_dispatch(fake) is True


class TRTLLMOpBackend:  # name-matched stand-in
    pass


def _backend(**kw):
    b = SimpleNamespace(has_nvfp4=True, fc31_input_scale=torch.tensor([2.5]), fc31_act_scale=None,
                        scaling_vector_size=16, op_backend=TRTLLMOpBackend(),
                        w3_w1_weight=torch.empty(2, 16, 4096, dtype=torch.uint8))
    for k, v in kw.items():
        setattr(b, k, v)
    return b


def test_scale_refusals():
    assert torch.equal(nos.NVLinkOneSided.dispatch_quant_scale(_backend()), torch.tensor([2.5]))
    for kw, msg in ((dict(has_nvfp4=False), "not NVFP4"), (dict(fc31_input_scale=None), "one float32"),
                    (dict(fc31_input_scale=torch.tensor([1.0, 2.0])), "one float32"),
                    (dict(fc31_act_scale=torch.ones(1, 8)), "AWQ"), (dict(scaling_vector_size=32), "!= 16"),
                    (dict(op_backend=object()), "TRTLLMOpBackend")):
        with pytest.raises(RuntimeError, match=msg):
            nos.NVLinkOneSided.dispatch_quant_scale(_backend(**kw))


def _fake_comm():
    f = SimpleNamespace()
    f._require_mapped = lambda: None
    f._dispatch_state = {"phase": "idle"}
    f._rank_mask_enabled = False
    f.use_cft_for_dispatch = lambda n: False
    f.max_num_tokens_per_rank = 64
    f.ep_size, f.ep_rank, f.top_k, f.num_experts = 4, 1, 8, 256
    f.moe_a2a_metainfo = torch.zeros(32, dtype=torch.int64)
    f.PAYLOAD_DATA_OFFSET_INDEX = nos.NVLinkOneSided.PAYLOAD_DATA_OFFSET_INDEX or 0
    f._workspace_state = {}
    f.workspace_size_per_rank = 1 << 30
    f._check_dispatch_region = lambda p, n: nos.NVLinkOneSided._check_dispatch_region(f, p, n)
    f.uses_internal_dispatch_quantization = lambda: nos.NVLinkOneSided.uses_internal_dispatch_quantization(f)
    f.dispatch_quant_scale = nos.NVLinkOneSided.dispatch_quant_scale
    f.enable_eplb = False
    f.workspace = torch.empty(0)
    f.invalid_token_expert_id = -1
    snap = SimpleNamespace(active_rank_mask=None)
    f._watchdog_coordinator = SimpleNamespace(capture_active_rank_mask=lambda m: snap,
                                              watch_collective=lambda *a: None)
    f._alltoall_watchdog = None
    return f


def test_padding_falls_back_to_quantize_input():
    """A config that is not bitwise (here: padding) falls back to the backend's quantize_input + plain dispatch."""
    T, H = 2, 8192
    calls = {}
    f = _fake_comm()
    x = torch.randn(T, H).to(torch.bfloat16)
    fp4, sf = torch.zeros(T, H // 2, dtype=torch.uint8), torch.zeros(T, H // 16, dtype=torch.uint8)
    be = _backend(w3_w1_weight=torch.empty(2, 16, 4160, dtype=torch.uint8))
    be.quantize_input = lambda t: (calls.setdefault("quant", t) is t and fp4, sf)

    def fake_dispatch(*args):
        calls["args"] = args
        rt = args[4]
        recv = [torch.zeros(4, rt, H // 2, dtype=torch.uint8), torch.zeros(4, rt, H // 16, dtype=torch.uint8),
                torch.zeros(4, rt, 8, dtype=torch.int32)]
        return recv, nos.NVLinkOneSided._check_dispatch_region(f, list(args[1]), rt), torch.empty(0)

    ops = SimpleNamespace(moe_a2a_dispatch=fake_dispatch, moe_a2a_sanitize_expert_ids=lambda *a: None)
    with mock.patch.dict(os.environ, {ENV: "1"}), \
            mock.patch.object(nos, "reject_rank_mask_cuda_graph_capture", lambda *a: None), \
            mock.patch.object(torch.ops, "trtllm", ops, create=True):
        nos.NVLinkOneSided.dispatch(f, x, None, torch.zeros(T, 8, dtype=torch.int32), None, [T, 2, 2, 2],
                                    dispatch_quant_backend=be)
    assert calls["quant"] is x
    a = calls["args"]
    assert a[1][0] is fp4 and a[1][1] is sf and len(a[1]) == 3 and a[15] is None


def test_dispatch_wiring():
    T, H = 3, 8192
    calls = {}

    def fake_dispatch(*args):
        calls["args"] = args
        rt = args[4]
        recv = [torch.zeros(4, rt, H // 2, dtype=torch.uint8), torch.zeros(4, rt, H // 16, dtype=torch.uint8),
                torch.zeros(4, rt, 8, dtype=torch.int32), torch.zeros(4, rt, 8)]
        end = nos.NVLinkOneSided._check_dispatch_region(
            f, [torch.empty(T, H // 2, dtype=torch.uint8), torch.empty(T, H // 16, dtype=torch.uint8),
                torch.empty(T, 8, dtype=torch.int32), torch.empty(T, 8)], rt)
        return recv, end, torch.empty(0)

    f = _fake_comm()
    x = torch.randn(T, H).to(torch.bfloat16)
    slots = torch.zeros(T, 8, dtype=torch.int32)
    scales = torch.rand(T, 8)
    ops = SimpleNamespace(moe_a2a_dispatch=fake_dispatch,
                          moe_a2a_sanitize_expert_ids=lambda *a: calls.setdefault("sanitize", a))
    with mock.patch.dict(os.environ, {ENV: "1", "TLLM_MOE_A2A_FOLD_PREPARE": "1"}), \
            mock.patch.object(nos, "reject_rank_mask_cuda_graph_capture", lambda *a: None), \
            mock.patch.object(torch.ops, "trtllm", ops, create=True):
        xq, xsf, s_recv, fs_recv = nos.NVLinkOneSided.dispatch(f, x, None, slots, scales, [T, 2, 0, 1],
                                                              dispatch_quant_backend=_backend())
    a = calls["args"]
    assert a[1][0] is x and len(a[1]) == 3 and a[1][1] is slots and a[1][2] is scales
    assert a[10] is False and a[11] == 2 and a[12] == -1
    assert torch.equal(a[15], torch.tensor([2.5]))
    assert xq.shape == (4 * T, H // 2) and xsf.shape == (4 * T, H // 16) and s_recv.dtype == torch.int32
    assert "sanitize" not in calls


def test_scheduler_and_cpp_drift_guard():
    sch = (REPO / "tensorrt_llm/_torch/moe/fused_moe/moe_scheduler.py").read_text()
    assert "if supports_post_quant and not onesided_internal_quant:" in sch
    assert 'dispatch_kwargs["dispatch_quant_backend"] = moe.backend' in sch
    op = (REPO / "cpp/tensorrt_llm/thop/moe/communication/moeAlltoAllOp.cpp").read_text()
    assert '"Tensor? fp4_global_scale=None) -> (Tensor(a!)[], int, Tensor(a!))"' in op
    ker = (REPO / "cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.cu").read_text()
    assert "cvt_warp_fp16_to_fp4<__nv_bfloat16, 16, false>(v, sf_scale_val, sf_out)" in ker
    q = (REPO / "cpp/tensorrt_llm/kernels/quantization.cuh").read_text()
    assert "cvt_warp_fp16_to_fp4<Type, SF_VEC_SIZE, UE8M0_SF>(in_vec, SFScaleVal, sf_out)" in q
    fq = (REPO / "tensorrt_llm/_torch/moe/fused_moe/trtllm_gen/fp4_block_scale.py").read_text()
    assert "self.op_backend.fp4_quantize(\n                x, self.fc31_input_scale, self.scaling_vector_size, False, False\n" in fq
