# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the fence-combine switches TLLM_MOE_A2A_COMBINE_EAGER_PULL / TLLM_MOE_A2A_COMBINE_EARLY_TRIGGER.

* The eager kernel's scalar top-k tree (eager_topk_tree) is, branch by branch, the same sequence of pairwise adds as
  vectorized_combine_impl's vector tree (parsed from the source), so the reduction order is the standard one.
* A float32 emulation of both trees over random BF16-representable inputs (incl. missing routes = +0.0 and -0.0
  rows) agrees bit for bit.
* Drift guards: switch names, the refusal list, the trigger placement (early after the dependency wait, else at the
  end), the readiness guard (first warp waits for all ep_size flags) and the op wiring (fence path only).
"""
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
CU = ROOT / "cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.cu"
OP = ROOT / "cpp/tensorrt_llm/thop/moe/communication/moeAlltoAllOp.cpp"
HDR = ROOT / "cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.h"
TOPKS = (22, 16, 10, 8, 6, 4, 2)


def _src(p):
    if not p.exists():
        pytest.skip(f"{p} not in this tree")
    return p.read_text()


def _function(text, signature_start):
    i = text.index(signature_start)
    j = text.index("{", i)
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[i:k + 1]
    raise AssertionError(f"unterminated {signature_start}")


def _branches(body):
    """{TOP_K: [(dst, src), ...]} for every `if constexpr (TOP_K == N)` branch, adds in source order."""
    out = {}
    parts = re.split(r"if constexpr \(TOP_K == (\d+)\)", body)
    for n, chunk in zip(parts[1::2], parts[2::2]):
        chunk = chunk.split("else if constexpr")[0].split("        else\n")[0]
        pairs = re.findall(r"(?:acc|v)\[(\d+)\](?:\[j\])? \+= (?:acc|v)\[(\d+)\]", chunk)
        out[int(n)] = [(int(a), int(b)) for a, b in pairs]
    return out


def test_eager_tree_is_the_vector_tree():
    cu = _src(CU)
    vec = _branches(_function(cu, "__device__ void vectorized_combine_impl("))
    eag = _branches(_function(cu, "__device__ __forceinline__ float eager_topk_tree("))
    assert set(TOPKS) <= set(vec) and set(vec) == set(eag), (sorted(vec), sorted(eag))
    for n in vec:
        assert vec[n] == eag[n], f"TOP_K={n}: {vec[n]} vs {eag[n]}"
        # every route is reduced into slot 0 exactly once
        assert sorted({b for _, b in eag[n]} | {0}) == list(range(n)), n
    # generic fallback: sequential acc[0] += acc[k]
    assert "acc[0][j] += acc[k][j];" in _function(cu, "__device__ void vectorized_combine_impl(")
    assert "v[0] += v[k];" in _function(cu, "__device__ __forceinline__ float eager_topk_tree(")


def _emulate(pairs, rows):
    v = [r.copy() for r in rows]
    for a, b in pairs:
        v[a] = (v[a] + v[b]).astype(np.float32)
    return v[0]


@pytest.mark.parametrize("top_k", TOPKS)
def test_tree_emulation_matches_sequential_vector_semantics(top_k):
    """Emulated per-element scalar tree == emulated per-vector tree (they are the same adds; guards the parser)."""
    eag = _branches(_function(_src(CU), "__device__ __forceinline__ float eager_topk_tree("))[top_k]
    rng = np.random.default_rng(top_k)
    for trial in range(20):
        # BF16-representable float32 values (low 16 bits zero), some routes missing (+0.0), some rows -0.0
        raw = rng.standard_normal((top_k, 64)).astype(np.float32) * (10.0**rng.integers(-3, 4))
        raw = (raw.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)
        missing = rng.random(top_k) < 0.3
        raw[missing] = 0.0
        raw[rng.random(top_k) < 0.1] = -0.0
        rows = [raw[k] for k in range(top_k)]
        vec_out = _emulate(eag, rows)  # whole vectors at once (vectorized_combine_impl)
        scal_out = np.array([_emulate(eag, [np.float32(r[j]) for r in rows]) for j in range(64)], dtype=np.float32)
        assert np.array_equal(vec_out.view(np.uint32), scal_out.view(np.uint32)), (top_k, trial)


def test_switches_and_refusals_drift_guard():
    cu, op, hdr = _src(CU), _src(OP), _src(HDR)
    for name in ("TLLM_MOE_A2A_COMBINE_EAGER_PULL", "TLLM_MOE_A2A_COMBINE_EARLY_TRIGGER"):
        assert f'"{name}"' in op, name
    assert "bool eager_pull{false};" in hdr and "bool early_trigger{false};" in hdr
    # fence path only
    assert "params.eager_pull = !params.use_cft_for_combine && moeA2ACombineEagerPullEnabled();" in op
    assert "params.early_trigger = !params.use_cft_for_combine && moeA2ACombineEarlyTriggerEnabled();" in op
    launch = _function(cu, "void moe_a2a_combine_launch(")
    for refusal in ('"rank mask"', '"FP8 combine"', '"ep_size > 32"', '"more than 4 vector passes per thread"',
                    '"row not 16-byte vectorizable"', "top_k > 10"):
        assert refusal in launch, refusal
    # the CFT branch returns before the eager / standard fence launches
    assert launch.index("if (params.use_cft_for_combine)") < launch.index("if (params.eager_pull)")
    assert launch.count("params.early_trigger") >= 2  # eager + standard launches


def test_trigger_placement_and_readiness_guard():
    cu = _src(CU)
    for sig in ("__global__ void moeA2ACombineKernel(", "__global__ void moeA2ACombineEagerKernel("):
        body = _function(cu, sig)
        wait = body.index("cudaGridDependencySynchronize();")
        early = body.index("if (early_trigger)")
        late = body.index("if (!early_trigger)")
        assert wait < early < late, sig
        assert body.count("cudaTriggerProgrammaticLaunchCompletion();") == 2, sig
    eager = _function(cu, "__global__ void moeA2ACombineEagerKernel(")
    # readiness guard: the first warp leaves the poll loop only after all ep_size flags
    assert "bool const done = pending == 0U && (!is_first_warp || seen == all_ranks);" in eager
    assert "fence.acquire.sys" in eager and "__threadfence_block();" in eager
    # missing routes contribute +0.0 like the standard kernel's fill(0.0f)
    assert "? static_cast<float>(raw[p][k][j]) : 0.0f;" in eager
