# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""E5 finalize-into-combine, device: the BF16 store into the payload is torch.equal to the built-in finalize + cast.

Both built-in kernels (tile = what the hybrid runs, sparse-slot), EP16-like inputs (on average 1/2 local slot per
token, -1 elsewhere, NaN in the unwritten gemm2 rows), dispatched row counts of the hybrid's decode steps (16 ranks x
1..64 rows per rank) and a context-sized one, plus CUDA-graph replay of the hooked call.
"""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    finalize_combine as fic,
)
from tensorrt_llm._torch.models import modeling_musespark_open as mso

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

HIDDEN, TOP_K, EP = 4096, 8, 16


class _Moe:
    def __init__(self, sparse):
        g = torch.Generator(device="cuda").manual_seed(7)
        self.w = (torch.randn(HIDDEN, device="cuda", generator=g) * 0.1).to(torch.bfloat16)
        self.sparse = sparse

    def finalize(self, gemm2, index, weights, rows):
        return mso.post_expert_norm_combine(
            gemm2, index, weights, self.w, 1e-6, num_tokens=rows, top_k=TOP_K, hidden_size=HIDDEN,
            sparse_slots=self.sparse,
        )


def _inputs(rows, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    local = torch.rand(rows, TOP_K, device="cuda", generator=g) < (1.0 / EP)
    n = int(local.sum())
    index = torch.full((rows, TOP_K), -1, dtype=torch.int32, device="cuda")
    index[local] = torch.randperm(max(n, 1), device="cuda", generator=g)[:n].int()
    gemm2 = torch.full((n + 8, HIDDEN), float("nan"), dtype=torch.bfloat16, device="cuda")
    gemm2[:n] = (torch.randn(n, HIDDEN, device="cuda", generator=g) * 3).to(torch.bfloat16)
    weights = torch.rand(rows, TOP_K, device="cuda", generator=g).to(torch.bfloat16)
    return gemm2, index, weights


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("per_rank", [1, 4, 16, 32, 64, 512])
def test_into_payload_is_bitwise(sparse, per_rank):
    rows = EP * per_rank
    moe = _Moe(sparse)
    for seed in range(3):
        gemm2, index, weights = _inputs(rows, seed)
        ref = moe.finalize(gemm2, index, weights, rows).to(torch.bfloat16)
        out = torch.full((rows, HIDDEN), float("nan"), dtype=torch.bfloat16, device="cuda")
        got = fic.finalize_into(moe, gemm2, index, weights, rows, out)
        torch.cuda.synchronize()
        assert got is out
        assert torch.equal(out, ref), (sparse, rows, seed, (out.float() - ref.float()).abs().max().item())


@pytest.mark.parametrize("sparse", [False, True])
def test_into_payload_under_graph_replay(sparse):
    rows = EP * 16
    moe = _Moe(sparse)
    gemm2, index, weights = _inputs(rows, 11)
    out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    fic.finalize_into(moe, gemm2, index, weights, rows, out)  # warm / compile
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fic.finalize_into(moe, gemm2, index, weights, rows, out)
    for seed in (12, 13):
        g2, i2, w2 = _inputs(rows, seed)
        gemm2.copy_(torch.nn.functional.pad(g2, (0, 0, 0, gemm2.shape[0] - g2.shape[0]), value=float("nan"))[: gemm2.shape[0]])
        index.copy_(i2.clamp(max=gemm2.shape[0] - 1))
        weights.copy_(w2)
        out.fill_(float("nan"))
        graph.replay()
        ref = moe.finalize(gemm2, index, weights, rows).to(torch.bfloat16)
        torch.cuda.synchronize()
        assert torch.equal(out, ref)
