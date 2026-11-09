# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""E3 group vocabulary head (``hyb/vocab_head.py``) on one 4-GPU node (MPI, 4 ranks = one attention-DP group of 4).

At the Muse Spark Open head geometry (vocab 202048, hidden 8192, BF16) and a non-divisible vocabulary, for decode row
counts 1..512 (the drafter's 7 / 56 rows and the target's 8 / 64 included):

* the installed head's ``[rows, vocab]`` FP32 logits are compared with the built-in replicated ``LMHead`` (same
  ``Linear`` GEMM dispatch on the full weight) widened to FP32: BITWISE is reported per row count (``E3BITWISE``);
  the claim checked is reduction order only: this rank's columns are bitwise its own shard GEMM (layout), its max error
  against the exact FP64 product no larger than the built-in head's, the greedy token
  equal on every row whose top-2 reference gap exceeds that bound;
* the logits are identical on every rank of the group (one checksum all-gathered);
* inside a CUDA graph (captured once per row count, replayed on new inputs with per-rank delays) the head gives the
  eager installed head's bits.
"""

import os
import pickle
import sys
import time
import traceback

import cloudpickle
import pytest
import torch
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor

import tensorrt_llm
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

pytestmark = pytest.mark.threadleak(enabled=False)

WORLD = 4
HIDDEN = 8192
HYB = "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb"
ROWS = (1, 7, 8, 32, 56, 64, 120, 128, 512)


def run_single_rank(world, func, *args):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        return func(world, rank, *args)
    except Exception as exc:
        traceback.print_exc()
        raise RuntimeError(f"rank {rank}: {exc!r}\n{traceback.format_exc()}") from None


def _view(world, rank):
    import importlib

    os.environ["TRTLLM_ADPTP_ATTN_TP"] = "4"
    group_view = importlib.import_module(f"{HYB}.group_view")
    adp = Mapping(world_size=world, tp_size=world, moe_ep_size=world, rank=rank, gpus_per_node=4,
                  enable_attention_dp=True)
    view = group_view.group_mapping(adp)
    group_view.prime_workspace_comm(view)
    return view


def _heads(vocab, device):
    """The built-in replicated head and an installed copy, from one weight every rank builds alike."""
    from tensorrt_llm._torch.modules.embedding import LMHead

    g = torch.Generator(device=device).manual_seed(1234)
    w = (torch.randn(vocab, HIDDEN, device=device, generator=g) * 0.02).to(torch.bfloat16)
    ref = LMHead(vocab, HIDDEN, dtype=torch.bfloat16).to(device)
    head = LMHead(vocab, HIDDEN, dtype=torch.bfloat16).to(device)
    with torch.no_grad():
        ref.weight.copy_(w)
        head.weight.copy_(w)
    del w
    return ref, head


def _x(rows, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(rows, HIDDEN, device=device, generator=g).to(torch.bfloat16)


def _ulp_bf16(t):
    """One BF16 ulp at each value's magnitude (FP32)."""
    a = t.abs().clamp_min(2.0**-126)
    return torch.pow(2.0, torch.floor(torch.log2(a)) - 7)


def run_head(world, rank, vocab):
    import importlib

    vocab_head = importlib.import_module(f"{HYB}.vocab_head")
    view = _view(world, rank)
    device = torch.device("cuda", rank)
    ref, head = _heads(vocab, device)
    text = vocab_head.install(head, view)
    lines = [f"E3INSTALL vocab {vocab}: {text}"]
    comm = MPI.COMM_WORLD
    for rows in ROWS:
        x = _x(rows, 100 + rows, device)
        want = ref(x).float()
        got = head(x)
        torch.cuda.synchronize()
        assert got.dtype == torch.float32 and got.shape == (rows, vocab)
        bitwise = bool(torch.equal(got, want))
        # Layout: this rank's columns are bitwise its own shard GEMM (same op, same shape), on every row count.
        st = getattr(head, vocab_head.MARK)
        own = st["linear_forward"](head, x).float()[:, : st["hi"] - st["lo"]]
        layout = bool(torch.equal(got[:, st["lo"] : st["hi"]], own))
        diff = (got - want).abs()
        rel = float((diff / want.abs().clamp_min(1e-6)).max())
        # Accuracy against the exact product (FP64): the split head must be no less accurate than the built-in one
        # (both are one BF16 rounding of an FP32 accumulation, in some kernel's order).
        exact = (x.double() @ ref.weight.double().t())
        err_got = float((got.double() - exact).abs().max())
        err_want = float((want.double() - exact).abs().max())
        # The model's vocabulary (202048) splits evenly; at an odd synthetic vocabulary the built-in head runs an
        # unaligned-N kernel, so the bound there is one ulp of the largest logit beyond the built-in head's error.
        slack = 0.0 if vocab % world == 0 else float(_ulp_bf16(exact.float()).max())
        within = err_got <= max(err_want, float(_ulp_bf16(exact.float()).max())) * 1.0001 + slack
        top2 = want.topk(2, dim=-1).values
        clear = (top2[:, 0] - top2[:, 1]) > 2 * max(err_got, err_want)
        same_argmax = bool((got.argmax(-1) == want.argmax(-1))[clear].all())
        mism = int((diff != 0).sum())
        csum = float(got.double().sum())
        sums = comm.allgather(csum)
        line = (f"E3BITWISE vocab {vocab} rows {rows}: bitwise {bitwise} layout {layout} mismatches {mism}/{got.numel()} "
                f"max_abs {float(diff.max()):.3e} max_rel {rel:.3e} | max err vs FP64: split {err_got:.3e} built-in {err_want:.3e} "
                f"ok {within} | argmax_clear_equal "
                f"{same_argmax} group_identical {len(set(sums)) == 1}")
        print(f"rank {rank} {line}", flush=True)
        lines.append(line)
        assert layout, f"rows {rows}: gathered columns are not this rank's shard GEMM"
        assert within, f"rows {rows}: the split head is less accurate than the built-in head"
        assert same_argmax, f"rows {rows}: greedy token differs on a row with a clear top-1"
        assert len(set(sums)) == 1, f"rows {rows}: ranks disagree {sums}"
    # CUDA graphs: capture once per row count, replay on new inputs (per-rank delays), compare with eager.
    for rows in (8, 56, 64, 128):
        static_x = _x(rows, 7, device)
        for _ in range(2):
            head(static_x)
        torch.cuda.synchronize()
        comm.Barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = head(static_x)
        for it in range(3):
            new = _x(rows, 1000 * rows + it, device)
            time.sleep(0.01 * ((rank + it) % world))
            static_x.copy_(new)
            graph.replay()
            torch.cuda.synchronize()
            eager = head(new)
            torch.cuda.synchronize()
            assert torch.equal(static_out, eager), f"graph rows {rows} replay {it} differs from eager"
        lines.append(f"E3GRAPH vocab {vocab} rows {rows}: 3 replays torch.equal eager")
        comm.Barrier()
    return lines


@pytest.mark.skipif(torch.cuda.device_count() < WORLD, reason="needs 4 GPUs")
@pytest.mark.parametrize("vocab", [202048, 202051])
def test_group_vocab_head(vocab):
    with MPIPoolExecutor(max_workers=WORLD) as executor:
        results = executor.map(run_single_rank, *zip(*[(WORLD, run_head, vocab)] * WORLD))
        for rank, lines in enumerate(results):
            for line in lines:
                print(f"rank {rank} {line}")
