# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Worker-side hooks of ``test_mso_hyb_s1_graph_parity.py`` (H3 S1 review G1: graph-mode D0).

Imported by a generated ``sitecustomize`` in every process of the LLM (``MSO_G1_DIR`` set). Wraps, once their
modules are imported:

* ``PyTorchModelEngine.forward``: after every counted forward (the driver created ``<dir>/GO``; warmup, autotuning
  and capture forwards are skipped) the rank appends one line to ``steps_r<rank>.jsonl``: context / generation
  requests, generation rows (tokens), how many CUDA-graph replays and eager hybrid decode forwards ran inside the step,
  and a blake2b digest of every tensor of the engine's output dict (the target logits, the drafter's tokens ...).
  Equal digests on a step = the whole step's outputs are bitwise equal.
* ``CUDAGraphRunner.replay``: counts replays (a decode step served from a captured graph).
* the hybrid ``DecodeTarget.forward``: counts eager (Python-level) decode forwards.
* ``RowsUnpool.armed``: records every row count S1d armed (at capture: S1d is baked into the graphs) to
  ``armed_r<rank>.json``.
"""

from __future__ import annotations

import hashlib
import importlib.abc
import importlib.machinery
import json
import os
import sys

DIR = os.environ.get("MSO_G1_DIR", "")
ENGINE = "tensorrt_llm._torch.pyexecutor.model_engine"
GRAPHS = "tensorrt_llm._torch.pyexecutor.cuda_graph_runner"
HYB = "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb"
COUNTS = {"replays": 0, "eager_decode": 0}
ARMED = set()


def _rank() -> int:
    from tensorrt_llm._utils import mpi_rank

    return int(mpi_rank())


def _digest(t) -> str:
    import torch

    c = t.detach().contiguous().cpu()
    if c.dtype == torch.bool:
        c = c.to(torch.uint8)
    return hashlib.blake2b(c.view(-1).view(torch.uint8).numpy().tobytes(), digest_size=16).hexdigest()


def _digests(obj, prefix="", out=None):
    import torch

    out = {} if out is None else out
    if isinstance(obj, torch.Tensor):
        out[prefix or "out"] = [_digest(obj), list(obj.shape), str(obj.dtype)]
    elif isinstance(obj, dict):
        for k in sorted(obj, key=str):
            _digests(obj[k], f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _digests(v, f"{prefix}[{i}]", out)
    return out


def _patch_engine(module):
    cls = module.PyTorchModelEngine
    fwd = cls.forward

    def forward(self, batch, *a, **k):
        go = os.path.exists(os.path.join(DIR, "GO"))
        COUNTS["replays"] = COUNTS["eager_decode"] = 0
        out = fwd(self, batch, *a, **k)
        if go and hasattr(batch, "generation_requests"):
            gen = list(batch.generation_requests)
            rec = {
                "ctx": int(batch.num_context_requests),
                "gen": len(gen),
                "gen_ids": sorted(int(getattr(r, "py_request_id", getattr(r, "request_id", -1))) for r in gen),
                "replays": COUNTS["replays"],
                "eager_decode": COUNTS["eager_decode"],
                "out": _digests(out),
            }
            with open(os.path.join(DIR, f"steps_r{_rank()}.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
        return out

    cls.forward = forward


def _patch_graphs(module):
    cls = module.CUDAGraphRunner
    replay = cls.replay

    def wrapped(self, *a, **k):
        COUNTS["replays"] += 1
        return replay(self, *a, **k)

    cls.replay = wrapped


def _patch_hyb_modeling(module):
    cls = module.DecodeTarget
    fwd = cls.forward

    def forward(self, *a, **k):
        import torch

        if not torch.cuda.is_current_stream_capturing():
            COUNTS["eager_decode"] += 1
        return fwd(self, *a, **k)

    cls.forward = forward


def _patch_hyb_moe(module):
    cls = module.RowsUnpool
    armed = cls.armed

    def wrapped(self, rows):
        ARMED.add(int(rows))
        with open(os.path.join(DIR, f"armed_r{_rank()}.json"), "w") as f:
            json.dump(sorted(ARMED), f)
        return armed(self, rows)

    cls.armed = wrapped


PATCHES = {ENGINE: _patch_engine, GRAPHS: _patch_graphs, HYB + ".modeling": _patch_hyb_modeling,
           HYB + ".moe": _patch_hyb_moe}


def install():
    """Patch the four modules when they are imported (no-op unless ``MSO_G1_DIR`` is set)."""
    if not DIR:
        return
    os.makedirs(DIR, exist_ok=True)
    todo = dict(PATCHES)
    for name in list(todo):
        if name in sys.modules:
            todo.pop(name)(sys.modules[name])
    if not todo:
        return

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in todo:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None:
                return spec
            exec_module = spec.loader.exec_module
            patch = todo.pop(name)

            def wrapped(module):
                exec_module(module)
                patch(module)

            spec.loader.exec_module = wrapped
            return spec

    sys.meta_path.insert(0, Finder())
