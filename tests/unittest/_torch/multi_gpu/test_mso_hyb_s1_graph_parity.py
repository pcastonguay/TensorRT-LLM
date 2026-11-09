# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""H3 S1 review G1 (graph-mode D0): with CUDA graphs, S1 on is bitwise S1 off at <= 32 rows per group.

Why not the serve: under the serve's asynchronous arrivals greedy GSM8K is not run-to-run deterministic even with
identical settings (two kill-switch replicates at c8 share 0/400 texts), so a serve pair cannot test a
bitwise claim. Here one GB300 node runs the hybrid target at DP1TP4-EP4 (one group of 4) through the LLM API, CUDA
graphs on, DFlash K = 7 with the acceptance forced to 3 (the step sequence does not depend on the numerics), greedy,
no block reuse, phases submitted as whole batches:

  1 request   -> 8-row decode steps   (S1d, the flashinfer epilogue storing into the multicast slot; 8-row hop)
  2 requests  -> 16-row decode steps  (S1d + S1b wide hop)
  4 requests  -> 32-row decode steps  (S1d publish_copy + S1b)
  16 requests -> 128-row decode steps (positive control: S1d's join vs the built-in Triton join = reduction order)

Runs (each a fresh LLM in a subprocess; one autotuner cache for all): ``on`` (S1 = target default), ``off`` (both kill
switches = S0 composition), ``on2`` (= ``on``, determinism control). ``mso_hyb_graph_parity_hook`` writes, per rank
and counted engine step, the step's request counts, graph replays and a digest of every output tensor.

Asserted: the three runs took the same steps on every rank; every decode step of <= 128 rows replayed a graph and ran
no eager hybrid decode; S1d armed (at capture) for 8/16/32/128 rows in ``on``/``on2`` and never in ``off``;
``on`` == ``on2`` on every step (determinism); ``on`` == ``off`` on every context step and every decode step with
<= 32 rows. The 128-row phase is reported (expected to differ: the class there is reduction order), not asserted.

Needs ``MSO_D0_MODEL`` and ``MSO_D0_DRAFTER`` and 4 GPUs of sm103 / sm107. Optional ``MSO_D0_WORK``,
``MSO_D0_TIMEOUT``. The autotuner cache is the caller's ``TLLM_AUTOTUNER_CACHE_PATH`` (shared by the runs).
"""

from __future__ import annotations

import collections
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
K = 7
# (requests, prompt tokens, max new tokens)
PHASES = ((1, 64, 41), (2, 48, 33), (4, 40, 33), (16, 24, 25))
RUNS = {
    "on": {},
    "off": {"TRTLLM_MSO_DISABLE_HYB_UNPOOL_ROWS": "1", "TRTLLM_MSO_DISABLE_HYB_WIDE_HOP": "1"},
    "on2": {},
}
COMMON_ENV = {
    "MUSESPARK_OPEN_ALLREDUCE": "MNNVL",
    "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS": "3",
    "TRTLLM_DFLASH_WINDOWED_CTX_ARENA": "1",
    "NCCL_CUMEM_ENABLE": "1",
    "NCCL_MNNVL_ENABLE": "1",
    "TRTLLM_ENABLE_PDL": "1",
    "TLLM_LOG_LEVEL": "INFO",
    "TRTLLM_ADPTP_ATTN_TP": "4",
    "TRTLLM_ADPTP_CHECK": "1",
    "TRTLLM_MSO_ENABLE_HYB": "1",
    # sm107: the (107, 4) composition's precondition (review V2), so the hybrid routes there and the built-in joins
    # at <= 32 rows are the cluster boundary (review V6). Inert on sm103 (``fused_kernels_supported``).
    "MUSESPARK_OPEN_SM107_FUSED_KERNELS": "1",
}


def llm_kwargs(model: str, drafter: str) -> dict:
    return dict(
        model=model,
        backend="pytorch",
        tensor_parallel_size=4,
        moe_expert_parallel_size=4,
        pipeline_parallel_size=1,
        enable_attention_dp=True,
        enable_lm_head_tp_in_adp=False,
        allreduce_strategy="NCCL",
        attn_backend="TRTLLM",
        moe_config={"backend": "TRTLLM"},
        cuda_graph_config={"enable_padding": True, "batch_sizes": [1, 2, 4, 16], "max_batch_size": 16},
        custom_tokenizer="musespark_open",
        disable_mm_encoder=True,
        trust_remote_code=True,
        kv_cache_config={
            "dtype": "fp8",
            "enable_block_reuse": False,
            "free_gpu_memory_fraction": 0.6,
            "tokens_per_block": 32,
            "use_kv_cache_manager_v2": True,
            "pool_ratio": [0.05, 0.95],
        },
        max_batch_size=16,
        max_num_tokens=2048,
        max_seq_len=4096,
        enable_chunked_prefill=False,
        modeling_v2="require",
        speculative_config={"decoding_type": "DFlash", "max_draft_len": K, "speculative_model": drafter},
    )


def drive(role: str, work: str) -> None:
    from tensorrt_llm import LLM, SamplingParams

    d = Path(os.environ["MSO_G1_DIR"])
    llm = LLM(**llm_kwargs(os.environ["MSO_D0_MODEL"], os.environ["MSO_D0_DRAFTER"]))
    (d / "GO").write_text("go\n")
    rng = random.Random(20261107)
    out = []
    for n, prompt, new in PHASES:
        prompts = [[rng.randrange(1000, 100000) for _ in range(prompt)] for _ in range(n)]
        res = llm.generate(prompts, SamplingParams(max_tokens=new, temperature=0.0, ignore_eos=True))
        out.append([list(r.outputs[0].token_ids) for r in res])
        (d / f"phase_{len(out)}").write_text(f"{n}\n")
    (d / "driver.json").write_text(json.dumps({"role": role, "tokens": out}))
    llm.shutdown()


def _run(role: str, work: Path, extra_env: dict, timeout: int) -> None:
    d = work / role
    d.mkdir(parents=True, exist_ok=True)
    site = work / f"site_{role}"
    site.mkdir(exist_ok=True)
    (site / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(HERE)!r})\nimport mso_hyb_graph_parity_hook\n"
        "mso_hyb_graph_parity_hook.install()\n"
    )
    env = dict(os.environ)
    for k in list(env):
        if k.startswith(("MUSESPARK_OPEN_LEVER_", "TRTLLM_ADPTP_", "TRTLLM_MSO_")):
            del env[k]
    env.update(COMMON_ENV)
    env.update(extra_env)
    env.update({"MSO_G1_DIR": str(d),
                "PYTHONPATH": os.pathsep.join([str(site)] + [p for p in [env.get("PYTHONPATH")] if p])})
    log = work / f"{role}.log"
    with open(log, "w") as f:
        rc = subprocess.run([sys.executable, str(Path(__file__).resolve()), role, str(work)], env=env, stdout=f,
                            stderr=subprocess.STDOUT, timeout=timeout).returncode
    if rc != 0:
        tail = "".join(open(log, errors="replace").readlines()[-60:])
        pytest.fail(f"{role} run rc={rc}; log {log}:\n{tail}")


def _jsonl(p: Path) -> list:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def _cls(step) -> str:
    if step["ctx"]:
        return "context" if not step["gen"] else "mixed"
    return f"decode{step['gen'] * (K + 1)}"


def test_hybrid_s1_graph_bitwise_le32_rows(tmp_path):
    model, drafter = os.environ.get("MSO_D0_MODEL"), os.environ.get("MSO_D0_DRAFTER")
    if not model or not drafter:
        pytest.skip("MSO_D0_MODEL / MSO_D0_DRAFTER not set (needs the real checkpoint)")
    import torch

    if torch.cuda.device_count() < 4 or torch.cuda.get_device_capability() not in ((10, 3), (10, 7)):
        pytest.skip("needs 4 sm103 / sm107 GPUs")
    work = Path(os.environ.get("MSO_D0_WORK") or tmp_path)
    timeout = int(os.environ.get("MSO_D0_TIMEOUT", "3600"))
    for role, extra in RUNS.items():
        _run(role, work, extra, timeout)

    fails = analyze(work)
    assert not fails, f"{len(fails)} failures, first: {fails[:12]}"


def _compared(step) -> dict:
    """The output digests a step is compared on. On a step with context requests ``new_tokens`` is left out: its
    draft-length columns are not written for the context requests, so it differs between two identical runs
    (``on`` vs ``on2``) while the logits and the drafter outputs agree."""
    return {k: v for k, v in step["out"].items() if not (step["ctx"] and k == "new_tokens")}


def analyze(work: Path) -> list:
    """Compare the three runs' per-step records (pure Python); writes g1_graph_report.json, returns the failures."""
    report = {"runs": list(RUNS), "phases": PHASES, "ranks": {}}
    fails = []
    tokens = {role: json.loads((work / role / "driver.json").read_text())["tokens"] for role in RUNS}
    report["tokens_equal"] = {f"on_vs_{r}": [a == b for a, b in zip(tokens["on"], tokens[r])] for r in ("off", "on2")}
    for rank in range(4):
        steps = {role: _jsonl(work / role / f"steps_r{rank}.jsonl") for role in RUNS}
        armed = {role: (json.loads(p.read_text()) if (p := work / role / f"armed_r{rank}.json").exists() else [])
                 for role in RUNS}
        key = lambda s: (s["ctx"], s["gen"])
        seq = {role: [key(s) for s in v] for role, v in steps.items()}
        rr = {"steps": len(steps["on"]), "armed": armed, "by_class": {}}
        if not (seq["on"] == seq["off"] == seq["on2"]):
            fails.append(f"rank {rank}: the runs took different steps ({[len(v) for v in seq.values()]})")
            report["ranks"][rank] = rr
            continue
        for want in (8, 16, 32, 128):
            for role in ("on", "on2"):
                if want not in armed[role]:
                    fails.append(f"rank {rank} {role}: S1d never armed for {want} rows (armed {armed[role]})")
        if armed["off"]:
            fails.append(f"rank {rank} off: S1d armed for {armed['off']} with the kill switch")
        cls = collections.defaultdict(lambda: collections.Counter())
        for i, s in enumerate(steps["on"]):
            c = _cls(s)
            o, f2, r2 = steps["on"][i], steps["off"][i], steps["on2"][i]
            if c.startswith("decode"):
                for role, x in (("on", o), ("off", f2), ("on2", r2)):
                    if x["replays"] < 1 or x["eager_decode"]:
                        fails.append(f"rank {rank} {role} step {i} {c}: replays {x['replays']} eager {x['eager_decode']}")
            cls[c]["steps"] += 1
            o_c, f2_c, r2_c = (_compared(x) for x in (o, f2, r2))
            cls[c]["on==on2"] += o_c == r2_c
            cls[c]["on==off"] += o_c == f2_c
            if o_c != r2_c:
                fails.append(f"rank {rank} step {i} {c}: on != on2 (not deterministic)")
            rows = s["gen"] * (K + 1)
            if o_c != f2_c and (s["ctx"] or rows <= 32):
                diff = sorted(k for k in o_c if o_c[k] != f2_c.get(k))
                fails.append(f"rank {rank} step {i} {c}: on != off on {diff[:6]}")
        rr["by_class"] = {c: dict(v) for c, v in sorted(cls.items())}
        report["ranks"][rank] = rr
        print(f"G1GRAPH rank {rank}: " + "; ".join(
            f"{c}: on==on2 {v['on==on2']}/{v['steps']}, on==off {v['on==off']}/{v['steps']}" for c, v in
            sorted(cls.items())) + f"; S1d armed on={armed['on']} off={armed['off']}")
    print(f"G1GRAPH tokens equal on vs off per phase {report['tokens_equal']['on_vs_off']}, "
          f"on vs on2 {report['tokens_equal']['on_vs_on2']}")
    report["fails"] = fails
    (work / "g1_graph_report.json").write_text(json.dumps(report, indent=1))
    return fails


if __name__ == "__main__":
    drive(sys.argv[1], sys.argv[2])
