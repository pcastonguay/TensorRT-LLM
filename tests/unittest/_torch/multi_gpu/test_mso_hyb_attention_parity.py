# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""H3 D0 (review F1): the hybrid target's attention at DP1TP4-EP4 is bitwise the TEP target's at tep4.

One 4-GPU GB300 node, the real Muse-Spark-Open-816B-A42B-NVFP4 checkpoint + its DFlash drafter (K = 7, acceptance
forced to 3 so both runs take the same steps), eager (no CUDA graphs, so the Python hooks see every step), greedy.

1. ``record``: the hybrid target (``TRTLLM_ADPTP_ATTN_TP=4``, ``TRTLLM_MSO_ENABLE_HYB=1``, MNNVL o_proj all-reduce,
   ``modeling_v2=require``) serves three phases: 1 request (8-row decode steps: ``post_attention_hop`` armed, the
   B2 guard passes on ``_group_join``, the 1..8-row ``dense_gemms`` tables, the single-sequence SWA paths),
   2 requests (16 rows: the multi-request paths) and 10 requests (80 rows: ``decode_kv_splits`` on sm103); with S1b
   (``multi_request_post_attention_hop`` in the plan) the 16- and 80-row decode steps arm the wide hop.
   ``mso_hyb_parity_hook`` records every decoder layer's inputs and its attention-side outputs.
2. ``replay``: the TEP target at tep4 (no attention DP) with exactly the hybrid's plan (every lever knob ``on`` for the
   hybrid's levers and ``off`` for the rest), the same phases. Each layer's inputs are replaced by the recorded ones,
   so only the attention sub-layer is compared (the MoEs of the two targets differ by design); every capture --
   ``self_attn`` output (the o_proj partial on hop steps), the residual after the attention join and the pre-FFN-normed
   MoE input -- must be ``torch.equal`` to the record, on every rank and step, context and generation.

Also asserted: same plan, same step sequence (rows, context requests, hop armed), the fused hop ran on every layer of
every 8-row step in both runs and on none of the others, the wide hop (when the plan has it) on every layer of every
9..1024-row decode step and on none of the others, and B2: all 62 hybrid attentions are grouped and carry
``_group_join`` (no TEP attention is grouped).

Needs ``MSO_D0_MODEL`` and ``MSO_D0_DRAFTER`` (skipped otherwise) and 4 GPUs of sm103 or sm107 (on sm107 both runs
set ``MUSESPARK_OPEN_SM107_FUSED_KERNELS=1``; the plan has no ``decode_kv_splits`` there). Optional:
``MSO_D0_WORK`` (record / replay directory; default a pytest tmp dir), ``MSO_D0_AUTOTUNER`` (one autotuner cache both
runs read, so the attention GEMM tactics match), ``MSO_D0_TIMEOUT`` (s per run, default 3600).
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
LAYERS = 62
# (requests, prompt tokens, max new tokens): 8-row, 16-row and 80-row decode steps at K = 7.
PHASES = ((1, 48, 25), (2, 24, 17), (10, 8, 13))

COMMON_ENV = {
    "MUSESPARK_OPEN_ALLREDUCE": "MNNVL",
    "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS": "3",
    "TRTLLM_DFLASH_WINDOWED_CTX_ARENA": "1",
    "NCCL_CUMEM_ENABLE": "1",
    "NCCL_MNNVL_ENABLE": "1",
    "TRTLLM_ENABLE_PDL": "1",
    "TLLM_LOG_LEVEL": "INFO",
}
HYB_ENV = {"TRTLLM_ADPTP_ATTN_TP": "4", "TRTLLM_ADPTP_CHECK": "1", "TRTLLM_MSO_ENABLE_HYB": "1"}
#: The GPUs the hybrid target serves (``engagement.HYB_SMS``; review V5: not sm103 only). On sm107 both runs set
#: ``MUSESPARK_OPEN_SM107_FUSED_KERNELS=1`` (the (107, 4) composition's precondition, review V2), so the hybrid and
#: the TEP tep4 replay run the same built-in kernels.
SERVED_SMS = ((10, 3), (10, 7))
SM107_ENV = {"MUSESPARK_OPEN_SM107_FUSED_KERNELS": "1"}


def llm_kwargs(hyb: bool, model: str, drafter: str) -> dict:
    """The H3 recipes' agg args, with what this test needs: eager, no block reuse, short sequences."""
    return dict(
        model=model,
        backend="pytorch",
        tensor_parallel_size=4,
        moe_expert_parallel_size=4,
        pipeline_parallel_size=1,
        enable_attention_dp=hyb,
        enable_lm_head_tp_in_adp=False,
        allreduce_strategy="NCCL",
        attn_backend="TRTLLM",
        moe_config={"backend": "TRTLLM"},
        cuda_graph_config=None,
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
        speculative_config={"decoding_type": "DFlash", "max_draft_len": 7, "speculative_model": drafter},
    )


def drive(role: str, work: str) -> None:
    """Run one target over the phases (the subprocess body; the hooks live in the MPI workers)."""
    from tensorrt_llm import LLM, SamplingParams

    hyb = role == "record"
    d = Path(os.environ["MSO_D0_DIR"])
    llm = LLM(**llm_kwargs(hyb, os.environ["MSO_D0_MODEL"], os.environ["MSO_D0_DRAFTER"]))
    hooked = sorted(p.name for p in d.glob("hooked_r*"))
    if len(hooked) != 4:
        llm.shutdown()
        raise SystemExit(f"hooks installed on {hooked}, want 4 ranks (sitecustomize did not reach the workers)")
    (d / "GO").write_text("go\n")
    rng = random.Random(20261106)
    out = []
    for n, prompt, new in PHASES:
        prompts = [[rng.randrange(1000, 100000) for _ in range(prompt)] for _ in range(n)]
        params = SamplingParams(max_tokens=new, temperature=0.0, ignore_eos=True)
        res = llm.generate(prompts, params)
        out.append([len(r.outputs[0].token_ids) for r in res])
    (d / "driver.json").write_text(json.dumps({"role": role, "tokens": out}))
    llm.shutdown()


def _run(role: str, work: Path, extra_env: dict, timeout: int) -> None:
    d = work / role
    d.mkdir(parents=True, exist_ok=True)
    site = work / f"site_{role}"
    site.mkdir(exist_ok=True)
    (site / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(HERE)!r})\nimport mso_hyb_parity_hook\nmso_hyb_parity_hook.install()\n"
    )
    env = dict(os.environ)
    for k in list(env):
        if k.startswith(("MUSESPARK_OPEN_LEVER_", "TRTLLM_ADPTP_", "TRTLLM_MSO_")):
            del env[k]
    env.update(COMMON_ENV)
    import torch

    if tuple(torch.cuda.get_device_capability()) == (10, 7):
        env.update(SM107_ENV)
    env.update(extra_env)
    env.update({"MSO_D0_ROLE": role, "MSO_D0_DIR": str(d), "MSO_D0_REF": str(work / "record"),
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


def test_hybrid_attention_bitwise_equals_tep4(tmp_path):
    model, drafter = os.environ.get("MSO_D0_MODEL"), os.environ.get("MSO_D0_DRAFTER")
    if not model or not drafter:
        pytest.skip("MSO_D0_MODEL / MSO_D0_DRAFTER not set (needs the real checkpoint)")
    import torch

    capability = tuple(torch.cuda.get_device_capability()) if torch.cuda.device_count() else None
    if torch.cuda.device_count() < 4 or capability not in SERVED_SMS:
        pytest.skip(f"needs 4 GPUs of {sorted(SERVED_SMS)}, have {torch.cuda.device_count()} of {capability}")
    work = Path(os.environ.get("MSO_D0_WORK") or tmp_path)
    timeout = int(os.environ.get("MSO_D0_TIMEOUT", "3600"))

    _run("record", work, HYB_ENV, timeout)
    rec = work / "record"
    plans = [json.loads((rec / f"plan_r{r}.json").read_text()) for r in range(4)]
    plan = plans[0]["plan"]
    assert all(p["plan"] == plan for p in plans), "hybrid ranks disagree on the plan"
    assert "post_attention_hop" in plan, plan
    # B2: every hybrid attention is grouped and joined by the hop install.
    for p in plans:
        assert p["layers"] == LAYERS and p["adp_grouped"] == LAYERS and p["group_join"] == LAYERS, p
    knobs = {f"MUSESPARK_OPEN_LEVER_{name.upper()}": ("on" if name in plan else "off") for name in plans[0]["levers"]}
    knobs["MUSESPARK_OPEN_LEVER__DEFAULT"] = "baseline"
    (work / "tep_knobs.json").write_text(json.dumps(knobs, indent=1))

    _run("replay", work, knobs, timeout)
    rep = work / "replay"
    tplans = [json.loads((rep / f"plan_r{r}.json").read_text()) for r in range(4)]
    report = {"hyb_plan": plan, "tep_plan": tplans[0]["plan"], "tep_adp_grouped": tplans[0]["adp_grouped"]}
    assert tplans[0]["plan"] == plan, f"TEP plan {tplans[0]['plan']} != hybrid plan {plan}"
    assert all(t["adp_grouped"] == 0 for t in tplans)

    # Same step sequence; the fused hop on every layer of every 8-row step and on no other step; with S1b the wide
    # hop on every layer of every 9..1024-row decode step and on no other step.
    wide = "multi_request_post_attention_hop" in plan
    report["wide_hop"] = wide
    if wide:
        assert all(p.get("wide_hop") for p in plans + tplans), "S1b in the plan but no _wide_hop installed"
    for r in range(4):
        m_h, m_t = _jsonl(rec / f"meta_r{r}.jsonl"), _jsonl(rep / f"meta_r{r}.jsonl")
        key = lambda m: (m["rows"], m["ctx"], m["hop_armed"])
        assert [key(m) for m in m_h] == [key(m) for m in m_t], f"rank {r}: the two runs took different steps"
        for m in m_h + m_t:
            small = m["ctx"] == 0 and m["rows"] <= 8
            multi = wide and m["ctx"] == 0 and 9 <= m["rows"] <= 1024
            assert m["hop_armed"] == (small or multi), m
            assert m["hop_calls"] == (LAYERS if small else 0), m
            assert m.get("wide_calls", 0) == (LAYERS if multi else 0), m
    steps = _jsonl(rec / "meta_r0.jsonl")
    report["steps"] = [(m["rows"], m["ctx"], m["hop_armed"], m.get("wide_calls", 0)) for m in steps]
    assert any(m["ctx"] == 0 and m["rows"] == 8 for m in steps), "no 8-row decode step (hop) ran"
    assert any(m["ctx"] == 0 and m["rows"] > 8 for m in steps), "no multi-request decode step ran"

    summaries = [json.loads((rep / f"summary_r{r}.json").read_text()) for r in range(4)]
    report["summaries"] = summaries
    (work / "parity_report.json").write_text(json.dumps(report, indent=1))
    for s in summaries:
        assert not s["errors"], s["errors"]
        want = len(steps) * LAYERS * 3
        assert s["compared"] == want, (s["rank"], s["compared"], want)
        kinds = "; ".join(f"{k}: {v[1]}/{v[0]}" for k, v in sorted(s["by_kind"].items()))
        print(f"PARITY rank {s['rank']}: {s['equal']}/{s['compared']} torch.equal | {kinds}")
    bad = [(s["rank"], m) for s in summaries for m in s["mismatches"]]
    assert not bad, f"{len(bad)} attention captures differ, first: {bad[:10]}"


if __name__ == "__main__":
    drive(sys.argv[1], sys.argv[2])
