# Porting attention-DP groups to GLM-4.x MoE

Audience: an engineer or coding agent porting the hybrid layout of this branch (attention TP-t inside each
attention-DP group, routed experts EP over all ranks; see [README.md](README.md)) from Muse Spark Open (MSO) to
GLM-4.x MoE (`Glm4MoeForCausalLM`, `tensorrt_llm/_torch/models/modeling_glm.py`).

Read the README first for the design. This file says what you get for free, what you must write, in which order,
how to test it, and how to tell whether it is worth deploying. Items marked **verify** are GLM facts this guide
did not check against a GLM checkpoint; confirm them before relying on them.

## TL;DR

1. Everything in `adp_groups.py`, `Attention`, the KV managers, the executor, the routers, the disaggregated
   transceiver and CUDA-graph handling is model-agnostic: set `TRTLLM_ADPTP_ATTN_TP=t` and it applies to GLM.
2. You must write three GLM-specific pieces: (a) remove the "attention DP needs no attention all-reduce" shortcut
   in `Glm4DecoderLayer` (also inherited by `Glm4MTP`); (b) a MoE row slice in the GLM MoE forward (each rank
   sends `1/t` of the group's rows through router + shared expert + routed experts, then the group all-gathers);
   (c) a leader copy of MTP drafts and accepted tokens in `MTPWorker`. Plus a one-line KV-dup TP fix in
   `Glm4WeightLoader`.
3. Without (a) you get silent garbage (partial sums) unless the `Attention` guard catches it (it raises). Without
   (b) every token is processed t times by the experts (correct but slow, and the MoE token counts are wrong for
   the dispatch). Without (c) ranks of a group can verify different drafts and the lockstep check raises.
4. Validate in order: CPU tests -> 4-GPU collectives test -> generation-only "ruler" with forced acceptance and
   the lockstep check on -> GSM8K paired against TEP -> disaggregated smoke.
5. Before investing in kernels, run the step-time model below: the hybrid only wins at moderate users per GPU
   with large per-group batches, and the context side dilutes generation-only gains.

## 1. What is model-agnostic (reuse as is)

| Piece | Where | Notes for GLM |
|---|---|---|
| Group geometry, routing helpers, lockstep signature, refusals | `tensorrt_llm/_torch/adp_groups.py` | none |
| Attention sub-mappings (TP-t over the group) + guards | `_torch/attention/attention.py` (`Attention.__init__`, `Attention.forward`) | `Glm4Attention` (`QKNormRoPEAttention`) and `Glm4AirAttention` derive from `Attention`, so they pick it up. Requires `num_key_value_heads % t == 0` and `num_attention_heads % t == 0` (**verify** for your checkpoint; e.g. 8 KV heads allows t = 2, 4, 8) |
| KV head geometry | `_torch/model_config.py`, `pyexecutor/_util.py` (`KvCacheCreator`), `pyexecutor/resource_manager.py` (`KVCacheManager`), `pyexecutor/kv_cache/kv_cache_manager_v2.py` | GLM-4.x MoE uses standard GQA (no MLA) (**verify**), so the V1/V2 managers apply directly |
| Executor: group routing, admission, leader-only responses, lockstep check, explicit `attention_dp_rank` = group index | `pyexecutor/py_executor.py` | none |
| Group-safe routers | `pyexecutor/scheduler/adp_router.py` | use `DefaultADPRouter`, `ConversationAwareADPRouter` or `KVCacheAwareADPRouter` |
| KV-dup TP in the generic loader | `models/modeling_utils.py` (`_load_weights_impl`), `models/checkpoints/base_weight_mapper.py` | GLM has its own loader, see 2.4 |
| Disaggregated transfer into groups | `disaggregation/native/rank_info.py`, `disaggregation/transceiver.py`, `disaggregation/kv_cache_transceiver.py`, `distributed/communicator.py` | needs PYTHON runtime + NIXL backend + MPI |
| CUDA graphs | none needed | the ranks of a group have identical batches, so ADP graph padding agrees |
| MoE all-to-all options | `cpp/.../moeAlltoAllKernels.cu`, `thop/.../moeAlltoAllOp.cpp`, `_torch/moe/fused_moe/communication/` | apply to any MoE that uses the NVLink one-sided all-to-all; validate bitwise on GLM shapes before turning on |

## 2. What is MSO-specific and must be redone for GLM

### 2.1 The attention all-reduce shortcut (review item B1) -- required for correctness

`Glm4DecoderLayer.__init__` sets

```python
self.disable_attn_allreduce = (
    self.fusion_config.PRE_MOE_FUSION
    or self.fusion_config.PRE_MLP_FUSION
    or self.mapping.tp_size == 1
    or self.enable_attention_dp
)
```

and `forward` passes `AllReduceParams(enable_allreduce=not self.disable_attn_allreduce)` to the attention. Under
groups the heads are split over the group, so the o_proj output is a partial sum and must be all-reduced over the
group. Fix exactly as this branch fixed `Qwen3DecoderLayer` / `LlamaDecoderLayer`:

```python
from .. import adp_groups
...
    or (self.enable_attention_dp and not adp_groups.is_grouped(self.mapping))
```

Under ADP the fusion flags are already off (`self.enable_fusion &= not self.enable_attention_dp`), so the plain
attention all-reduce over the group's sub-mapping runs. `Glm4MTP` subclasses `Glm4DecoderLayer`, so the MTP layer
gets the fix too; check that `Glm4MTP.__init__` does not re-set the flag (**verify**). The `Attention.forward`
guard raises if any path still disables the reduce under groups, so a missed site fails loudly.

Also audit every other `enable_attention_dp` / `use_dp` site in `modeling_glm.py` and in the DeepSeek-V3 helpers
it imports (`DeepseekV3Gate`, `DeepseekV3MTPHead`, `moe_reduce_add_shared_output`). At the time of writing they
are (line numbers approximate):

| Site | What it does under ADP | Under groups |
|---|---|---|
| `Glm4WeightLoader` (`tp_size = 1 if enable_attention_dp else tp_size`, KV head duplication) | no KV-dup split | must use `adp_groups.attn_tp_size(mapping)` (2.4) |
| `Glm4MoE.__init__` (`self.use_dp`) | MoE output not all-reduced (the combine already reduced it) | stays correct with the row slice (2.2) |
| `Glm4MoE.compute_routed_output` (`use_dp_padding` on sm120 only) | pads to `max(all_rank_num_tokens)` | must see the slice widths (2.2) |
| `Glm4DecoderLayer` (`enable_fusion &= not enable_attention_dp`) | fusions off | keep off |
| `Glm4DecoderLayer.disable_attn_allreduce` | skip attention all-reduce | **B1, fix (above)** |
| `Glm4DecoderLayer._compute_mlp_tp_size` (`mlp_tp_size = 1` under ADP) | dense MLP replicated | correct as is (rows are identical across the group); optional optimization: shard it over the group, like E2 did for the MSO drafter MLP |
| `Glm4MTP` (`eh_proj` replicated under ADP) | replicated | correct as is |

### 2.2 The MoE row slice -- required for performance and for correct dispatch counts

After attention the t ranks of a group hold identical rows. MSO's `MuseSparkOpenMoE._forward_group_rows` sends
only this rank's `1/t` slice through the whole MoE block and all-gathers the result over the group. For GLM the
natural place is `Glm4MoE.forward` (or `Glm4DecoderLayer.forward_MoE`, which passes
`all_rank_num_tokens=attn_metadata.all_rank_num_tokens` explicitly). Sketch:

```python
# Glm4MoE.__init__
self._adp_group_tp = adp_groups.group_attn_tp(self.mapping)
self._adp_group_mapping = (adp_group_mapping(self.mapping, self._adp_group_tp)
                           if self._adp_group_tp > 1 else None)

# Glm4MoE.forward
if self._adp_group_tp > 1 and not _group_slice:
    t = self._adp_group_tp
    rows = hidden_states.shape[0]
    start, stop, width = adp_groups.row_slice(rows, t, adp_groups.attn_tp_rank(self.mapping))
    local = hidden_states[start:stop]
    if stop - start < width:                       # zero-pad the last slices
        local = torch.cat([local, local.new_zeros(width - (stop - start), *local.shape[1:])])
    out = self.forward(local.contiguous(), None,   # see hidden_states_fp4 note below
                       all_rank_num_tokens=adp_groups.sliced_rank_tokens(all_rank_num_tokens, t),
                       final_all_reduce_params=final_all_reduce_params,
                       do_finalize=True, lora_params=lora_params, _group_slice=True)
    out = allgather(out.contiguous(), self._adp_group_mapping, dim=0)
    return out[:rows]
```

Points to get right:

- **Slice before the router and the shared expert, gather after the add.** Every step of the GLM MoE block must be
  row-wise for this to be exact: `DeepseekV3Gate` routing (grouped top-k with expert bias) is per token; the
  shared expert is a dense MLP per token; the top-k weighted sum and the shared + routed add are per token
  (**verify** there is no cross-token op, e.g. a batch-level load-balancing term at inference). Then the slice is
  the same function and only GEMM M changes (reduction order).
- **`all_rank_num_tokens`** must be the per-rank slice widths (`adp_groups.sliced_rank_tokens`) for the call:
  the EP dispatch sizes its buffers from it, and `use_dp_padding` pads to its max. MSO rewrote
  `attn_metadata.all_rank_num_tokens` and restored it in a `finally`; GLM passes it as an argument, which is
  simpler. Check every other consumer of per-rank token metadata in the fused MoE backend you use
  (`all_rank_max_num_tokens`, chunking thresholds) (**verify**).
- **`hidden_states_fp4`**: under ADP `PRE_MOE_FUSION` is off, so it should be `None`; if a path pre-quantizes,
  slice it the same way (**verify**).
- **`do_finalize=False`** is asserted off under ADP already; keep the finalize-in-MoE path.
- **Pad rows** (rows not divisible by t: context / mixed steps) are zeros; they route by expert bias, cost expert
  capacity, and are dropped after the gather. With MTP generation steps, rows per request = 1 + draft length, so
  decode-only steps divide by t when the per-group request count does; do not rely on it.
- **The gather mapping** is the plain TP-t mapping over the group's consecutive ranks
  (`modeling_musespark_open.adp_group_mapping`: `Mapping(world_size, rank, gpus_per_node, tp_size=t,
  pp_size=world_size // t)`); reuse it (move it next to `adp_groups` if you prefer a shared helper).
- **Leading dense layers** (`first_k_dense_replace`, **verify**) have no MoE; they need no slice.

Do not port the MSO fast target (`..._sm_103__hyb`), pool/unpool, S1b/S1d, E3/E5/E9, glue or D1/D2: they
depend on MSO's TEP modeling_v2 kernels and shapes. Port their ideas later if the profile says so (section 5).

### 2.3 MTP drafts: leader copy (review item M1) -- required for lockstep

GLM uses MTP speculative decoding (`Glm4MTP`, one-model `MTPWorker` in `_torch/speculative/mtp.py`). The t ranks
of a group run the MTP layers and the LM head on the same rows, but replicated GEMMs are autotuned per rank, so a
logit tie can produce different drafts on different ranks; at temperature > 0 the sampled target tokens can also
differ. The group must verify one set of drafts. Port `DFlashWorker._group_leader_copy`
(`_torch/speculative/dflash.py`) to `MTPWorker`:

- build the group mapping in `MTPWorker.__init__` (None when not grouped);
- after the draft tokens of a step are final, replace them with the leader's rows (one `allgather` over the group,
  keep the first `n` rows);
- after `MTPWorker.sample_and_accept_draft_tokens`, do the same for the accepted tokens and the accepted-count
  tensor, in place, before anything consumes them;
- if a rejection-sampling path keeps `draft_probs`, copy the proposal state too, before it is written.

It costs a few KB per step, is one NCCL op per tensor list, and is CUDA-graph capturable. Non-leader ranks adopt a
valid result of the same computation, so it is lossless. The lockstep check (`TRTLLM_ADPTP_CHECK`, on by
default) is your detector: any divergence raises with the group and the per-rank signatures.

### 2.4 Weight loading

`Glm4WeightLoader` computes the KV-head duplication factor with `tp_size = 1 if enable_attention_dp else
tp_size`. Under groups use `adp_groups.attn_tp_size(self.model_config.mapping)` (this branch made the same change
in `modeling_utils._load_weights_impl` and `BaseWeightMapper._tp_size`). It matters when `num_key_value_heads < t`
(**verify** for the MTP layer too).

### 2.5 Things GLM does not need

- modeling_v2 routing (`musespark_open/routing.py`, the `sm_107__dep` skeleton): GLM runs the built-in model.
- MSO vision tower changes.
- The DFlash drafter KV layout in `KvCacheCreator` (MTP layers use the target's KV geometry; **verify** the MTP
  KV layers are sized by the same `attn_tp_size`).

## 3. Step-by-step plan

1. **Branch** from this branch's tip. Run the existing CPU tests to get a baseline (section 4).
2. **B1 fix** in `Glm4DecoderLayer.__init__` (2.1). Add a test case to a copy of
   `tests/unittest/_torch/executor/test_adptp_review.py` that builds `Glm4DecoderLayer` (and `Glm4MTP`) on a
   grouped mapping and asserts the attention all-reduce stays on, and stays off under plain ADP.
3. **Weight loader** fix (2.4).
4. **MoE row slice** in `Glm4MoE` (2.2). Copy `tests/unittest/_torch/executor/test_adptp_mso.py` to
   `test_adptp_glm.py`: simulate a group of t ranks on CPU (fp32), check that slice + gather equals the full block
   on all rows (including the shared expert), that `all_rank_num_tokens` seen by the experts equals
   `sliced_rank_tokens`, that pad rows are dropped, and that the stock path is untouched with the switch unset.
5. **MTP leader copy** in `MTPWorker` (2.3). Test it like `DFlashWorker._group_leader_copy` in
   `test_adptp_review.py` (simulated group gather on CPU), plus a GPU case in a copy of
   `tests/unittest/_torch/multi_gpu/test_adptp_groups_gpu.py`.
6. **KV geometry** test: copy `tests/unittest/_torch/executor/test_adptp_kv_geometry.py` with GLM head counts; a
   grouped rank must equal a TEP-t rank.
7. **Reuse unchanged**: `test_adptp_groups.py`, `test_adptp_executor.py`,
   `tests/unittest/disaggregated/test_adptp_disagg.py` (adapt head counts if they assert GLM shapes).
8. GPU validation (section 4), then performance work (section 5).

## 4. Validation sequence

Run in this order; do not skip to accuracy before lockstep is clean.

1. **CPU**: the tests above. `test_adptp_groups.py` runs without torch: `python3 -m unittest
   tests/unittest/_torch/executor/test_adptp_groups.py`.
2. **4-GPU collectives**: `tests/unittest/_torch/multi_gpu/test_adptp_groups_gpu.py` (leader copy and the o_proj
   group all-reduce at t = 2 and t = 4, eager and graph replay), plus your MTP leader-copy case.
3. **Generation-only ruler** (aggregated, decode-dominated, CUDA graphs on, forced acceptance length so the arms
   do the same work, `TRTLLM_ADPTP_ATTN_TP=4`, `TRTLLM_ADPTP_CHECK=1`, NCCL all-reduce, no
   `attention_dp_config` balancing): DP1TP4-EP4 vs DEP4, then DP2TP4-EP8 vs DEP8 and TEP8 at a few concurrencies.
   Pass: the server comes up, thousands of iterations with zero lockstep divergences, a switch-off arm reproduces
   the DEP numbers, and per-user step rate is recorded per arm.
4. **Accuracy**: full GSM8K (greedy, natural acceptance length), paired in the same job and on the same nodes
   against TEP. Pass: accuracy difference inside the paired 95 % CI (McNemar), acceptance-length ratio >= 0.99,
   lockstep clean. GSM8K is near ceiling, so it is weak against rare-step faults; a per-layer parity test of the
   attention outputs against TEP-t (as `test_mso_hyb_attention_parity.py` does for MSO) is the stronger check if
   you can build one.
5. **Disaggregated smoke**: TEP4 context server(s) -> DP2TP4-EP8 generation with
   `transceiver_runtime: PYTHON`, `backend: NIXL`. Pass: no lockstep failure or refusal, no transfer errors, one
   group-mode transceiver init line per generation rank, benchmark errors about zero; then compare per-request
   transfer time and TTFT p90 against a DEP generation side.

## 5. Is it worth it for GLM?

### 5.1 What the hybrid trades

Versus TEP-n (TP over the whole instance) the hybrid replaces "every rank reads a TP shard of every expert" with
"every rank reads only its own experts" plus two latency-bound all-to-all barriers per MoE layer and a group
all-gather. Versus DEP it cuts per-rank KV and attention work by t (each rank holds `1/t` of the KV heads) at the
cost of an o_proj all-reduce per layer over t ranks. On GB300 for MSO (about 60 MoE layers) the measured pieces
were:

- all-to-all: about 1.8-2.0 ms per step at any density; the floor is round-trip latency (about 8.6 us per
  round of pure flag protocol plus about 6 us once there is payload), not bytes;
- slowest-rank (skew) wait inside the combine: about 0.5-0.7 ms per step after static placement and tactic pins;
- expert time saved versus TEP4: 3.0-4.5 ms per step.

### 5.2 Step-time model (re-apply with GLM numbers)

The instance runs in lockstep: every MoE layer is a rendezvous, so a step costs the heaviest group plus the
slowest EP rank.

```
step_hyb(B) = [ T_hyb(n) + KV(heaviest group) - KV(balanced) + c_row * (max_rows - mean_rows) ] * s_served
n           = B / G                       users per group
rows        = users * (1 + draft_len)     speculative rows
KV(group)   = sum_i ctx_i * kv_bytes_per_token / (t * e_kv * HBM_BW)
step_TEP(B) = [ T_TEP(B) + sum_i (ctx_i - ctx_ref) * kv_cost_TEP ] * s_served
```

Inputs to measure for GLM: generation-only step tables `T_hyb(n)` and `T_TEP(B)` with real routing (not uniform
synthetic routing), KV bytes per token, HBM bandwidth and an efficiency factor, a per-row cost `c_row`, rows per
user, and a served-versus-generation-only factor `s_served`. MSO GB300 values for scale: `c_row` = 0.37 us/row,
`e_kv` = 0.74, `s_served` = 1.11.

For structural what-ifs (wider EP, placement), model the expert phase per layer as the **max over ranks** of
`c + a * active_experts + b * tiles` and calibrate on measured rank-mean time and measured skew; do not assume a
uniform speed-of-light fraction (most of the hybrid's overhead is additive and independent of EP width).

### 5.3 Rules of thumb from MSO

- **Users per group decide it.** Per-user rate versus a same-job TEP4: about 0.85x at 0.5 users/GPU, 0.99x at 1,
  1.1-1.17x at 2-8. At low density the fixed barrier latency and skew dominate.
- **The context side dilutes the gain.** In an end-to-end disaggregated simulation on agentic multi-turn traces,
  generation-only per-GPU gains of 1.3-1.65x shrank to a few percent end to end where many context GPUs were
  needed per generation GPU. Multiply the generation-only gain by the generation share of total GPUs in the best
  TEP disaggregated configuration at your interactivity target before deciding.
- **Every winning simulated configuration needed large per-group batches** (32 users per group); capped at 16 per
  group the gain disappeared. At high interactivity (small batches) TEP wins.
- **t = 8 groups** (DP2TP8) were worse than DP4TP4 in the useful density range on MSO: a TP8 group holds twice the
  rows at equal users per GPU, so every replicated per-row cost doubles.
- **Audit what silently became replicated under attention DP.** On MSO the drafter MLP, the LM heads and the
  sampler / top-k were replicated on every rank and each cost more than the MoE gain until sharded over the group.
  For GLM, inventory: the dense leading layers' MLP (replicated under ADP), the MTP layer(s), the LM head, the
  sampler.
- **Row-proportional kernels move windows.** The router sees `1/t` of the rows under groups; small-M kernels may
  newly qualify (a win on MSO) or fall out of tuned tables.
- **Tune expert GEMM tactics on real routing and judge by the lockstep max, not the rank mean.** On MSO the
  autotuner's uniform synthetic routing picked tiles worth 1.5-1.9 ms per step.
- **Static expert placement** fitted on traffic that matches the deployment helped (0.8-1.1 ms per step on MSO);
  hot-expert replicas / EPLB did not, because with weight-read-bound experts a replica costs a full weight read on
  another rank. Refit per EP size and per workload.
- **GLM has shared experts** (**verify** `n_shared_experts`); MSO has none. The shared expert is independent work
  that can overlap the dispatch / combine wait; that is an opportunity MSO did not have.
- **Micro-benchmarks of latency-bound kernels often do not survive in situ.** Confirm every lever with an A/B in
  the same job and nodes, with a TEP arm.

### 5.4 Alternative architecture: twin TEP servers sharing one EP MoE

Instead of grouping inside one attention-DP server, run R unmodified TEP-t generation servers (each with its own
executor, scheduler, KV cache, CUDA graphs, drafter, LM head and disaggregated receiver) and replace only the MoE
middle of every layer: each rank sends its `1/t` row slice through one shared EP-(R*t) expert layer spanning all
servers, then all-gathers back inside its TP group. Shared: expert weights and the all-to-all. Separate:
everything else; the frontend sees R ordinary TEP servers.

Why it can beat attention-DP groups: it keeps every TEP-path optimization (drafter, head, sampler, fused hops)
instead of re-porting each one under a group view, and disaggregated transfer and KV-aware routing reuse the TEP
paths unchanged.

Main risks: every MoE call must pair one-to-one across servers (warmup, autotuning and graph capture included,
and an idle server must keep running MoE-only idle steps or the busy one deadlocks); all ranks need one static
receive cap; the communicators must be shared across what are otherwise separate servers; a crash on any rank
takes down all servers; it still pays the all-to-all floor. Numerics change only by sum order.

## 6. Pitfalls checklist

- [ ] Every decoder layer used by the target **and** the drafter / MTP layers keeps the attention all-reduce
      under groups (`Attention` guard raises otherwise).
- [ ] The MoE dispatch sees slice widths, not group widths; restore any metadata you rewrite.
- [ ] Pad rows are dropped after the gather.
- [ ] Drafts, accepted tokens (and any proposal state) are leader-copied before use.
- [ ] Router is group-safe; no KV connector; disaggregated side uses PYTHON + NIXL.
- [ ] `TRTLLM_ADPTP_CHECK` stays on until accuracy and disaggregated runs pass.
- [ ] Iteration statistics are t times too high under groups (known gap); use client-side metrics.
- [ ] Levers keyed by small row counts barely run in serving tests because graph batches pad to the world max;
      give them a dedicated low-concurrency or graph-mode parity test.
- [ ] Prefill / mixed steps under groups need their own accuracy check (an earlier port failed GSM8K on a
      grouped prefill variant); measure generation-only or disaggregated generation first.
