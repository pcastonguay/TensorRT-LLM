# Attention-DP groups (hybrid DPxTPt attention, EP MoE over all ranks)

This branch adds an opt-in "hybrid" parallel layout for MoE models in the PyTorch backend:

- the world (`tp_size` ranks, attention DP on) is split into **G = tp_size / t attention-DP groups** of
  **t consecutive ranks**;
- **attention runs tensor-parallel (TP-t) inside each group**: each rank holds `num_heads / t` query heads and
  `num_kv_heads / t` KV heads, and the attention output projection all-reduces over the group;
- **the routed experts stay expert-parallel over every rank** (EP = tp_size), exactly as in plain attention DP
  (DEP).

Shapes are written `DP{G}TP{t}-EP{G*t}`, for example DP2TP4-EP8, DP4TP4-EP16, DP8TP4-EP32. With `t = 1` this is
plain attention DP (DEP); with `G = 1` the attention is TEP-like (TP over all ranks) while the experts are EP.

Why: compared with DEP, each rank holds `1/t` of the KV heads and the attention weights, so per-rank KV capacity
and attention cost look like a TP-t (TEP-t) rank; compared with TEP, the experts are spread over all ranks (each
rank reads only its own experts' weights, not a TP shard of every expert). Whether that wins is workload
dependent; see "When is it worth it" below and in [PORTING_TO_GLM.md](PORTING_TO_GLM.md).

Everything is **default off**. With `TRTLLM_ADPTP_ATTN_TP` unset (or `1`) every changed expression reduces to the
stock one; the CPU tests check this site by site.

## Layers in this branch

| Layer | What | Model-agnostic? |
|---|---|---|
| H0 | Generic grouped layer: `adp_groups.py`, `Attention` sub-mappings, KV head geometry, executor routing over groups, lockstep check, leader-only responses, group-safe routers | Yes |
| H1 | Muse Spark Open (MSO) adaptation: MoE row slice + group all-gather, vision tower reduce, KV-dup TP in weight loading, modeling_v2 routing keeps the built-in model | Pattern only |
| Review fixes | Drafter decoder layers keep the attention all-reduce under groups (B1), leader copy of drafts and accepted tokens (M1), refusals of unsupported combinations (M2) | Yes (pattern for other decoder layers) |
| H4 | Disaggregated serving: KV transfer from TP-t context servers into grouped generation servers (Python transceiver, NIXL) | Yes |
| H3 | MSO-only fast modeling_v2 target `..._sm_103__hyb`: the TEP target's attention fast paths per group on a group mapping view, built-in EP MoE | No (MSO-specific) |
| E*/D*/glue/placement | MSO hybrid levers on top of H3 (all opt-in) | No |
| MoE A2A | NVLink one-sided all-to-all kernel options (fold prepare, in-dispatch NVFP4 quant, eager combine), all opt-in | Yes (any EP MoE on that all-to-all) |
| sm_107 DEP skeleton | `..._sm_107__dep` target skeleton; carried because the hybrid routing calls its engagement helpers | No |

Stage and review labels (H0, S1d, E3, D1, B1, M1, ...) in comments and commit subjects are development
bookkeeping; the glossary at the end of this file says what each one refers to.

## How to enable

Generation server (aggregated or disaggregated generation side):

```bash
export TRTLLM_ADPTP_ATTN_TP=4          # t: attention TP ranks per attention-DP group (must divide tp_size)
# export TRTLLM_ADPTP_CHECK=1          # lockstep signature check; ON by default in group mode, 0 skips it
```

LLM API / `trtllm-serve` options (unchanged names):

```yaml
tensor_parallel_size: 16               # world = G * t
moe_expert_parallel_size: 16           # experts EP over every rank
enable_attention_dp: true              # required: groups only apply under attention DP
# attention_dp_config balancing: not validated under groups (leave off)
```

Requirements and refusals in group mode:

- attention DP on, `t` divides `tp_size`, `moe_tp_size == 1`, `pp == cp == 1`;
- the ADP router must be group-safe: `DefaultADPRouter`, `ConversationAwareADPRouter` or `KVCacheAwareADPRouter`
  (`adp_groups.GROUP_SAFE_ROUTERS`); others are refused at executor init;
- refused: KV connector (e.g. Mooncake store connector), `enable_lm_head_tp_in_adp`, prefill sequence parallelism
  in the MSO MoE, the C++ KV cache transceiver;
- disaggregated generation side: `cache_transceiver_config.transceiver_runtime: PYTHON` and `backend: NIXL`, MPI
  (not Torch/Ray) distributed backend;
- a malformed `TRTLLM_ADPTP_ATTN_TP` raises (fail fast) instead of falling back.

MSO fast target (optional, MSO only): `TRTLLM_MSO_ENABLE_HYB=1` on sm_103 with `t = 4` and `G in {1, 2, 4}`
(`TRTLLM_MSO_DISABLE_HYB=1` wins). Without it the built-in model runs the grouped layout.

## Design

### H0: the generic grouped layer

`tensorrt_llm/_torch/adp_groups.py` (pure Python, no torch import) is the single source of truth. Every site asks
it instead of reading `mapping.enable_attention_dp` directly:

| Helper | Meaning (stock answer when the switch is unset) |
|---|---|
| `requested_attn_tp`, `group_attn_tp(mapping)`, `is_grouped(mapping)` | t, or 1 |
| `attn_tp_size(mapping)` | attention TP of this rank: `tp_size` without ADP, `1` under plain ADP, `t` when grouped |
| `attn_tp_rank(mapping)` | rank inside the group |
| `dp_size(mapping)`, `dp_rank(mapping)` | number of groups / group index (stock: `tp_size` / `tp_rank`) |
| `is_group_leader(mapping)` | rank 0 of its group |
| `group_tp_ranks`, `group_world_ranks` | ranks of a group |
| `route_states`, `collapse`, `expand` | per-rank router state -> one state per group (re-keyed 0..G-1) and back |
| `row_slice(rows, t, r)`, `sliced_rank_tokens` | this rank's 1/t row slice of the group's rows, and the per-rank token counts the MoE dispatch must see |
| `batch_signature`, `diverged_groups`, `check_enabled` | lockstep check |
| `router_mismatch`, `unsupported_with_groups`, `topology_mismatch` | refusals |
| `attention_shard` | KV shard key for content shared across workers |
| `group_dp_target` | validates an explicit `attention_dp_rank` (a group index in group mode) |

Sites changed (all reduce to stock when the switch is unset):

- **Attention** (`_torch/attention/attention.py`): under groups `dp = tp / t`, attention `tp = t`, and the qkv /
  o_proj sub-mappings are plain TP over the group, so `o_proj` all-reduces over the group's t ranks. Guards:
  building attention with `reduce_output=False`, or calling it with `AllReduceParams(enable_allreduce=False)`,
  raises under groups (the heads are split, a skipped reduce returns partial sums). A fused join that reduces
  the partial itself can set `Attention._group_join` after checking its ranks are the o_proj group (used by the
  MSO fast target only).
- **KV head geometry**: `ModelConfig` bindings, `KvCacheCreator` (dummy requests per group, block share per group,
  layer-spec heads, DFlash drafter KV layout) in `pyexecutor/_util.py`, `KVCacheManager` (V1) in
  `resource_manager.py`, and `KVCacheManagerV2` (`kv_head_tp_size`, static size) all use
  `adp_groups.attn_tp_size`. A grouped rank's KV geometry equals a TEP-t rank's.
- **Weight loading**: KV-head duplication (`modeling_utils._load_weights_impl`, `BaseWeightMapper._tp_size`) uses
  the group's attention TP (matters when a model or drafter has fewer KV heads than t).
- **Executor** (`pyexecutor/py_executor.py`):
  - the ADP router routes over `adp_groups.route_states` (one state per group); every rank of a group reads its
    group's assignment, so the t ranks schedule the same requests;
  - admission capacity and benchmark fill caps count groups;
  - only the group leader contributes responses (every rank still enters the gather collective);
  - lockstep: the per-step ADP batch-size all-gather (`_can_queue`) also carries a signature of
    (request id, tokens, last token) per rank; ranks of one group that diverge raise immediately
    (`TRTLLM_ADPTP_CHECK=0` skips the check);
  - `scheduling_params.attention_dp_rank` is a group index; out-of-range values are dropped to load balancing
    with a warning (`_check_group_dp_targets`);
  - refusals at init: non-group-safe routers, KV connectors, transceivers that do not declare
    `supports_adp_groups`.
- **Routers** (`pyexecutor/scheduler/adp_router.py`): `KVCacheAwareADPRouter` collapses its prefix tables to one
  per group; the conversation-aware router already keys by route-state position (= group index).
- **CUDA graphs**: no change. ADP graph padding is agreed over all ranks and the ranks of a group have identical
  batches, so they pad alike; the group all-gathers are single NCCL ops and capturable.

### Review fixes (apply to any model)

- **B1, "attention DP needs no attention all-reduce" shortcut.** Decoder layers that skip the attention
  all-reduce whenever `enable_attention_dp` is set return partial sums under groups. Fixed in
  `Qwen3DecoderLayer` (the MSO DFlash drafter backbone), `LlamaDecoderLayer` and `Llama4DecoderLayer`
  (`needs_tp_reduce = adp_groups.attn_tp_size(mapping) > 1`, and `... and not adp_groups.is_grouped(mapping)` on
  the skip conditions). The `Attention` guards above turn any remaining instance into a loud error.
- **M1, rank-divergent drafts.** The ranks of a group run the drafter on the same rows, but replicated GEMMs are
  autotuned per rank, so drafts can differ by a tie. `DFlashWorker._group_leader_copy`
  (`_torch/speculative/dflash.py`) all-gathers over the group and every rank keeps the leader's rows, for the
  drafts (argmax path and the DFlash 2 sampled proposal + candidate ids, before `draft_probs` is written) and for
  the accepted tokens. A few KB per step, one NCCL op, CUDA-graph capturable.
- **M2, unsupported combinations** are refused at executor init (`adp_groups.unsupported_with_groups`).

### H1: MSO MoE row slice

The ranks of a group hold identical rows after attention (the o_proj all-reduce makes them bitwise equal). If
every rank sent all group rows into the EP MoE, each token would be processed t times. Instead
`MuseSparkOpenMoE._forward_group_rows` (`_torch/models/modeling_musespark_open.py`):

1. takes this rank's `1/t` row slice (`adp_groups.row_slice`), zero-padding the last slices when rows do not
   divide by t;
2. runs the stock MoE block on the slice (router, pool, experts EP over all ranks, finalize, unpool) with
   `attn_metadata.all_rank_num_tokens` temporarily replaced by `adp_groups.sliced_rank_tokens` (restored in a
   `finally`);
3. all-gathers the outputs over the group (`adp_group_mapping`: plain TP-t mapping over the group's consecutive
   ranks) and drops the pad rows.

Every step of the MSO MoE block is row-wise, so this is the same function; only GEMM M changes (reduction order).
Pad rows cost expert capacity only. Other ADP sites in the model were audited (pure-EP check, post-MoE
all-reduce skip, SP / fused-finalize paths that already refuse ADP); the vision tower's attention reduce now
uses `attn_tp_size > 1`.

### H4: disaggregated transfer into groups

Context TEP-t -> generation DP{G}TP{t}: the transfer is head-aligned and one-to-one (context rank r pairs with
generation rank `t*g + r`, whole-page copies). Changes:

- `disaggregation/native/rank_info.py`: under ADP, `dp_size` / `dp_rank` come from `adp_groups`, so the existing
  overlap math pairs ranks correctly (including DFlash draft views and aux buffers);
- `disaggregation/transceiver.py`: the DP rank is the group index; in group mode (`_init_group_sync_policy`) the
  generation and context transfer consensus run over the group (`_group_allgather`): COMPLETED = intersection,
  FAILED / CANCELLED = union, so a request completes on all t ranks in the same iteration and lockstep holds;
  `supports_adp_groups = True`; Mamba caches, the FP4 MLA bridge and non-MPI dists are refused in group mode;
- `distributed/communicator.py`: `MPIDist.adp_group_allgather` (an MPI group over the group's world ranks);
- `disaggregation/kv_cache_transceiver.py`: group mode requires the PYTHON runtime and the NIXL backend.

Compared with a DEP generation side (each generation rank receives head slices from t context ranks), the
grouped side receives whole pages from one context rank, about `1/t` of the bytes per GPU and no incast.

### H3: MSO fast target (MSO-specific)

`_experimental/modeling_v2/models/musespark_open/muse_spark_open_816b_a42b_nvfp4__sm_103__hyb/`: builds the
built-in grouped model unchanged, then runs the TEP target's post-build sequence on a **group mapping view**
(`group_view.group_mapping`: a real `Mapping(world, tp=t, pp=G)` whose pp dimension is hidden, so TEP code sees a
TP-t world whose communicator split colour is the group). The executor, KV manager and router keep reading the ADP
mapping. The lever plan is agreed over the group view and over the world (all groups must run one plan so EP
collectives and CUDA-graph keys line up). S1 adds a row-slice unpool that writes straight into the post-FFN
boundary transport (S1d) and a multi-request post-attention hop built at load (S1b), each with a kill switch.

## Environment variables

Generic (any model):

| Variable | Default | Effect |
|---|---|---|
| `TRTLLM_ADPTP_ATTN_TP` | unset (1) | attention TP ranks per attention-DP group; legacy alias `TRTLLM_M31_ADPTP_ATTN_TP` read only when unset |
| `TRTLLM_ADPTP_CHECK` | on in group mode | per-step lockstep signature check; `0` skips it (alias `TRTLLM_M31_ADPTP_CHECK`) |
| `TLLM_MOE_A2A_FOLD_PREPARE` | off | fence all-to-all: fold prepare-dispatch / sanitize / prepare-combine into the dispatch kernel (bitwise) |
| `TLLM_MOE_A2A_DISPATCH_QUANT` | off | NVFP4 quantization inside the dispatch kernel (bitwise; falls back when the config does not match) |
| `TLLM_MOE_A2A_COMBINE_EAGER_PULL`, `TLLM_MOE_A2A_COMBINE_EARLY_TRIGGER` | off | eager per-peer combine pull / early PDL trigger (measured slower in isolation, see levers below) |

MSO-only (hybrid target and built-in MSO MoE):

| Variable | Default | Effect |
|---|---|---|
| `TRTLLM_MSO_ENABLE_HYB` / `TRTLLM_MSO_DISABLE_HYB` | off | route grouped mappings to the fast target |
| `TRTLLM_MSO_DISABLE_HYB_ROUTER_OVERLAP` | (on in target) | kill switch: router beside the pool GEMM (lever 5a) |
| `TRTLLM_MSO_DISABLE_HYB_UNPOOL_ROWS` / `TRTLLM_MSO_DISABLE_HYB_WIDE_HOP` | (on in target) | kill switches for S1d / S1b |
| `MUSESPARK_OPEN_SMALL_BF16X3_ROUTER` | off | E9: BF16x3 router GEMM on 9..128-row slices |
| `TRTLLM_MSO_ENABLE_HYB_VOCAB_HEAD` | off | E3: LM head vocabulary-sharded over the group |
| `TRTLLM_MSO_ENABLE_HYB_DRAFTER_TP`, `TRTLLM_MSO_ENABLE_HYB_DRAFTER_CONV` | off | E2: drafter MLP TP-t over the group, fused block conv |
| `TRTLLM_MSO_ENABLE_HYB_FINALIZE_INTO_COMBINE` | off | E5: finalize stores BF16 into the combine workspace |
| `TRTLLM_MSO_ENABLE_HYB_GLUE` (+ `TRTLLM_MSO_DISABLE_HYB_GLUE_{FIN,SCALES,UNPOOL,POOL}`) | off | drop per-layer MoE glue kernels |
| `TRTLLM_MSO_ENABLE_HYB_EXPERT_PLACEMENT` + `TRTLLM_MSO_HYB_EXPERT_PLACEMENT_FILE` | off | static expert placement at load |
| `TRTLLM_MSO_ENABLE_HYB_DRAFT_TOPK` (D1), `TRTLLM_MSO_ENABLE_HYB_SPLIT_SAMPLER` (D2) | off | drafter top-k on the vocab shard / split sampler (need E3) |

## Measured effect of the levers (GB300, MSO, DP4TP4-EP16 generation, decode only)

Decode step at 2 / 4 users per GPU before the levers: 21.1 / 24.5 ms. Bitwise = `torch.equal` against the
built-in path; reduction order = accuracy pair required (GSM8K + acceptance length).

| Lever | Result | Why |
|---|---|---|
| E2 drafter TP + block conv | -1.27 / -1.48 ms | under ADP the drafter MLP was replicated: every rank read all drafter MLP weights each step |
| E3 group vocab head | -0.67 / -0.51 ms | the replicated full-vocabulary head GEMM dominated; also frees memory for KV |
| E5 finalize into combine | -0.32 / -0.39 ms | removes a cast + staging copy per layer (bitwise) |
| E9 BF16x3 router on the slice | -0.87 / -0.83 ms | the router sees 1/t of the rows, which falls into the small-M kernel's window |
| glue | -0.30 / -0.49 ms | removes three small kernels per MoE layer |
| static expert placement | -0.77 / -1.13 ms | lockstep pays the slowest EP rank; an even expected load per rank cuts the combine wait |
| expert-GEMM tactic pins (autotuner cache, config only) | -1.5 / -1.9 ms | the autotuner profiles uniform synthetic routing; real routing is concentrated and the step pays the max rank |
| A2A fold + dispatch quant | about -0.3 to -0.5 ms together | fewer kernels and PDL hops on the per-layer barrier chain (bitwise) |
| eager combine pull | rejected | its fixed cost (+5 to +7 us per round) exceeds the saved round trip |
| hot-expert replicas / EPLB | rejected | with weight-read-bound experts and a placement that fits the traffic, a replica costs a full weight read on another rank; measured slightly worse |
| D1 / D2 | -0.17 / -0.41 ms (D1), ~0 (D2) | removes full-vocabulary top-k on every rank |

The stack (E9 + E2 + placement + E5 + combine block 512 + E3 + glue) gave -4.4 / -4.7 ms (about -20 %), more than
the sum of the singles. Per-user rate versus a same-job TEP4 at equal users per GPU: about 0.85x at 0.5, 0.99x
at 1, 1.1-1.17x at 2-8 users per GPU.

## Tests

CPU (no GPU; most also run without torch):

| Test | Covers |
|---|---|
| `tests/unittest/_torch/executor/test_adptp_groups.py` | every `adp_groups` helper, stock equivalence with the switch unset, layouts, aliases, row slices, lockstep signature, source checks of every site (pure Python: `python3 -m unittest ...`) |
| `tests/unittest/_torch/executor/test_adptp_kv_geometry.py` | grouped KV head geometry == TEP-t rank; real `Attention` is a TP-t rank under groups |
| `tests/unittest/_torch/executor/test_adptp_executor.py` | `_can_queue` lockstep, admission, leader-only responses, group-safe routers |
| `tests/unittest/_torch/executor/test_adptp_review.py` | B1 / M1 / M2 |
| `tests/unittest/_torch/executor/test_adptp_mso.py` | MSO MoE row slice == full block, pad rows, dispatch widths, CUDA-graph padding per group |
| `tests/unittest/disaggregated/test_adptp_disagg.py` | H4 rank pairing, draft views, aux ownership, group consensus (threads), gates |
| `tests/unittest/_torch/modeling_v2/models/musespark_open/*__sm_107__dep/test_modeling_v2_mso_hybrid_route.py` | grouped mappings keep the built-in model (torch-free) |
| `tests/unittest/_torch/modeling_v2/models/musespark_open/*__sm_103__hyb/test_*.py` | fast-target route, group view, composition, guards, levers |
| `tests/unittest/_torch/moe/test_moe_a2a_{fold,dispatch_quant,combine_eager}_cpu.py` | all-to-all options |

GPU:

| Test | Covers |
|---|---|
| `tests/unittest/_torch/multi_gpu/test_adptp_groups_gpu.py` (4 GPUs, MPI) | leader copy and the o_proj group all-reduce at t=2 / t=4, eager and CUDA-graph replay |
| `tests/unittest/_torch/multi_gpu/test_mso_hyb_attention_parity.py` (+ `mso_hyb_parity_hook.py`) | D0: hybrid attention outputs `torch.equal` to the TEP target at TP4 (real checkpoint) |
| `tests/unittest/_torch/multi_gpu/test_mso_hyb_s1_graph_parity.py` | S1 on vs off bitwise in captured graphs at <= 32 rows; determinism control |
| `tests/unittest/_torch/multi_gpu/test_mso_hyb_{s1_gpu,group_view_gpu,vocab_head_gpu}.py` | fast-target transports, group-view agreement, vocab head numerics |
| `tests/unittest/_torch/moe/multi_gpu/test_moe_a2a_{fold,dispatch_quant,combine_eager}.py` | all-to-all options on 4 GPUs |

## Known gaps

- Iteration statistics count each group t times (client-side metrics are correct).
- An error raised only on a non-leader rank is dropped (the lockstep check fails the run anyway).
- Pad rows (rows not divisible by t, prefill / mixed steps) all route like zero rows and can make an expert hot
  spot.
- KV-balanced admission and `attention_dp_config` balancing are not group-aware.
- Disaggregated: grouped **context** servers and generation-first scheduling are untested; t = 8 generation
  groups fed by TP4 context servers need a head-split transfer that is not covered by tests.
- The built-in MNNVL o_proj all-reduce on the group sub-mapping can grow its workspace with a lazy world
  communicator split on context / mixed steps; pre-size it at load if you use that strategy.
- A drafter other than DFlash 2 that uses rejection sampling keeps rank-local `draft_probs` (not leader-copied).

## Glossary of labels used in comments and commit subjects

| Label | Meaning |
|---|---|
| H0 / H1 / H3 / H4 | generic layer / MSO adaptation / MSO fast target / disaggregated transfer into groups |
| S0, S0b | fast target first stage (TEP attention per group, built-in MoE) / router overlap cherry-pick |
| S1b, S1d | multi-request post-attention hop built at load / row-slice unpool into the post-FFN boundary |
| E2, E3, E5, E9 | drafter MLP TP / group vocab head / finalize into combine / BF16x3 router on the slice |
| D0 | attention parity test vs TEP; D1 / D2: drafter top-k on the vocab shard / split sampler |
| B1, M1, M2 | review items: drafter attention all-reduce shortcut / leader copy / refusals |
| B2-B4, F*, G*, R1, V* | later review items on the fast target (group join exemption, no lazy world collectives, plan agreement, kill-switch parsing, sm107 routing) |
| 5a / 5b | router overlap / BF16x3 router |
