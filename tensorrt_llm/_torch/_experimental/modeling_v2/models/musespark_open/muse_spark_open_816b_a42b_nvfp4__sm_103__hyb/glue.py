# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""hyb-glue: the per-layer glue kernels around the built-in EP MoE, dropped.

GB300 DP4TP4-EP16 S1 (profile, 2 users/GPU) runs three tiny kernels per MoE layer that the TEP target does not
(``small.elementwise`` +0.25 ms/step, plus their ~0.5 us launch gaps each):

* ``HYB_GLUE_FIN``: the scheduler's ``.to(bfloat16)`` of the post-expert-norm finalize's FP32 output before the
  combine (1024 CTAs, ~1.8 us/layer). The fused finalize kernel stores BF16 itself (``MuseSparkOpenMoE.
  _finalize_out_dtype``); the cast is then a no-op. Same rounding (RNE), so the same bits.
* ``HYB_GLUE_SCALES``: the scheduler's ``.to(bfloat16)`` of the routing weights the TRTLLM-Gen backend asks for
  (1 CTA, ~1.2 us/layer). The routing kernel stores the BF16 twin too (``_emit_bf16_scales``), the scheduler takes it.
  Same bits.
* ``HYB_GLUE_POOL`` (S1d only): the 9..32-row replicated pool GEMM runs flashinfer's split-K 2 (``POOL_WIDE_STEPS``)
  instead of the built-in low-M dispatch's cuBLAS split-K (~2 us/layer faster). Reduction order only.
* ``HYB_GLUE_UNPOOL`` (S1d only): the unpool GEMM of the 9..32-row slice is cuBLAS, which may not store into the
  multicast slot, so S1d copies its product there (``publish_copy``, an int16 ``| 0``, ~1.6 us/layer). Here the
  9..32-row unpool runs flashinfer's split-K (``UNPOOL_WIDE_STEPS``) through the plan's per-forward wide table,
  which the S1d producer policy lets store straight into the slot. Reduction order only (FP32 split-K vs cuBLAS);
  the TEP target makes the same choice for its sharded unpool at these rows.

Both split-K tables are armed only on the forwards S1d arms (``RowsUnpool.armed``: captured decode steps, rows a
multiple of 4). An eager step -- a context or mixed step, whose row slice can be any width -- keeps S1's built-in
dispatch (first serve: an eager mixed step with a 15-row slice died in a CUDA launch failure with the
tables on every call).

Opt-in: ``TRTLLM_MSO_ENABLE_HYB_GLUE=1``; each piece's ``TRTLLM_MSO_DISABLE_HYB_GLUE_<FIN|SCALES|UNPOOL|POOL>=1``
turns it off. Off: nothing here runs and every layer is exactly the S1 one.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Tuple

import torch

from tensorrt_llm.logger import logger

from . import switches as _switches

TAG = "[musespark_open hyb] glue"

#: The replicated unpool ``(K, N)`` the table is for.
UNPOOL_SHAPE = (4096, 8192)
#: The unpool kernel by row count 9..32, as ``(last row count, kernel)`` steps (GB300 bench:
#: 62-layer cold chain, fastest split-K per row count).
#: GB300, per GEMM: 16 rows 11.38 us vs cuBLAS 11.77 / cuBLAS + publish copy 13.53 (before);
#: 32 rows 11.82 vs 11.92 / 13.70. ``split_k`` 1: one K pass, max |diff| vs cuBLAS 0 in the bench.
UNPOOL_WIDE_STEPS: Tuple[Tuple[int, str], ...] = (
    (16, "splitk:64,16,1,11"),
    (32, "splitk:64,32,1,9"),
)
#: The replicated pool ``(K, N)`` and its 9..32-row kernels (``HYB_GLUE_POOL``): 16 rows 11.42 us vs cuBLAS 13.42,
#: 32 rows 12.13 vs 13.77 (same bench). The pool runs beside the router (S0b), so it is off the critical path
#: while the router is the longer of the two; it is on it once the router is faster (E9).
POOL_SHAPE = (8192, 4096)
POOL_WIDE_STEPS: Tuple[Tuple[int, str], ...] = (
    (16, "splitk:64,16,2,11"),
    (32, "splitk:64,32,2,9"),
)


def _table(steps: Tuple[Tuple[int, str], ...]) -> Tuple[str, ...]:
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.ops.gemm.dense_gemm import (  # noqa: E501
        MAX_ROWS,
        WIDE_MAX_ROWS,
    )

    kernels, first = [], MAX_ROWS + 1
    for last, kernel in steps:
        kernels += [kernel] * (last - first + 1)
        first = last + 1
    if len(kernels) != WIDE_MAX_ROWS - MAX_ROWS:
        raise ValueError(f"{TAG}: the unpool table {steps} does not cover rows {MAX_ROWS + 1}..{WIDE_MAX_ROWS}")
    return tuple(kernels)


def pieces() -> Dict[str, bool]:
    """Which pieces are switched on in this process (all False unless ``TRTLLM_MSO_ENABLE_HYB_GLUE=1``)."""
    on = _switches.enabled(_switches.HYB_GLUE)
    return {
        "fin": on and not _switches.disabled(_switches.HYB_GLUE_FIN),
        "scales": on and not _switches.disabled(_switches.HYB_GLUE_SCALES),
        "unpool": on and not _switches.disabled(_switches.HYB_GLUE_UNPOOL),
        "pool": on and not _switches.disabled(_switches.HYB_GLUE_POOL),
    }


def _ep_moe_layers(text_model):
    """The built-in MoE layers that run the external-comm (EP a2a) scheduler with the model's finalize hook."""
    for layer in text_model.layers:
        moe = getattr(layer, "feed_forward", None)
        experts = getattr(moe, "experts", None)
        if moe is None or experts is None or not hasattr(moe, "post_expert_norm_weight"):
            continue
        if getattr(experts, "comm", None) is None or getattr(experts, "unfinalized_combine_fn", None) is None:
            continue
        yield moe, experts


def arm_fin(text_model) -> int:
    """``HYB_GLUE_FIN``: the finalize stores BF16 on every EP layer whose activations are BF16. Returns the count."""
    armed = 0
    for moe, _ in _ep_moe_layers(text_model):
        if moe.mapping.moe_tp_size != 1 or moe.unpooler.weight.dtype != torch.bfloat16:
            continue
        moe._finalize_out_dtype = torch.bfloat16
        armed += 1
    return armed


def arm_scales(text_model) -> int:
    """``HYB_GLUE_SCALES``: the routing kernel also stores the BF16 scales on every EP layer whose backend asks for
    BF16 routing scales. Returns the count."""
    armed = 0
    for _, experts in _ep_moe_layers(text_model):
        routing = getattr(experts, "routing_method", None)
        requirement = getattr(getattr(experts, "backend", None), "input_requirement", None)
        if routing is None or not hasattr(routing, "_routing_memo"):
            continue
        if getattr(requirement, "routing_scales_dtype", None) != torch.bfloat16:
            continue
        routing._emit_bf16_scales = True
        armed += 1
    return armed


def arm_unpool(text_model, steps: Tuple[Tuple[int, str], ...] = UNPOOL_WIDE_STEPS) -> int:
    """``HYB_GLUE_UNPOOL``: the 9..32-row unpool of every S1d site runs ``steps`` (so it stores into the slot).

    Returns the count of sites whose dense_gemms plan carries the table (0 without S1d or without dense_gemms).

    Raises:
        ValueError: if a kernel of ``steps`` cannot serve the replicated unpool at its rows (the same on every rank:
            the check depends on the shape and the kernel only).
    """
    rows_unpool = getattr(text_model, "_hyb_rows_unpool", None)
    if rows_unpool is None:
        return 0
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.ops.gemm.dense_gemm import (  # noqa: E501
        MAX_ROWS,
        kernel_error,
    )

    table = _table(steps)
    for index, kernel in enumerate(table):
        rows = MAX_ROWS + 1 + index
        why = kernel_error(kernel, rows, *UNPOOL_SHAPE)
        if why is not None:
            raise ValueError(f"{TAG}: unpool kernel {kernel} cannot serve {rows} rows: {why}")
    plans = {}
    armed = 0
    for moe, _join, _buffer in rows_unpool.sites:
        dispatcher = getattr(moe, "_rows_dispatcher", None)
        if dispatcher is None:
            continue
        site = dispatcher.site
        if tuple(site.shape) != UNPOOL_SHAPE or site.role != "unpool":
            raise ValueError(
                f"{TAG}: layer {site.layer_idx} unpool site is {site.role} {site.shape}, not {UNPOOL_SHAPE}"
            )
        plans[id(site.plan)] = site.plan
        armed += 1
    _install_wide(rows_unpool, plans.values(), "unpool", table)
    return armed


def _install_wide(rows_unpool, plans, role: str, table: Tuple[str, ...]) -> None:
    """Give ``plans`` the ``role`` table as a per-forward wide table (``DenseGemmPlan.set_wide_kernels``) that only
    the S1d-armed forwards arm (``RowsUnpool.wide_plans``): captured decode steps whose rows have a slot layout (a
    multiple of 4, so 16 / 32 rows per rank at 2 / 4 users per GPU). Eager steps -- context / mixed steps, whose
    slice can be any width -- keep the built-in dispatch, as in S1.

    Raises:
        ValueError: if a plan already carries another table for ``role``, or another feature arms its wide table.
    """
    held_plans = list(getattr(rows_unpool, "wide_plans", ()))
    for plan in plans:
        # The tip sm_103__tep DenseGemmPlan has no construction-time wide table (#21754 moved
        # wide_dense_gemms to sm_107__tep); a plan without one has nothing to conflict with.
        if getattr(plan, "wide", {}).get(role) is not None:
            raise ValueError(f"{TAG}: the dense_gemms plan already has a construction-time {role} wide table")
        held = plan.wide_kernels.get(role)
        if held is not None and tuple(held) != table:
            raise ValueError(f"{TAG}: the dense_gemms plan already has another {role} wide table")
        if plan.wide_kernels and not any(p is plan for p in held_plans):
            raise ValueError(
                f"{TAG}: another feature owns the dense_gemms plan's wide table ({sorted(plan.wide_kernels)})"
            )
        plan.set_wide_kernels({**plan.wide_kernels, role: table})
        if not any(p is plan for p in held_plans):
            held_plans.append(plan)
    rows_unpool.wide_plans = tuple(held_plans)


def arm_pool(text_model, steps: Tuple[Tuple[int, str], ...] = POOL_WIDE_STEPS) -> int:
    """``HYB_GLUE_POOL``: the 9..32-row pool of every MoE layer whose pooler dense_gemms re-classed runs ``steps``.

    Returns the count of layers whose pooler dispatcher has the replicated pool shape (their plan carries the table);
    0 without S1d (the table is armed only on S1d's captured decode forwards).

    Raises:
        ValueError: as ``arm_unpool``.
    """
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.ops.gemm.dense_gemm import (  # noqa: E501
        MAX_ROWS,
        kernel_error,
    )

    rows_unpool = getattr(text_model, "_hyb_rows_unpool", None)
    if rows_unpool is None:
        return 0
    table = _table(steps)
    plans, armed = {}, 0
    for layer in text_model.layers:
        pooler = getattr(getattr(layer, "feed_forward", None), "pooler", None)
        dispatcher = getattr(pooler, "__dict__", {}).get("_low_m_dispatcher") if pooler is not None else None
        site = getattr(dispatcher, "site", None)
        if site is None or site.role != "pool" or tuple(site.shape) != POOL_SHAPE:
            continue
        plans[id(site.plan)] = site.plan
        armed += 1
    if not armed:
        return 0
    for index, kernel in enumerate(table):
        why = kernel_error(kernel, MAX_ROWS + 1 + index, *POOL_SHAPE)
        if why is not None:
            raise ValueError(f"{TAG}: pool kernel {kernel} cannot serve {MAX_ROWS + 1 + index} rows: {why}")
    _install_wide(rows_unpool, plans.values(), "pool", table)
    return armed


def arm(text_model, on: Optional[Mapping[str, bool]] = None) -> str:
    """Arm the switched-on pieces (``pieces``); returns the log summary ("off" when none)."""
    on = dict(pieces() if on is None else on)
    if not any(on.values()):
        return "off"
    done = {}
    if on.get("fin"):
        done["fin"] = arm_fin(text_model)
    if on.get("scales"):
        done["scales"] = arm_scales(text_model)
    if on.get("unpool"):
        done["unpool"] = arm_unpool(text_model)
    if on.get("pool"):
        done["pool"] = arm_pool(text_model)
    summary = ", ".join(f"{name} {count} layers" for name, count in done.items())
    logger.info(
        f"{TAG}: armed {summary} (unpool table {UNPOOL_WIDE_STEPS if on.get('unpool') else 'off'}, "
        f"pool table {POOL_WIDE_STEPS if on.get('pool') else 'off'})"
    )
    return summary
