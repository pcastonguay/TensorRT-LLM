# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""S1d: the built-in MoE's group all-gather folded into the post-FFN boundary (``unpool_rows``).

The built-in hybrid MoE (``MuseSparkOpenMoE._forward_group_rows``) runs this rank's ``rows / 4`` row slice through
router, pool, experts, finalize and unpool, then NCCL-all-gathers the group's four unpool outputs; the decoder layer's
post-FFN join (``add_ffn._add_after_rmsnorm_and_norm``: gated residual + the next layer's pre-QKV RMSNorm) reads the
gathered rows. Under this install, on a decode forward captured into a CUDA graph whose row count has a slot layout
(``unpool_rows.rows_served``: a multiple of 4 up to 1024 -- every DFlash K = 7 decode step), every layer but the last:

* ``MuseSparkOpenHybRowsMoE._forward_group_rows`` writes the slice's unpool output into this rank's slot of the
  layer's buffer (the dense_gemms unpool GEMM stores it from its epilogue when it takes the call with a flashinfer
  kernel; anything else is copied there) and returns the local copy of the group's rows instead of all-gathering;
* ``MuseSparkOpenHybRowsJoin._add_after_rmsnorm_and_norm`` runs ``unpool_rows.row_slice_boundary`` on that buffer:
  poll + reset + the built-in cluster boundary's arithmetic, for all rows.

Eager forwards, context / mixed steps, other row counts and the last layer (no fused join) keep the built-in path; a
step arms every site or none (every rank of a group sees the same rows and capture state).

Install (``install``) checks every layer first, agrees the outcome over the group, then builds the group's workspace
and its kernel variants (collective over the group: the hybrid shell primes the group communicator, so no world-wide
collective runs here; the shell agrees the outcome over the world afterwards, review F4) and only then re-classes.
Kill switch: ``TRTLLM_MSO_DISABLE_HYB_UNPOOL_ROWS=1`` (read by the shell).
"""

from __future__ import annotations

import contextlib
from typing import Optional, Sequence, Tuple

import torch

from tensorrt_llm._torch import adp_groups
from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenGatedResidual, MuseSparkOpenMoE
from tensorrt_llm.logger import logger

from . import unpool_rows as _rows

TAG = "[musespark_open hyb] unpool_rows"
#: The producer policy's owner name on the unpool dispatchers (``dense_gemms.claim_publish``).
POLICY_OWNER = "hyb_unpool_rows"


class MuseSparkOpenHybRowsMoE(MuseSparkOpenMoE):
    """The built-in MoE whose group gather the armed transport replaces.

    ``_rows_armed`` is ``(workspace, buffer)`` while ``RowsUnpool.armed`` holds, else None (the built-in path).
    ``_rows_dispatcher`` is the unpool projection's dense_gemms dispatcher when it carries this install's producer
    policy (the GEMM may store into the slot itself), else None (the product is copied there).
    """

    _rows_armed: Optional[Tuple[_rows.RowSliceUnpoolWorkspace, int]] = None
    _rows_dispatcher = None

    def _forward_group_rows(self, hidden_states: torch.Tensor, attn_metadata) -> torch.Tensor:
        armed = self._rows_armed
        if armed is None:
            return super()._forward_group_rows(hidden_states, attn_metadata)
        workspace, buffer = armed
        t = self._adp_group_tp
        rows = int(hidden_states.shape[0])
        start, stop, width = adp_groups.row_slice(rows, t, adp_groups.attn_tp_rank(self.mapping))
        if t != _rows.WORLD or width * t != rows or stop - start != width:
            raise RuntimeError(
                f"{TAG}: layer {self.layer_idx} armed for a {rows}-row call that does not split into four equal "
                f"slices (groups of {t})"
            )
        slot = workspace.slot(buffer, rows)
        stock = getattr(attn_metadata, "all_rank_num_tokens", None)
        if stock is not None:
            attn_metadata.all_rank_num_tokens = adp_groups.sliced_rank_tokens(stock, t)
        dispatcher = self._rows_dispatcher
        if dispatcher is not None:
            dispatcher.publish = slot
        try:
            out = self._forward_rows(hidden_states[start:stop].contiguous(), attn_metadata)
        finally:
            if dispatcher is not None:
                dispatcher.publish = None
            if stock is not None:
                attn_metadata.all_rank_num_tokens = stock
        if out.data_ptr() != slot.data_ptr():
            if tuple(out.shape) != tuple(slot.shape) or out.dtype != slot.dtype:
                raise RuntimeError(
                    f"{TAG}: layer {self.layer_idx}'s unpool returned {out.dtype} {tuple(out.shape)} for the slot "
                    f"{slot.dtype} {tuple(slot.shape)}"
                )
            _rows.publish_copy(slot, out)
        return workspace.gathered(buffer, rows)


class MuseSparkOpenHybRowsJoin(MuseSparkOpenGatedResidual):
    """The built-in post-FFN join, which the armed transport makes consume the layer's buffer.

    Raises instead of falling back when it is armed and the call is not the fused boundary's: every rank of the group
    has already published into the buffer, so a fallback would leave the peers' copies holding a call nobody consumed.
    """

    _rows_armed: Optional[Tuple[_rows.RowSliceUnpoolWorkspace, int]] = None

    def _add_after_rmsnorm_and_norm(self, residual, branch, eps, next_norm, gain=None):
        armed = self._rows_armed
        if armed is None:
            return super()._add_after_rmsnorm_and_norm(residual, branch, eps, next_norm, gain)
        workspace, buffer = armed
        rows = int(residual.shape[0]) if residual.dim() == 2 else 0
        ok = _rows.rows_served(rows, workspace.max_rows)
        if ok:
            expected = workspace.gathered(buffer, rows)
            ok = (
                branch.data_ptr() == expected.data_ptr()
                and tuple(branch.shape) == tuple(expected.shape)
                and branch.dtype == torch.bfloat16
                and residual.dtype == torch.float32
                and residual.is_contiguous()
                and tuple(residual.shape) == (rows, _rows.HIDDEN)
                and getattr(next_norm, "use_gemma", False)
                and next_norm.weight.dtype == torch.bfloat16
                and next_norm.weight.is_contiguous()
                and (gain is None or (gain.dtype == torch.bfloat16 and gain.is_contiguous()))
            )
        if not ok:
            raise RuntimeError(
                f"{TAG}: the post-FFN join was armed for the row-slice transport but the call is not the fused "
                f"boundary's (branch {branch.dtype} {tuple(branch.shape)}, residual {residual.dtype} "
                f"{tuple(residual.shape)}); every rank already published into buffer {buffer}"
            )
        alpha, beta = self.coefficients()
        return _rows.row_slice_boundary(
            workspace,
            buffer,
            residual,
            gain,
            alpha,
            beta,
            next_norm.weight,
            eps,
            next_norm.variance_epsilon,
            self._preqkv_norm_fp32,
        )


class RowsUnpool:
    """What the hybrid ``DecodeTarget`` holds under S1d: the workspace and the ``(moe, join, buffer)`` sites it arms.

    Raises:
        ValueError: if two neighbouring calls of the cycle (the last and the first included) share a buffer.
    """

    def __init__(self, workspace, sites: Sequence[Tuple[MuseSparkOpenHybRowsMoE, MuseSparkOpenHybRowsJoin, int]]):
        self.workspace = workspace
        self.sites = tuple(sites)
        #: hyb-glue: dense_gemms plans whose wide table (9..32 rows) only the armed forwards arm (``glue``).
        self.wide_plans = ()
        _rows.check_buffer_sequence([buffer for _, _, buffer in self.sites])

    def takes(self, rows: int) -> bool:
        """Whether a decode forward of ``rows`` rows runs on the transport: inside a CUDA graph capture, with a slot
        layout for ``rows``. Every rank of a group sees the same rows and capture state, so all arm or none does."""
        if not torch.cuda.is_current_stream_capturing():
            return False
        return _rows.rows_served(rows, self.workspace.max_rows)

    @contextlib.contextmanager
    def armed(self, rows: int):
        """Arm every site for one forward of ``rows`` rows; disarm on any exit."""
        for moe, join, buffer in self.sites:
            moe._rows_armed = (self.workspace, buffer)
            join._rows_armed = (self.workspace, buffer)
        for plan in self.wide_plans:
            plan.wide_armed = True
        try:
            yield
        finally:
            for moe, join, _ in self.sites:
                moe._rows_armed = None
                join._rows_armed = None
            for plan in self.wide_plans:
                plan.wide_armed = False


def refusals(layers, view) -> list:
    """Why S1d cannot install on ``layers`` (empty: it can). Reads construction-time state only (meta weights OK)."""
    reasons = []
    if len(layers) < 3:
        reasons.append(f"{len(layers)} decoder layers; the buffer cycle needs at least two fused boundaries")
    group = [int(rank) for rank in view.tp_group]
    for index, layer in enumerate(layers[:-1]):
        moe, join = layer.feed_forward, layer.add_ffn
        why = []
        if type(moe) is not MuseSparkOpenMoE:
            why.append(f"MoE is {type(moe).__name__}, not the built-in MuseSparkOpenMoE")
        elif getattr(moe, "_adp_group_tp", 1) != _rows.WORLD or getattr(moe, "_adp_group_mapping", None) is None:
            why.append(f"MoE row slice over groups of {getattr(moe, '_adp_group_tp', 1)}, not {_rows.WORLD}")
        elif [int(rank) for rank in moe._adp_group_mapping.tp_group] != group:
            why.append(
                f"MoE gathers over ranks {list(moe._adp_group_mapping.tp_group)}, the group view is {group}"
            )
        if type(join) is not MuseSparkOpenGatedResidual:
            why.append(f"post-FFN join is {type(join).__name__}, not the built-in MuseSparkOpenGatedResidual")
        elif not getattr(join, "_fused_enabled", False):
            why.append("the built-in fused residual join is off (MUSESPARK_OPEN_FUSED_RESIDUAL)")
        if not callable(getattr(layer.post_ffn_norm, "gain", None)):
            why.append("the post-FFN norm has no gain()")
        if not getattr(layers[index + 1].pre_qkv_proj_norm, "use_gemma", False):
            why.append("the next layer's pre-QKV norm is not a Gemma norm")
        held = getattr(_unpool_dispatcher(moe), "publish_policy", None)
        if held is not None and held.owner != POLICY_OWNER:
            why.append(f"the unpool GEMM already publishes for {held.owner}")
        if why:
            reasons.append(f"layer {index}: " + "; ".join(why))
    return reasons


def _unpool_dispatcher(moe):
    """The unpool projection's dense_gemms dispatcher, or None when dense_gemms did not re-class it."""
    unpooler = getattr(moe, "unpooler", None)
    if unpooler is None or "_low_m_dispatcher" not in getattr(unpooler, "__dict__", {}):
        return None
    return unpooler.__dict__["_low_m_dispatcher"]


def install(model, view, max_rows: int = _rows.MAX_ROWS, workspace_factory=None) -> RowsUnpool:
    """Build the group's row-slice transport and re-class every fused site (collective over the group).

    ``view`` is the group view (the transport's mapping); ``workspace_factory(view, max_rows)`` defaults to
    ``unpool_rows.shared_workspace``. Every layer is checked before anything is built or re-classed, and the outcome
    is agreed over the group before the workspace's collective construction.

    Raises:
        ValueError: on every rank of the group alike, naming the first layer that cannot take it, or when a kernel
            variant fails to compile on some rank.
        RuntimeError: when the workspace's collective construction fails (on every rank of the group alike).
    """
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep import (  # noqa: E501
        dispatch as _dispatch,
    )

    layers = list(model.layers)
    local = refusals(layers, view)
    if not _rows.available():
        local.append("the CuTe DSL / built-in cluster boundary is unavailable in this image")
    reason = _dispatch.agreed_refusal(view, " | ".join(local) if local else None)
    if reason is not None:
        raise ValueError(f"{TAG} cannot install: {reason}")
    factory = workspace_factory or _rows.shared_workspace
    workspace = factory(view, max_rows)
    eps = {
        (
            float(layer.post_ffn_norm.variance_epsilon),
            float(layers[index + 1].pre_qkv_proj_norm.variance_epsilon),
            bool(layer.add_ffn._preqkv_norm_fp32),
        )
        for index, layer in enumerate(layers[:-1])
    }
    failed: Optional[Exception] = None
    try:
        workspace.build_variants(_rows.variants_for(eps, workspace.max_rows))
    except Exception as error:  # noqa: BLE001 - every failure must reach the agreement
        failed = error
    reason = _dispatch.agreed_refusal(
        view, None if failed is None else f"{TAG} could not build its boundary variants: {failed!r}"
    )
    if reason is not None:
        raise ValueError(reason) from failed
    policy = None
    sites = []
    buffers = _rows.buffer_sequence(len(layers) - 1)
    for layer, buffer in zip(layers[:-1], buffers):
        moe, join = layer.feed_forward, layer.add_ffn
        dispatcher = _unpool_dispatcher(moe)
        if dispatcher is not None:
            if policy is None:
                from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.kernels.dense_gemms import (  # noqa: E501
                    dispatcher as _dense,
                )

                policy = _dense.PublishPolicy(POLICY_OWNER, _dense.FLASHINFER_FAMILIES, _rows.publish_copy)
                claim = _dense.claim_publish
            claim(dispatcher, policy)
        moe.__class__ = MuseSparkOpenHybRowsMoE
        moe._rows_armed = None
        moe._rows_dispatcher = dispatcher
        join.__class__ = MuseSparkOpenHybRowsJoin
        join._rows_armed = None
        sites.append((moe, join, buffer))
    call = RowsUnpool(workspace, sites)
    start_watch = getattr(workspace, "start_guard_watch", None)
    if start_watch is not None:
        start_watch()
    published = sum(1 for moe, _, _ in sites if moe._rows_dispatcher is not None)
    logger.info(
        f"{TAG}: the MoE group all-gather of {len(sites)} of {len(layers)} layers folded into the post-FFN boundary "
        f"on the group's row-slice transport ({workspace.max_rows} rows, {_rows.BUFFERS} buffers); captured decode "
        f"steps of {_rows.WORLD}..{workspace.max_rows} rows (multiples of {_rows.WORLD}); unpool GEMM publishes on "
        f"{published} layers (flashinfer kernels store into the slot, others are copied)"
    )
    return call
