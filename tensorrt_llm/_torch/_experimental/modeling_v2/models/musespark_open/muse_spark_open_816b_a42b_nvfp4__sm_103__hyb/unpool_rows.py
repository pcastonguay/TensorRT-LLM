# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""S1d op: the post-FFN boundary on a ROW-SLICE transport the unpool publishes into (the MoE group all-gather folded).

Under attention-DP groups of 4 every rank of a group holds the group's ``rows`` rows, but sends only its
``rows / 4`` row slice through the MoE (``MuseSparkOpenMoE._forward_group_rows``); the built-in path then all-gathers
the four ``[rows / 4, 8192]`` unpool outputs over the group (one NCCL all-gather per layer) before the post-FFN join
(gated residual + next layer's pre-QKV RMSNorm). Here the unpool output goes straight into this rank's slot of a
multicast transport whose layout IS the gathered tensor, and one boundary kernel polls, resets and computes the
join for all ``rows`` rows: no all-gather.

This is the row-slice variant of the TEP target's ``unpool_into_boundary`` (``ops/comm/unpool_direct_boundary``):
same Lamport protocol, sentinel, poll / reset / guard helpers, buffer sequence and ownership argument; what differs
is the slot geometry (a rank owns whole rows instead of a column slice) and the row capacity (up to ``MAX_ROWS``).

Layout. Every rank holds ``BUFFERS x MAX_ROWS x 8192`` BF16 (rows of the group in order), filled with the sentinel
word ``0xFFFEFFFE``. For a call of ``rows`` rows (a multiple of 4, ``width = rows / 4``), rank ``r``'s slot of buffer
``p`` is rows ``[r * width, (r + 1) * width)`` of buffer ``p`` -- one contiguous ``[width, 8192]`` block, a GEMM output
as it is -- on the multicast address, so one store reaches every rank's copy. Row ``j`` of the group sits at row ``j``
of the buffer whichever rank produced it (``adp_groups.row_slice`` gives rank ``r`` rows ``r * width ..``), so the
local copy of the first ``rows`` rows of buffer ``p`` is the group all-gather's output (``gathered``).

Producer. One writer per element per call: the rank whose slice holds the row. Its unpool GEMM stores into the slot
from its epilogue when the dense_gemms dispatcher takes the call with a flashinfer kernel (``PUBLISH_POLICY`` in
``moe.py``), else the product is copied there by ``publish_copy`` (an SM kernel, one store per element; never the
copy engine). Sentinel argument as for the TEP op: every BF16 the producers store went through a float-to-BF16
rounding, which turns every NaN into the canonical ``0x7FFF``, so no half of a product is ``0xFFFE``.

Consumer (the kernel). The built-in cluster boundary's geometry (``musespark_open_boundary``: a cluster of 8 CTAs per
row up to 8 rows, 4 above; one 8-column vector per thread) and its arithmetic statement for statement, with the
branch vector read from the transport: the thread that covers columns ``[c, c + 8)`` of row ``j`` polls those 16 bytes
of its local copy until no half is the sentinel, writes the sentinel back, and computes. ``rows`` is a runtime
argument (the grid is ``rows x cluster``), so one compiled kernel per geometry and epsilon set serves every row count.

Reuse. No two consecutive calls on the workspace use one buffer (``buffer_sequence``: 0, 1, 0, 1, ..., and 2 for the
last call of an odd count). Every rank's boundary reads every rank's slot (all rows), so the TEP op's argument holds
unchanged: a producer of call ``m`` stores only after its rank's call ``m - 1`` completed, which consumed every
peer's call-``(m - 1)`` slot, which each peer published only after its own last call on that buffer (``m - 2`` or
earlier, its resets included) completed.

Numerics. The gather is a copy: bitwise. The join is the built-in cluster boundary's arithmetic at that geometry: up to
32 rows it is bit-identical to the built-in join (which runs that kernel there); above 32 rows the built-in join runs
the Triton kernel, and the only difference is the summation order of the two FP32 variance reductions.

Calls on one workspace must be issued in the same order on every rank of the group, with the same row counts and
buffers, serialized on one stream (graph replay included). The workspace is this op's alone.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.ops.comm import (  # noqa: E501
    unpool_direct_boundary as _direct,
)

#: Width of the residual stream.
HIDDEN = _direct.HIDDEN
#: Ranks of a group (the slots split the rows four ways).
WORLD = 4
#: Buffers of the transport (``unpool_direct_boundary.BUFFERS``).
BUFFERS = _direct.BUFFERS
#: Most rows of a call: 128 requests at K = 7 (the multi-request hop's largest transport).
MAX_ROWS = 1024
#: The poll guard (``unpool_direct_boundary.DIRECT_GUARD_NS``).
GUARD_NS = _direct.DIRECT_GUARD_NS
publish_copy = _direct.publish_copy
buffer_sequence = _direct.buffer_sequence
check_buffer_sequence = _direct.check_buffer_sequence

_AVAILABLE = _direct._AVAILABLE


def available() -> bool:
    """Whether this image can build the kernel (CuTe DSL, the TEP op's helpers and the built-in cluster boundary)."""
    return bool(_AVAILABLE)


def rows_served(rows: int, max_rows: int = MAX_ROWS) -> bool:
    """Whether a call of ``rows`` rows has a slot layout: a positive multiple of ``WORLD`` up to ``max_rows``."""
    return WORLD <= int(rows) <= int(max_rows) and int(rows) % WORLD == 0


def cluster_for(rows: int) -> int:
    """CTAs per row: the built-in cluster boundary's split (``musespark_open_boundary._compile_boundary``)."""
    return 16 if rows == 1 else (8 if rows <= 8 else 4)


def threads_for(cluster: int) -> int:
    """Threads per CTA at ``cluster`` CTAs per row (one 8-column vector per thread)."""
    return min(256, HIDDEN // (cluster * 8))


#: What selects a compiled boundary: ``(cluster, gain, post_eps, pre_eps, norm_fp32)``.
Variant = Tuple[int, bool, float, float, bool]


def variant(rows: int, has_gain: bool, post_eps: float, pre_eps: float, norm_fp32: bool) -> Variant:
    """The workspace's key of the kernel a call with these settings launches (the row count picks the geometry)."""
    return (cluster_for(int(rows)), bool(has_gain), float(post_eps), float(pre_eps), bool(norm_fp32))


def variants_for(eps: "set[Tuple[float, float, bool]]", max_rows: int = MAX_ROWS) -> list:
    """Every variant a call of a served row count can launch, for the ``(post_eps, pre_eps, norm_fp32)`` set."""
    clusters = sorted({cluster_for(rows) for rows in range(WORLD, max_rows + 1, WORLD)})
    return sorted(
        (cluster, True, float(post), float(pre), bool(fp32)) for cluster in clusters for post, pre, fp32 in eps
    )


def slot_rows(rank: int, rows: int) -> Tuple[int, int]:
    """The buffer rows ``[start, stop)`` rank ``rank`` of the group publishes for a call of ``rows`` rows."""
    if not rows_served(rows):
        raise ValueError(f"no row-slice slot for {rows} rows")
    width = rows // WORLD
    return rank * width, (rank + 1) * width


if _AVAILABLE:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    from cutlass import Float32, Int32, Int64, Uint32
    from cutlass.cute.runtime import make_ptr

    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.ops.comm.projection_inbox import (  # noqa: E501
        unpack_bf16x2,
    )
    from tensorrt_llm._torch.models import musespark_open_boundary as _boundary

    class _RowSliceBoundaryKernel(_boundary._ClusterBoundaryKernel):
        """The built-in cluster boundary reading its branch from the row-slice transport (poll + reset)."""

        def __init__(
            self,
            cluster: int,
            gain: bool,
            post_eps: float,
            pre_eps: float,
            norm_fp32: bool,
            guard_ns: int,
            guard_break: bool,
            max_rows: int,
        ):
            super().__init__(0, cluster, threads_for(cluster), gain, post_eps, pre_eps, norm_fp32)
            if self.iters != 1 or cluster not in (4, 8, 16):
                raise ValueError(f"no row-slice boundary geometry for a cluster of {cluster}")
            self.guard_ns = int(guard_ns)
            self.guard_break = bool(guard_break)
            # Rows per buffer: the slot stride.
            self.max_rows = int(max_rows)
            # 32-bit payload words of one row.
            self.row_words = HIDDEN // 2

        @cute.jit
        def __call__(
            self,
            receive: cute.Pointer,
            control: cute.Pointer,
            residual: cute.Pointer,
            gain: cute.Pointer,
            alpha: cute.Pointer,
            beta: cute.Pointer,
            weight: cute.Pointer,
            output: cute.Pointer,
            next_output: cute.Pointer,
            rows: Int32,
            parity: Int32,
            dry: Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(
                receive, control, residual, gain, alpha, beta, weight, output, next_output, parity, dry
            ).launch(
                grid=[rows * self.cluster, 1, 1],
                block=[self.threads, 1, 1],
                cluster=[self.cluster, 1, 1],
                smem=self.slots * 4 * 4 * 2 + 16,
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            receive: cute.Pointer,
            control: cute.Pointer,
            residual: cute.Pointer,
            gain: cute.Pointer,
            alpha: cute.Pointer,
            beta: cute.Pointer,
            weight: cute.Pointer,
            output: cute.Pointer,
            next_output: cute.Pointer,
            parity: Int32,
            dry: Int32,
        ):
            # A dry launch only makes the driver load the module, outside any capture.
            if dry == 0:
                tid = cute.arch.thread_idx()[0]
                rank = cute.arch.block_idx()[0] % self.cluster
                row = cute.arch.block_idx()[0] // self.cluster
                offset = cute.assume((rank * self.threads + tid) * 8, divby=8)
                smem = utils.SmemAllocator()
                partials = smem.allocate_tensor(
                    Float32, cute.make_layout((self.slots * 4 * 2,)), byte_alignment=16
                )
                bars = smem.allocate_tensor(cutlass.Uint64, cute.make_layout((2,)), byte_alignment=8)
                if cutlass.const_expr(self.cluster > 1):
                    if tid < 2:
                        cute.arch.mbarrier_init(bars.iterator + tid, 1)
                        cute.arch.mbarrier_arrive_and_expect_tx(bars.iterator + tid, self.slots * 16)
                    cute.arch.mbarrier_init_fence()
                    cute.arch.barrier()
                    cute.arch.cluster_arrive_relaxed()
                    cute.arch.cluster_wait()
                # Nothing above touches global memory.
                cute.arch.griddepcontrol_wait()

                a = self.load(alpha + offset, Float32)
                b = self.load(beta + offset, Float32)
                w = self.load(weight + offset, cutlass.BFloat16)
                g = self.load(gain + offset, cutlass.BFloat16)
                r = self.load(residual + row * HIDDEN + offset, Float32)

                # This thread's 16 bytes of row ``row`` of buffer ``parity`` of the local copy: columns
                # [offset, offset + 8). In one call they have exactly one writer (the rank whose slice holds the
                # row, one store per element), so a half that does not hold the sentinel holds its final value.
                flat = rank * self.threads + tid
                box = (
                    receive.toint()
                    + (
                        (Int64(parity) * self.max_rows + Int64(row)) * self.row_words
                        + Int64(flat) * 4
                    )
                    * 4
                )
                w0, w1, w2, w3 = _direct._poll_x4(box)
                pending = _direct._pending(w0, w1, w2, w3)
                start = Int64(0)
                if cutlass.const_expr(self.guard_ns > 0):
                    start = _direct._globaltimer()
                while pending != Uint32(0):
                    w0, w1, w2, w3 = _direct._poll_x4(box)
                    pending = _direct._pending(w0, w1, w2, w3)
                    if cutlass.const_expr(self.guard_ns > 0):
                        if pending != Uint32(0):
                            if _direct._globaltimer() - start > Int64(self.guard_ns):
                                _direct._set_guard_word(control.toint() + _direct.GUARD_WORD * 4)
                                if cutlass.const_expr(self.guard_break):
                                    pending = Uint32(0)
                # Retire the consumed bytes before this grid can complete.
                _direct._reset_x4(box)
                x = []
                for packed in (w0, w1, w2, w3):
                    low, high = unpack_bf16x2(packed)
                    x.append(low)
                    x.append(high)

                # From here on: the built-in cluster boundary's arithmetic, statement for statement, with x[v] in
                # place of Float32(branch[v, 0]) (``unpack_bf16x2`` is exact).
                scaled = cute.make_rmem_tensor(cute.make_layout((8, self.iters)), Float32)
                updated = cute.make_rmem_tensor(cute.make_layout((8, self.iters)), Float32)
                normed = cute.make_rmem_tensor(cute.make_layout((8, self.iters)), cutlass.BFloat16)
                total = Float32(0)
                for p in cutlass.range_constexpr(self.iters):
                    for v in cutlass.range_constexpr(8):
                        value = x[v]
                        if cutlass.const_expr(self.gain):
                            value = Float32(cutlass.BFloat16(value * Float32(g[v, p])))
                        scaled[v, p] = value
                        total += value * value
                total = self.reduce(total, partials, bars, 0)
                inv = cute.math.rsqrt(total / Float32(HIDDEN) + Float32(self.post_eps), fastmath=True)
                total = Float32(0)
                for p in cutlass.range_constexpr(self.iters):
                    for v in cutlass.range_constexpr(8):
                        value = Float32(cutlass.BFloat16(scaled[v, p] * inv))
                        u = a[v, p] * r[v, p] + b[v, p] * value
                        updated[v, p] = u
                        if cutlass.const_expr(self.norm_fp32):
                            scaled[v, p] = u
                            total += u * u
                        else:
                            rounded = Float32(cutlass.BFloat16(u))
                            scaled[v, p] = rounded
                            total += rounded * rounded
                total = self.reduce(total, partials, bars, 1)
                inv = cute.math.rsqrt(total / Float32(HIDDEN) + Float32(self.pre_eps), fastmath=True)
                for p in cutlass.range_constexpr(self.iters):
                    for v in cutlass.range_constexpr(8):
                        normed[v, p] = cutlass.BFloat16(scaled[v, p] * inv * (Float32(w[v, p]) + Float32(1)))
                layout = cute.make_layout((8, self.iters), stride=(1, self.threads * self.cluster * 8))
                atom32 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128)
                atom16 = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
                )
                cute.copy(atom32, updated, cute.make_tensor((output + row * HIDDEN + offset).align(16), layout))
                cute.copy(
                    atom16, normed, cute.make_tensor((next_output + row * HIDDEN + offset).align(16), layout)
                )
                if cutlass.const_expr(self.cluster > 1):
                    cute.arch.cluster_arrive_relaxed()
                    cute.arch.cluster_wait()
                cute.arch.griddepcontrol_launch_dependents()

    _POINTER_TYPES = (
        Uint32,  # receive
        Uint32,  # control
        Float32,  # residual
        cutlass.BFloat16,  # gain
        Float32,  # alpha
        Float32,  # beta
        cutlass.BFloat16,  # weight
        Float32,  # output
        cutlass.BFloat16,  # next_output
    )

    def _compile(device_index: int, key: Variant, guard_ns: int, guard_break: bool, max_rows: int):
        cluster, has_gain, post_eps, pre_eps, norm_fp32 = key
        kernel = _RowSliceBoundaryKernel(
            cluster, has_gain, post_eps, pre_eps, norm_fp32, guard_ns, guard_break, max_rows
        )
        pointers = [make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=16) for dtype in _POINTER_TYPES]
        with torch.cuda.device(device_index):
            stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            return cute.compile(
                kernel, *pointers, Int32(WORLD), Int32(0), Int32(1), stream, options="--enable-tvm-ffi"
            )


class RowSliceUnpoolWorkspace(_direct.UnpoolDirectWorkspace):
    """The row-slice transport of one group of four (S1d); the TEP direct workspace's protocol on another layout.

    ``slot(buffer, rows)`` is this rank's ``[rows / 4, 8192]`` BF16 slot on the multicast address (write-only);
    ``gathered(buffer, rows)`` the local copy of the call's ``[rows, 8192]`` rows (what the all-gather would return;
    only the boundary kernel may read it, by polling). Construction and ``build_variants`` are collective over the
    group (the mapping's TP group) and succeed or raise on every rank alike; nothing compiles inside a capture. The
    guard words, the watch thread and the test helpers are the TEP workspace's.
    """

    def __init__(
        self,
        mapping,
        *,
        max_rows: int = MAX_ROWS,
        guard_ns: int = GUARD_NS,
        guard_break: bool = False,
    ):
        from cuda.bindings import runtime as _cudart

        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _make_mnnvl_mcast_buffer,
            _mnnvl_device_index,
            _mnnvl_workspace_all_succeeded,
        )
        from tensorrt_llm._utils import prefer_pinned

        if int(mapping.tp_size) != WORLD or mapping.enable_attention_dp or mapping.cp_size != 1:
            raise ValueError("the row-slice unpool transport needs a TP4 group view (no attention DP, no CP)")
        if not rows_served(max_rows, MAX_ROWS):
            raise ValueError(f"row capacity {max_rows}: want a multiple of {WORLD} up to {MAX_ROWS}")
        self.rank = int(mapping.tp_rank)
        self.world = WORLD
        self.max_rows = int(max_rows)
        self.wide = True
        self.guard_ns = int(guard_ns)
        self.guard_break = bool(guard_break)
        self.device = torch.device("cuda", _mnnvl_device_index(mapping))
        self._kernels = {}
        self._watch = None
        self._comm = _get_mnnvl_workspace_comm(mapping)
        # The preconditions are agreed before the multicast allocation, which is collective.
        refusal: Optional[str] = None
        if not _AVAILABLE:
            refusal = "CuTe DSL or the built-in cluster boundary is unavailable"
        elif torch.cuda.get_device_capability(self.device) not in ((10, 3), (10, 7)):
            refusal = "the row-slice unpool boundary runs on SM103 or SM107 only"
        elif not prefer_pinned():
            refusal = "the guard words need pinned host memory, which this platform does not pin"
        if not _mnnvl_workspace_all_succeeded(self._comm, refusal is None):
            raise RuntimeError(
                "row-slice unpool transport refused on at least one rank"
                f"{f' (this rank: {refusal})' if refusal is not None else ''}"
            )
        error: Optional[BaseException] = None
        try:
            nbytes = BUFFERS * self.max_rows * HIDDEN * 2
            self._handle = _make_mnnvl_mcast_buffer(self._comm, nbytes, mapping, mapping.is_multi_node())
            words = nbytes // 4
            self._receive = self._handle.get_uc_buffer(self.rank, (words,), torch.int32, 0)
            self._mc = self._handle.get_mc_buffer((words,), torch.int32, 0)
            self._rows_mc = self._mc.view(torch.bfloat16).view(BUFFERS, self.max_rows, HIDDEN)
            self._rows_uc = self._receive.view(torch.bfloat16).view(BUFFERS, self.max_rows, HIDDEN)
            with torch.cuda.device(self.device):
                self._receive.fill_(_direct._SENTINEL_I32)
                self.control = torch.zeros(_direct.CONTROL_WORDS, dtype=torch.int32, pin_memory=prefer_pinned())
                status, pointer = _cudart.cudaHostGetDevicePointer(self.control.data_ptr(), 0)
                if status != _cudart.cudaError_t.cudaSuccess:
                    raise RuntimeError(f"cudaHostGetDevicePointer of the guard words: {status}")
                self._control_ptr = int(pointer)
                self._dry = torch.zeros(_direct.CONTROL_WORDS, dtype=torch.int32, device=self.device)
                torch.cuda.synchronize(self.device)
        except Exception as exc:  # noqa: BLE001 - every failure must reach the agreement
            error = exc
        if not _mnnvl_workspace_all_succeeded(self._comm, error is None):
            raise RuntimeError(
                "row-slice unpool transport failed on at least one rank"
                f"{f' (this rank: {error!r})' if error is not None else ''}"
            ) from error

    def slot(self, buffer: int, rows: int) -> torch.Tensor:
        """This rank's ``[rows / 4, 8192]`` BF16 slot of ``buffer`` on the multicast address (write-only)."""
        if buffer not in range(BUFFERS) or not rows_served(rows, self.max_rows):
            raise ValueError(f"no row-slice slot for buffer {buffer}, {rows} rows")
        start, stop = slot_rows(self.rank, rows)
        return self._rows_mc[buffer, start:stop]

    def gathered(self, buffer: int, rows: int) -> torch.Tensor:
        """The local copy of buffer ``buffer``'s first ``rows`` rows (the call's gathered rows; poll before reading)."""
        if buffer not in range(BUFFERS) or not rows_served(rows, self.max_rows):
            raise ValueError(f"no row-slice call of {rows} rows on buffer {buffer}")
        return self._rows_uc[buffer, :rows]

    def kernel(self, key: Variant):
        """The compiled boundary for ``key`` (see ``variant``), built on first use outside a capture."""
        compiled = self._kernels.get(key)
        if compiled is not None:
            return compiled
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"[musespark_open hyb] unpool_rows: boundary variant {key} was not built before graph capture"
            )
        compiled = _compile(self.device.index, key, self.guard_ns, self.guard_break, self.max_rows)
        # A dry launch loads the module now, not inside a capture.
        dummy = self._dry.data_ptr()
        with torch.cuda.device(self.device):
            stream = cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
            compiled(*([dummy] * 9), 1, 0, 1, stream)
        self._kernels[key] = compiled
        return compiled


def row_slice_boundary(
    workspace: RowSliceUnpoolWorkspace,
    buffer: int,
    residual: torch.Tensor,
    gain: Optional[torch.Tensor],
    alpha: torch.Tensor,
    beta: torch.Tensor,
    weight: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    norm_fp32_residual: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The post-FFN boundary of one call: ``(updated, next_input)`` for the group's ``residual.shape[0]`` rows.

    The branch is buffer ``buffer`` of ``workspace``, which every rank of the group publishes its slice into
    (``slot``) before calling this, in the same order relative to its other calls. ``residual`` is the FP32
    ``[rows, 8192]`` residual stream, ``gain`` the post-FFN norm's BF16 gain (None: weightless), ``alpha`` / ``beta``
    the FP32 gate coefficients, ``weight`` the next layer's BF16 Gemma pre-QKV norm weight; the epsilons and the
    norm ordering as the built-in join. A collective over the group; launched with programmatic dependent launch.
    """
    rows = int(residual.shape[0])
    compiled = workspace.kernel(variant(rows, gain is not None, post_eps, pre_eps, norm_fp32_residual))
    updated = torch.empty_like(residual)
    normalized = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=residual.device)
    stream = cuda.CUstream(torch.cuda.current_stream(residual.device).cuda_stream)
    compiled(
        workspace.receive().data_ptr(),
        workspace.control_ptr(),
        residual.data_ptr(),
        (weight if gain is None else gain).data_ptr(),
        alpha.data_ptr(),
        beta.data_ptr(),
        weight.data_ptr(),
        updated.data_ptr(),
        normalized.data_ptr(),
        rows,
        int(buffer),
        0,
        stream,
    )
    return updated, normalized


_SHARED: dict = {}


def shared_workspace(mapping, max_rows: int = MAX_ROWS) -> RowSliceUnpoolWorkspace:
    """The row-slice workspace of this group and capacity, built on first use (collective over the group)."""
    key = (mapping, int(max_rows))
    workspace = _SHARED.get(key)
    if workspace is None:
        workspace = RowSliceUnpoolWorkspace(mapping, max_rows=max_rows)
        _SHARED[key] = workspace
    return workspace
