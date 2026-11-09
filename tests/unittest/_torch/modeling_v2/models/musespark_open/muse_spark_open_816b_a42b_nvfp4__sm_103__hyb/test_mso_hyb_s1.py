# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hybrid target's S1 pieces and review fixes F4 / F6, on CPU (the kernels are covered by the device tests).

* F4: the group view's MNNVL workspaces take a duplicate of one primed group communicator (no world ``Split`` after
  the plan agreement), and the shell's install stages are agreed over the world: a refusal in one group raises on
  every rank of every group instead of leaving the other groups in a world collective (simulated: 8 threads as the
  ranks of DP2TP4, a real barrier all-gather).
* S1b: the multi-request hop's 1024-row transport is built at load after a world agreement on memory; no step
  builds it later; the hybrid ``DecodeTarget`` refuses a lazy factory (B3).
* S1d: the row-slice unpool -- slot arithmetic, install checks / re-class / buffer cycle / producer policy, the armed
  MoE (publishes its slice into the transport; the gathered rows equal the built-in group all-gather bit for bit),
  the armed join (raises on any call that is not the fused boundary's), the per-step arming in ``DecodeTarget``.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tensorrt_llm._torch import adp_groups
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    group_view,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    modeling as hyb,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    moe as hyb_moe,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    switches as hyb_switches,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__hyb import (  # noqa: E501
    unpool_rows,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep import (  # noqa: E501
    dispatch,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep import (  # noqa: E501
    layers as tep_layers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.kernels.dense_gemms import (  # noqa: E501
    dispatcher as dense,
)
from tensorrt_llm._torch.distributed import ops as dist_ops
from tensorrt_llm._torch.models import modeling_musespark_open as mso
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

T = 4
HIDDEN = unpool_rows.HIDDEN


def adp_mapping(world, rank):
    return Mapping(
        world_size=world, rank=rank, gpus_per_node=4, tp_size=world, moe_ep_size=world, enable_attention_dp=True
    )


@pytest.fixture
def grouped(monkeypatch):
    monkeypatch.setenv(adp_groups.ENV, str(T))
    monkeypatch.delenv("TRTLLM_M31_ADPTP_ATTN_TP", raising=False)


class _Group:
    """``Distributed.get(mapping)`` stand-in: every rank lists ``local`` unless ``rewrite(rank, local)`` changes it."""

    def __init__(self, size, rewrite=None):
        self.size, self.rewrite, self.calls = size, rewrite, 0

    def tp_allgather(self, item, small_payload=False):
        self.calls += 1
        rewrite = self.rewrite or (lambda rank, listed: listed)
        return [item] + [rewrite(rank, item) for rank in range(1, self.size)]


@pytest.fixture
def distributed(monkeypatch):
    groups, rewrite = {}, {}

    class _Distributed:
        @staticmethod
        def get(mapping):
            size = int(mapping.tp_size)
            return groups.setdefault(size, _Group(size, rewrite.get(size)))

    monkeypatch.setattr(dispatch, "Distributed", _Distributed)
    return SimpleNamespace(groups=groups, rewrite=rewrite)


# ===================================================================================== F4: one group communicator
class _Comm:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def Split(self, colour, key):  # noqa: N802 - mpi4py's name
        self.log.append(("Split", colour, key))
        return _Comm(self.log, f"split({colour},{key})")

    def Dup(self):  # noqa: N802
        self.log.append(("Dup", self.name))
        return _Comm(self.log, f"dup({self.name})")


@pytest.fixture
def fresh_comms(monkeypatch):
    monkeypatch.setattr(group_view, "_WORKSPACE_COMMS", {})


@pytest.mark.parametrize("world,rank", [(4, 2), (8, 5), (16, 14)])
def test_prime_splits_once_by_group_and_rank(fresh_comms, world, rank):
    log = []
    view = group_view.group_mapping(adp_mapping(world, rank))
    assert view.mnnvl_workspace_comm() is None  # not primed: the ops seam keeps its Split
    assert group_view.prime_workspace_comm(view, split=_Comm(log, "world").Split)
    assert log == [("Split", rank // 4, rank % 4)]
    assert not group_view.prime_workspace_comm(view, split=_Comm(log, "world").Split)  # once per view
    assert len(log) == 1
    dup = view.mnnvl_workspace_comm()
    assert dup.name == f"dup(split({rank // 4},{rank % 4}))" and log[-1][0] == "Dup"
    # An equal view (another construction of it) shares the primed communicator.
    assert group_view.group_mapping(adp_mapping(world, rank)).mnnvl_workspace_comm() is not None


def test_ops_seam_dups_the_primed_comm_and_never_splits_the_world(fresh_comms, monkeypatch):
    log = []
    world = _Comm(log, "world")
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: world)
    monkeypatch.setattr(dist_ops, "mpi_disabled", lambda: False)
    view = group_view.group_mapping(adp_mapping(8, 6))
    # Before priming: the stock Split (colour = group, key = rank in the group).
    dist_ops._get_mnnvl_workspace_comm(view)
    assert log == [("Split", 1, 2)]
    group_view.prime_workspace_comm(view, split=world.Split)
    log.clear()
    for _ in range(3):  # every workspace build after priming: a Dup over the group, no world Split
        dist_ops._get_mnnvl_workspace_comm(view)
    assert [entry[0] for entry in log] == ["Dup"] * 3


def test_ops_seam_unchanged_for_a_plain_mapping(monkeypatch):
    log = []
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: _Comm(log, "world"))
    monkeypatch.setattr(dist_ops, "mpi_disabled", lambda: False)
    plain = Mapping(world_size=8, rank=5, gpus_per_node=4, tp_size=4, pp_size=2)
    assert not hasattr(plain, "mnnvl_workspace_comm")
    dist_ops._get_mnnvl_workspace_comm(plain)
    assert log == [("Split", 1, 1)]


def test_prime_is_a_no_op_without_mpi(fresh_comms, monkeypatch):
    import tensorrt_llm._utils as utils

    monkeypatch.setattr(utils, "mpi_disabled", lambda: True)
    assert not group_view.prime_workspace_comm(group_view.group_mapping(adp_mapping(8, 1)))


# =========================================================================== F4: stage agreements over the world
def test_agree_stage_passes_and_raises_on_every_rank(distributed):
    world = adp_mapping(8, 0)
    hyb._agree_stage(world, "adopt", None)
    distributed.rewrite[8] = lambda rank, item: "adopt: boom" if rank == 6 else item
    distributed.groups.clear()
    with pytest.raises(ValueError, match=r"adopt: boom \(on TP ranks \[6\] of 8\)"):
        hyb._agree_stage(world, "adopt", None)


class _ThreadWorld:
    """A real all-gather among threads (one per rank): a barrier with a timeout, so a skipped collective shows up as
    a broken barrier instead of a hang."""

    def __init__(self, size, timeout=10.0):
        self.size, self.timeout = size, timeout
        self.slots = [None] * size
        self.barrier = threading.Barrier(size, timeout=timeout)
        self.collectives = [0] * size

    def handle(self, rank):
        world = self

        class _Handle:
            def tp_allgather(self, item, small_payload=False):
                world.collectives[rank] += 1
                world.slots[rank] = item
                world.barrier.wait()
                out = list(world.slots)
                world.barrier.wait()
                return out

        return _Handle()


def _run_ranks(size, body):
    """Run ``body(rank)`` on ``size`` threads; return each rank's outcome (``"ok"`` or the exception)."""
    out = [None] * size

    def run(rank):
        try:
            out[rank] = body(rank)
        except BaseException as exc:  # noqa: BLE001
            out[rank] = exc

    threads = [threading.Thread(target=run, args=(rank,)) for rank in range(size)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
        assert not thread.is_alive(), "a rank hung"
    return out


def _core_after_adopt(text_model, plan, capability):
    text_model._plan = plan
    text_model._layer_kwargs = {}
    text_model._wide_hop = None


@pytest.mark.parametrize("failing_group", [None, 0, 1])
def test_install_stages_raise_on_every_rank_when_one_group_refuses(monkeypatch, failing_group):
    """DP2TP4: group ``failing_group``'s adopt refuses on every one of its ranks. Every rank of BOTH groups raises at
    the stage agreement (none waits in a collective the other group skipped); with no failure every rank installs."""
    world = _ThreadWorld(8)

    class _Distributed:
        @staticmethod
        def get(mapping):
            return world.handle(int(mapping.rank))

    monkeypatch.setattr(dispatch, "Distributed", _Distributed)
    plan = dispatch.plan_of("preattn_prep")

    def body(rank):
        text_model = SimpleNamespace()

        def adopt(model, plan_, capability):
            if failing_group is not None and rank // 4 == failing_group:
                raise ValueError(f"group {failing_group} refused split-KV")
            _core_after_adopt(model, plan_, capability)

        wide, rows = hyb.install_stages(
            text_model, plan, (10, 3), adp_mapping(8, rank), "view", rows_on=False, adopt=adopt
        )
        assert text_model._comm_mapping == "view" and isinstance(text_model._decode, hyb.DecodeTarget)
        return (wide, rows)

    out = _run_ranks(8, body)
    if failing_group is None:
        assert out == [("off", "off")] * 8
    else:
        for result in out:
            assert isinstance(result, ValueError), result
            assert f"group {failing_group} refused split-KV" in str(result)
            assert str(failing_group * 4) in str(result)  # names the ranks
    # Exactly one world collective per rank (the adopt stage), on every rank.
    assert world.collectives == [1] * 8


def test_install_stages_s1d_failure_raises_everywhere(monkeypatch):
    world = _ThreadWorld(8)

    class _Distributed:
        @staticmethod
        def get(mapping):
            return world.handle(int(mapping.rank))

    monkeypatch.setattr(dispatch, "Distributed", _Distributed)
    plan = dispatch.plan_of("preattn_prep")

    def body(rank):
        def rows_install(model, view):
            if rank == 5:
                raise RuntimeError("row-slice unpool transport failed on at least one rank")
            return SimpleNamespace(sites=(1, 2))

        return hyb.install_stages(
            SimpleNamespace(),
            plan,
            (10, 3),
            adp_mapping(8, rank),
            "view",
            rows_on=True,
            adopt=_core_after_adopt,
            rows_install=rows_install,
        )

    out = _run_ranks(8, body)
    assert all(isinstance(result, ValueError) and "unpool_rows" in str(result) for result in out), out
    assert world.collectives == [2] * 8  # adopt + S1d


# ============================================================================================ S1b at load
def _wide_call(factory):
    return tep_layers.WideHopCall(SimpleNamespace(max_rows=512), (), factory, min_rows=9)


def test_wide_hop_built_at_load_and_never_later(distributed, monkeypatch):
    built = []
    call = _wide_call(lambda: built.append(1) or SimpleNamespace(max_rows=1024))
    what = hyb.build_wide_hop_at_load(call, adp_mapping(8, 0), free_bytes=lambda: 1 << 40)
    assert built == [1] and call.wide is not None and call.wide_factory is None
    assert "built at load" in what
    assert distributed.groups[8].calls == 1  # one world agreement
    # Steps above 512 rows now arm on the load-time transport, captured or not; nothing is built.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert call.takes(600) and call.takes(1024) and call.takes(100)
    assert call.workspace_for(600) is call.wide and call.workspace_for(512) is call.served
    assert built == [1]
    hyb.DecodeTarget(SimpleNamespace(_plan=dispatch.plan_of("preattn_prep"), _layer_kwargs={}, _wide_hop=call))


def test_wide_hop_declined_on_every_rank_when_one_lacks_memory(distributed, monkeypatch):
    distributed.rewrite[8] = lambda rank, item: "12 MiB free" if rank == 3 else item
    call = _wide_call(lambda: pytest.fail("no rank may build it"))
    what = hyb.build_wide_hop_at_load(call, adp_mapping(8, 0), free_bytes=lambda: 1 << 40)
    assert call.wide is None and call.wide_factory is None and "12 MiB free" in what
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert not call.takes(600) and call.takes(512)  # above 512: the built-in o_proj all-reduce


def test_wide_hop_refused_locally_is_agreed(distributed):
    call = _wide_call(lambda: pytest.fail("no rank may build it"))
    what = hyb.build_wide_hop_at_load(call, adp_mapping(8, 0), free_bytes=lambda: 0)
    assert "MiB free" in what and call.wide is None and call.wide_factory is None


def test_lazy_factory_left_is_refused_by_the_decode_target():
    call = _wide_call(lambda: None)
    with pytest.raises(ValueError, match="B3"):
        hyb.DecodeTarget(SimpleNamespace(_plan=dispatch.plan_of("preattn_prep"), _layer_kwargs={}, _wide_hop=call))


def test_s1_switch_reads(monkeypatch):
    monkeypatch.setattr(hyb_switches, "_DISABLED", frozenset())
    assert hyb.unpool_rows_on() and hyb.s1_levers() == {"multi_request_post_attention_hop"}
    monkeypatch.setattr(hyb_switches, "_DISABLED", frozenset({hyb_switches.HYB_UNPOOL_ROWS}))
    assert not hyb.unpool_rows_on() and hyb.s1_levers() == {"multi_request_post_attention_hop"}


# ======================================================================================= S1d: slot arithmetic
@pytest.mark.parametrize("rows", [4, 8, 12, 16, 64, 256, 512, 1024])
def test_slots_tile_the_rows_as_the_moe_row_slice(rows):
    covered = []
    for rank in range(T):
        start, stop = unpool_rows.slot_rows(rank, rows)
        assert (start, stop, stop - start) == adp_groups.row_slice(rows, T, rank)
        covered.extend(range(start, stop))
    assert covered == list(range(rows))


@pytest.mark.parametrize("rows,served", [(4, True), (8, True), (1024, True), (0, False), (2, False), (6, False),
                                         (1028, False), (10, False)])
def test_rows_served(rows, served):
    assert unpool_rows.rows_served(rows) is served


def test_geometry_is_the_builtin_cluster_boundarys():
    assert [unpool_rows.cluster_for(rows) for rows in (1, 4, 8, 12, 32, 1024)] == [16, 8, 8, 4, 4, 4]
    assert unpool_rows.threads_for(8) == 128 and unpool_rows.threads_for(4) == 256
    for cluster in (4, 8, 16):
        assert unpool_rows.threads_for(cluster) * cluster * 8 == HIDDEN  # one vector per thread
    variants = unpool_rows.variants_for({(1e-6, 1e-5, False)})
    assert variants == [(4, True, 1e-6, 1e-5, False), (8, True, 1e-6, 1e-5, False)]
    assert unpool_rows.variant(256, True, 1e-6, 1e-5, False) in variants


def test_buffer_cycle_of_61_sites():
    buffers = unpool_rows.buffer_sequence(61)
    assert buffers[:4] == (0, 1, 0, 1) and buffers[-1] == 2
    unpool_rows.check_buffer_sequence(buffers)


# ======================================================================================= S1d: install
class _FakeWorkspace:
    """The row-slice workspace's interface on one CPU buffer that every emulated rank shares (a multicast store is
    visible in every copy, here trivially)."""

    def __init__(self, rank, shared, max_rows=64):
        self.rank, self.shared, self.max_rows = rank, shared, max_rows
        self.variants, self.watched = [], False

    def slot(self, buffer, rows):
        start, stop = unpool_rows.slot_rows(self.rank, rows)
        return self.shared[buffer, start:stop]

    def gathered(self, buffer, rows):
        return self.shared[buffer, :rows]

    def build_variants(self, variants):
        self.variants.extend(variants)

    def start_guard_watch(self):
        self.watched = True


def _bare(cls):
    obj = cls.__new__(cls)
    torch.nn.Module.__init__(obj)
    return obj


def _layer(world_mapping, index, unpooler=None):
    moe = _bare(mso.MuseSparkOpenMoE)
    moe.__dict__.update(
        layer_idx=index,
        mapping=world_mapping,
        _adp_group_tp=T,
        _adp_group_mapping=mso.adp_group_mapping(world_mapping, T),
        unpooler=unpooler if unpooler is not None else SimpleNamespace(),
    )
    join = _bare(mso.MuseSparkOpenGatedResidual)
    join.__dict__.update(_fused_enabled=True, _preqkv_norm_fp32=False)
    return SimpleNamespace(
        feed_forward=moe,
        add_ffn=join,
        post_ffn_norm=SimpleNamespace(gain=lambda: None, variance_epsilon=1e-6),
        pre_qkv_proj_norm=SimpleNamespace(use_gemma=True, variance_epsilon=1e-5),
    )


def _model(rank, layers=5, world=8, unpoolers=None):
    m = adp_mapping(world, rank)
    return SimpleNamespace(
        layers=[_layer(m, i, (unpoolers or {}).get(i)) for i in range(layers)]
    ), group_view.group_mapping(m)


def test_refusals_clean_model(grouped):
    model, view = _model(5)
    assert hyb_moe.refusals(model.layers, view) == []


def test_refusals_name_the_layer(grouped):
    model, view = _model(5)
    model.layers[1].add_ffn._fused_enabled = False
    model.layers[2].feed_forward.__class__ = hyb_moe.MuseSparkOpenHybRowsMoE
    model.layers[3].pre_qkv_proj_norm = SimpleNamespace(use_gemma=False, variance_epsilon=1e-5)
    other = group_view.group_mapping(adp_mapping(8, 1))  # group 0, the model is group 1's
    reasons = hyb_moe.refusals(model.layers, view)
    assert any(r.startswith("layer 1:") and "fused residual join is off" in r for r in reasons)
    assert any(r.startswith("layer 2:") and "MuseSparkOpenHybRowsMoE" in r for r in reasons)
    assert any(r.startswith("layer 2:") and "Gemma" in r for r in reasons)
    assert any("gathers over ranks [4, 5, 6, 7], the group view is [0, 1, 2, 3]" in r
               for r in hyb_moe.refusals(_model(5)[0].layers, other))
    assert "at least two fused boundaries" in hyb_moe.refusals(model.layers[:2], view)[0]


def test_install_reclasses_every_site_but_the_last(grouped, distributed, monkeypatch):
    monkeypatch.setattr(unpool_rows, "available", lambda: True)
    claimed = SimpleNamespace(publish=None, publish_policy=None, site=None)
    unpooler = SimpleNamespace(_low_m_dispatcher=claimed)
    model, view = _model(5, layers=6, unpoolers={0: unpooler})
    shared = torch.zeros(3, 64, HIDDEN, dtype=torch.bfloat16)
    made = []

    def factory(v, max_rows):
        made.append((v, max_rows))
        return _FakeWorkspace(1, shared)

    call = hyb_moe.install(model, view, workspace_factory=factory)
    assert made == [(view, unpool_rows.MAX_ROWS)]
    assert [buffer for _, _, buffer in call.sites] == [0, 1, 0, 1, 2]
    for layer in model.layers[:-1]:
        assert type(layer.feed_forward) is hyb_moe.MuseSparkOpenHybRowsMoE
        assert type(layer.add_ffn) is hyb_moe.MuseSparkOpenHybRowsJoin
    assert type(model.layers[-1].feed_forward) is mso.MuseSparkOpenMoE
    assert type(model.layers[-1].add_ffn) is mso.MuseSparkOpenGatedResidual
    # Layer 0's unpool GEMM carries the producer policy (flashinfer kernels store into the slot); the others copy.
    assert call.sites[0][0]._rows_dispatcher is claimed and claimed.publish_policy.owner == hyb_moe.POLICY_OWNER
    assert claimed.publish_policy.direct == dense.FLASHINFER_FAMILIES
    assert all(moe._rows_dispatcher is None for moe, _, _ in call.sites[1:])
    assert call.workspace.variants == [(4, True, 1e-6, 1e-5, False), (8, True, 1e-6, 1e-5, False)]
    assert call.workspace.watched
    # Two agreements over the group (checks, variants), none over the world.
    assert set(distributed.groups) == {4} and distributed.groups[4].calls == 2


def test_install_refusal_changes_nothing(grouped, distributed, monkeypatch):
    monkeypatch.setattr(unpool_rows, "available", lambda: True)
    model, view = _model(5)
    distributed.rewrite[4] = lambda rank, item: "layer 0: no" if rank == 2 else item
    with pytest.raises(ValueError, match="layer 0: no"):
        hyb_moe.install(model, view, workspace_factory=lambda *a: pytest.fail("built after a refusal"))
    assert all(type(layer.feed_forward) is mso.MuseSparkOpenMoE for layer in model.layers)


def test_install_refuses_without_the_kernel(grouped, distributed, monkeypatch):
    monkeypatch.setattr(unpool_rows, "available", lambda: False)
    model, view = _model(5)
    with pytest.raises(ValueError, match="unavailable"):
        hyb_moe.install(model, view, workspace_factory=lambda *a: pytest.fail("built after a refusal"))


def test_policy_owner_conflict_is_refused(grouped, distributed, monkeypatch):
    monkeypatch.setattr(unpool_rows, "available", lambda: True)
    held = dense.PublishPolicy("unpool_direct", dense.FLASHINFER_FAMILIES, unpool_rows.publish_copy)
    taken = SimpleNamespace(publish=None, publish_policy=held, site=None)
    model, view = _model(5, unpoolers={1: SimpleNamespace(_low_m_dispatcher=taken)})
    with pytest.raises(ValueError, match="layer 1: the unpool GEMM already publishes for unpool_direct"):
        hyb_moe.install(model, view, workspace_factory=lambda *a: pytest.fail("built after a refusal"))
    assert all(type(layer.feed_forward) is mso.MuseSparkOpenMoE for layer in model.layers)


# =================================================================================== S1d: the armed MoE
def _rowwise(x):
    """A row-wise stand-in for the MoE block (router .. unpool), BF16 in and out."""
    return (torch.tanh(x.float()) * 3 + x.float().sum(-1, keepdim=True) / 64).to(torch.bfloat16)


class _Meta:
    def __init__(self, tokens):
        self.all_rank_num_tokens = tokens


def _armed_moe(rank, workspace, buffer, seen, direct=None):
    moe = _bare(hyb_moe.MuseSparkOpenHybRowsMoE)
    m = adp_mapping(8, rank)
    moe.__dict__.update(
        layer_idx=3,
        mapping=m,
        _adp_group_tp=T,
        _adp_group_mapping=mso.adp_group_mapping(m, T),
        nvtx=mso.LayerNvtx("moe", 3, ("group_gather",)),
        _rows_armed=(workspace, buffer),
        _rows_dispatcher=direct,
    )

    def forward_rows(x, attn_metadata):
        published = direct is not None and direct.publish is not None
        seen.append((x.shape[0], list(attn_metadata.all_rank_num_tokens), published))
        out = _rowwise(x)
        if direct is not None and direct.publish is not None:
            # The dense_gemms dispatcher took the call: the GEMM stored straight into the slot.
            direct.publish.copy_(out)
            return direct.publish
        return out

    moe.__dict__["_forward_rows"] = forward_rows
    return moe


@pytest.mark.parametrize("rows", [4, 8, 32, 64])
@pytest.mark.parametrize("producer", ["copy", "gemm"])
def test_armed_moe_publishes_and_returns_the_gathered_rows_bitwise(grouped, rows, producer):
    torch.manual_seed(rows)
    hidden = torch.randn(rows, HIDDEN).to(torch.bfloat16)
    shared = torch.full((3, 64, HIDDEN), float("nan"), dtype=torch.bfloat16)
    stock = [rows] * T + [12] * T
    buffer = 1
    outs = []
    for rank in (4, 5, 6, 7):  # group 1, every rank publishes its slice into the one transport
        seen = []
        direct = SimpleNamespace(publish=None) if producer == "gemm" else None
        workspace = _FakeWorkspace(rank % 4, shared)
        moe = _armed_moe(rank, workspace, buffer, seen, direct)
        meta = _Meta(list(stock))
        with mock.patch.object(mso, "allgather", lambda *a, **k: pytest.fail("the armed MoE must not all-gather")):
            outs.append(mso.MuseSparkOpenMoE.forward(moe, hidden, meta))
        width = rows // T
        assert seen == [(width, [width] * T + [3] * T, producer == "gemm")]
        assert meta.all_rank_num_tokens == stock
        if direct is not None:
            assert direct.publish is None  # disarmed after the call
        assert outs[-1].data_ptr() == shared[buffer].data_ptr()
    # Every rank returns the transport's buffer; it holds the built-in group all-gather's bytes.
    want = torch.cat([_rowwise(hidden[r * (rows // T):(r + 1) * (rows // T)]) for r in range(T)])
    assert torch.equal(shared[buffer, :rows], want)
    for out in outs:
        assert torch.equal(out, want)


def test_unarmed_moe_is_the_builtin_path(grouped):
    rows = 8
    hidden = torch.randn(rows, 16).to(torch.bfloat16)
    moe = _armed_moe(1, None, 0, [])
    moe._rows_armed = None

    def gather(out, mapping, dim=0):
        return torch.cat([_rowwise(hidden[r * 2:(r + 1) * 2]) for r in range(T)])

    with mock.patch.object(mso, "allgather", gather):
        got = mso.MuseSparkOpenMoE.forward(moe, hidden, _Meta([rows] * 8))
    assert torch.equal(got, _rowwise(hidden))


@pytest.mark.parametrize("rows", [5, 6])
def test_armed_moe_refuses_a_call_without_four_equal_slices(grouped, rows):
    moe = _armed_moe(0, _FakeWorkspace(0, torch.zeros(3, 64, HIDDEN, dtype=torch.bfloat16)), 0, [])
    with pytest.raises(RuntimeError, match="four equal slices"):
        mso.MuseSparkOpenMoE.forward(moe, torch.zeros(rows, HIDDEN, dtype=torch.bfloat16), _Meta([rows] * 8))


# =================================================================================== S1d: the armed join
def _join(armed):
    join = _bare(hyb_moe.MuseSparkOpenHybRowsJoin)
    join.__dict__.update(
        _rows_armed=armed,
        _preqkv_norm_fp32=True,
        coefficients=lambda: (torch.ones(HIDDEN), torch.ones(HIDDEN)),
    )
    return join


def test_armed_join_launches_the_row_slice_boundary(monkeypatch):
    shared = torch.zeros(3, 64, HIDDEN, dtype=torch.bfloat16)
    workspace = _FakeWorkspace(0, shared)
    calls = []
    monkeypatch.setattr(unpool_rows, "row_slice_boundary", lambda *a: calls.append(a) or ("u", "n"))
    rows = 16
    residual = torch.zeros(rows, HIDDEN)
    norm = SimpleNamespace(use_gemma=True, weight=torch.zeros(HIDDEN, dtype=torch.bfloat16), variance_epsilon=1e-5)
    gain = torch.ones(HIDDEN, dtype=torch.bfloat16)
    out = _join((workspace, 2))._add_after_rmsnorm_and_norm(residual, workspace.gathered(2, rows), 1e-6, norm, gain)
    assert out == ("u", "n")
    (ws, buffer, res, g, _alpha, _beta, weight, post, pre, fp32), = calls
    assert ws is workspace and buffer == 2 and res is residual and g is gain and weight is norm.weight
    assert (post, pre, fp32) == (1e-6, 1e-5, True)


@pytest.mark.parametrize("case", ["other_buffer", "copied_branch", "rows_not_served", "fp16_residual"])
def test_armed_join_raises_on_any_other_call(monkeypatch, case):
    shared = torch.zeros(3, 64, HIDDEN, dtype=torch.bfloat16)
    workspace = _FakeWorkspace(0, shared)
    monkeypatch.setattr(unpool_rows, "row_slice_boundary", lambda *a: pytest.fail("launched"))
    rows = 6 if case == "rows_not_served" else 8
    residual = torch.zeros(rows, HIDDEN, dtype=torch.float16 if case == "fp16_residual" else torch.float32)
    branch = {
        "other_buffer": shared[1, :rows],
        "copied_branch": shared[2, :rows].clone(),
    }.get(case, shared[2, :rows])
    norm = SimpleNamespace(use_gemma=True, weight=torch.zeros(HIDDEN, dtype=torch.bfloat16), variance_epsilon=1e-5)
    with pytest.raises(RuntimeError, match="not the fused boundary's"):
        _join((workspace, 2))._add_after_rmsnorm_and_norm(residual, branch, 1e-6, norm, None)


def test_unarmed_join_is_the_builtin(monkeypatch):
    seen = []
    monkeypatch.setattr(
        mso.MuseSparkOpenGatedResidual, "_add_after_rmsnorm_and_norm", lambda self, *a: seen.append(a) or "builtin"
    )
    assert _join(None)._add_after_rmsnorm_and_norm(1, 2, 3, 4, 5) == "builtin" and seen == [(1, 2, 3, 4, 5)]


# =================================================================================== S1d: per-step arming
def _sites(n=3):
    workspace = SimpleNamespace(max_rows=1024)
    sites = [(SimpleNamespace(_rows_armed=None), SimpleNamespace(_rows_armed=None), b)
             for b in unpool_rows.buffer_sequence(n)]
    return hyb_moe.RowsUnpool(workspace, sites)


def test_rows_unpool_takes_captured_served_rows_only(monkeypatch):
    call = _sites()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert not call.takes(64)  # eager steps keep the built-in path
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert [call.takes(rows) for rows in (4, 8, 64, 1024, 2, 6, 1028)] == [True] * 4 + [False] * 3


def test_rows_unpool_arms_and_disarms_every_site_on_any_exit():
    call = _sites()
    with pytest.raises(KeyError):
        with call.armed(16):
            assert [moe._rows_armed for moe, _, _ in call.sites] == [(call.workspace, b) for b in (0, 1, 2)]
            assert [join._rows_armed for _, join, _ in call.sites] == [(call.workspace, b) for b in (0, 1, 2)]
            raise KeyError("step failed")
    assert all(moe._rows_armed is None and join._rows_armed is None for moe, join, _ in call.sites)


def test_rows_unpool_refuses_a_cycle_reusing_a_buffer():
    with pytest.raises(ValueError, match="both use"):
        hyb_moe.RowsUnpool(SimpleNamespace(max_rows=64), [(None, None, 0), (None, None, 0)])


@pytest.mark.parametrize("capturing,rows,armed", [(True, 16, True), (True, 10, False), (False, 16, False)])
def test_decode_target_arms_the_sites_for_the_step(monkeypatch, capturing, rows, armed):
    call = _sites()
    seen = []

    def tep_forward(self, attn_metadata, input_ids=None, position_ids=None, inputs_embeds=None, **kwargs):
        seen.append([moe._rows_armed is not None for moe, _, _ in call.sites])
        return "hidden"

    monkeypatch.setattr(hyb._tep.DecodeTarget, "forward", tep_forward)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    target = hyb.DecodeTarget(
        SimpleNamespace(_plan=dispatch.plan_of("preattn_prep"), _layer_kwargs={}, _hyb_rows_unpool=call)
    )
    assert target.forward(None, input_ids=torch.zeros(rows, dtype=torch.int32)) == "hidden"
    assert seen == [[armed] * 3]
    assert all(moe._rows_armed is None for moe, _, _ in call.sites)


def test_decode_target_logs_the_s1d_arming_once_per_captured_row_count(monkeypatch):
    """Review G9: one ``S1d armed`` / ``S1d not armed`` line per captured row count, none on eager steps."""
    call = _sites()
    lines = []
    monkeypatch.setattr(hyb._tep.DecodeTarget, "forward", lambda self, *a, **k: "hidden")
    monkeypatch.setattr(hyb.logger, "info", lambda msg: lines.append(msg))
    target = hyb.DecodeTarget(
        SimpleNamespace(_plan=dispatch.plan_of("preattn_prep"), _layer_kwargs={}, _hyb_rows_unpool=call)
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    for rows in (16, 16, 10, 64, 10):
        target.forward(None, input_ids=torch.zeros(rows, dtype=torch.int32))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    target.forward(None, input_ids=torch.zeros(32, dtype=torch.int32))
    assert lines == [
        f"{hyb.TAG} S1d armed: captured decode step of 16 rows on the row-slice transport",
        f"{hyb.TAG} S1d not armed: captured decode step of 10 rows has no slot layout",
        f"{hyb.TAG} S1d armed: captured decode step of 64 rows on the row-slice transport",
    ]
