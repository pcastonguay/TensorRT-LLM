# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""H4: disaggregated KV transfer into attention-DP groups (adp_groups, ``TRTLLM_ADPTP_ATTN_TP``). CPU only.

ctx TEP4 (tp 4, no attention DP, 4 KV heads per rank) -> gen DPxTP4-EPz (tp 4G, attention DP, groups of 4 consecutive
ranks, 4 KV heads per rank). With the switch the gen rank info advertises ``dp_size = G``, ``dp_rank = group``; the
Python transceiver's overlap math then pairs ctx rank r with gen rank ``4g + r`` (one writer, whole-page IntactMapper,
aux from every ctx rank to its paired gen rank), and the gen ranks of a group agree on transfer completion through a
group-scoped consensus (the request reaches TRANS_COMPLETE on all 4 ranks in the same iteration).

Covers (H4 transfer design, test plan): T1 two-sided overlap ctx TEP4 -> gen DP1/2/8 x TP4
(target + DFlash draft views, aux / first-token ownership, expected counts), T2 t = 2 (head slicing, generality),
T3 the DEP (t = 1) regression, T4 RankInfo default-off / grouped, T5 group consensus (threads stand in for the ranks
of two groups), T6 the factory refusal, the executor's transceiver gate, explicit group attention_dp_rank, the MPI
group all-gather.
"""

import os
import threading
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from tensorrt_llm import bindings
from tensorrt_llm._torch import adp_groups
from tensorrt_llm._torch.disaggregation.base.transfer import SessionStatus, WaitResult
from tensorrt_llm._torch.disaggregation.native import rank_info as rank_info_module
from tensorrt_llm._torch.disaggregation.native.mixers.attention.peer import (
    HNDHeadMismatchMapper,
    IntactMapper,
)
from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import KVRegionExtractorV1
from tensorrt_llm._torch.disaggregation.resource.page import (
    BUFFER_ENTRY_DTYPE,
    AttentionLayerGroup,
    KVCachePageTable,
    LocalLayer,
    MapperKind,
    PhysicalPool,
    PhysicalPoolGroup,
    PoolView,
)
from tensorrt_llm.bindings import LlmRequestState

pytestmark = pytest.mark.cpu_only

ENVS = (adp_groups.ENV, adp_groups.LEGACY_ENV, adp_groups.CHECK_ENV, adp_groups.LEGACY_CHECK_ENV)
TPB, DIMS = 16, 8  # tokens per block, head dim (FP8: 1 byte per element)
TARGET_LAYERS, DRAFT_LAYERS = (0, 1, 2), (100,)  # global layer ids


@pytest.fixture
def clean_env(monkeypatch):
    for k in ENVS:
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def grouped4(clean_env, monkeypatch):
    monkeypatch.setenv(adp_groups.ENV, "4")


# ------------------------------------------------------------------------------------------------- rank info builders
def _layer_group(pool_group_idx, global_ids, heads):
    buf = heads * TPB * DIMS  # one K (or V) buffer of one layer in one block
    entries = []
    for i in range(len(global_ids)):
        entries.append((i, 2 * i * buf, buf))
        entries.append((i, 2 * i * buf + buf, buf))
    view = PoolView(
        pool_idx=0,
        buffer_entries=np.array(entries, dtype=BUFFER_ENTRY_DTYPE),
        pool_role=frozenset({"key", "value"}),
        mapper_kind=MapperKind.INDEXED,
        num_kv_heads=heads,
    )
    lg = AttentionLayerGroup(
        pool_group_idx=pool_group_idx,
        kv_head_num_per_rank=heads,
        sliding_window_size=None,
        local_layers=[LocalLayer(local_layer_id=i, global_layer_id=g) for i, g in enumerate(global_ids)],
        pool_views=[view],
    )
    pool = PhysicalPool(base_address=0x10000 * (pool_group_idx + 1), slot_bytes=2 * len(global_ids) * buf,
                        num_slots=64)
    return lg, PhysicalPoolGroup(pools=[pool])


def _page_table(heads, draft_heads=None):
    lgs, pgs = [], []
    lg, pg = _layer_group(0, TARGET_LAYERS, heads)
    lgs.append(lg)
    pgs.append(pg)
    if draft_heads is not None:
        lg, pg = _layer_group(1, DRAFT_LAYERS, draft_heads)
        lgs.append(lg)
        pgs.append(pg)
    return KVCachePageTable(tokens_per_block=TPB, layer_groups=lgs, pool_groups=pgs)


def _mapping(tp, tp_rank, adp):
    return SimpleNamespace(rank=tp_rank, tp_size=tp, tp_rank=tp_rank, pp_size=1, pp_rank=0, dp_size=1, cp_size=1,
                           cp_rank=0, enable_attention_dp=adp, world_size=tp, tp_group=list(range(tp)))


def _rank_info(name, mapping, heads, draft_heads=None, monkeypatch=None):
    """RankInfo.from_kv_cache_manager on a fake KV cache manager (the real C1 code path)."""
    pt = _page_table(heads, draft_heads)
    layers = list(TARGET_LAYERS) + (list(DRAFT_LAYERS) if draft_heads is not None else [])
    kvm = SimpleNamespace(
        mapping=mapping,
        num_kv_heads_per_layer=[heads] * len(layers),
        pp_layers=layers,
        tokens_per_block=TPB,
        head_dim=DIMS,
        dtype=bindings.DataType.FP8,
        kv_factor=2,
        layer_specs=[] if draft_heads is not None else None,
        draft_layer_ids=list(DRAFT_LAYERS) if draft_heads is not None else [],
    )
    with mock.patch.object(rank_info_module, "build_page_table_from_manager", lambda _: pt):
        ri = RankInfo.from_kv_cache_manager(name, kvm, device_id=0)
    ri.instance_rank = mapping.tp_rank
    return ri


def _ctx_ri(r, heads=4, draft_heads=None):
    return _rank_info("ctx", _mapping(4, r, adp=False), heads, draft_heads)


def _gen_ri(rank, tp, heads=4, draft_heads=None):
    return _rank_info("gen", _mapping(tp, rank, adp=True), heads, draft_heads)


def _registrar(self_ri, peer_ri):
    reg = PeerRegistrar(self_ri, KVRegionExtractorV1(self_ri.page_table))
    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
    return reg


# ------------------------------------------------------------------------------------------------- T4: rank info C1
class TestRankInfo:

    def test_default_off_equals_stock(self, clean_env):
        for rank in range(8):
            ri = _gen_ri(rank, 8, heads=16)
            assert (ri.dp_size, ri.dp_rank) == (8, rank)  # stock: dp = tp, dp_rank = tp_rank
            assert ri.tp_size_per_dp_group == 1
        ctx = _ctx_ri(2)
        assert (ctx.dp_size, ctx.dp_rank, ctx.tp_size_per_dp_group) == (1, 0, 4)

    @pytest.mark.parametrize("tp", [4, 8, 32])
    def test_grouped(self, grouped4, tp):
        for rank in range(tp):
            ri = _gen_ri(rank, tp)
            assert ri.dp_size == tp // 4 and ri.dp_rank == rank // 4
            assert ri.tp_size_per_dp_group == 4
            assert ri.attention.enable_attention_dp and ri.attention.kv_heads_per_rank == 4
            assert RankInfo.from_bytes(ri.to_bytes()).dp_rank == rank // 4  # what goes on the wire

    def test_switch_does_not_touch_tp_ctx(self, grouped4):
        ctx = _ctx_ri(3)  # TEP4 ctx: no attention DP, the switch is inert
        assert (ctx.dp_size, ctx.dp_rank, ctx.tp_size_per_dp_group) == (1, 0, 4)


# ------------------------------------------------------------------------------- T1: ctx TEP4 -> gen G x TP4, 1:1
class TestOverlapTep4ToGroups:

    @pytest.mark.parametrize("num_groups", [1, 2, 8])
    @pytest.mark.parametrize("draft_heads", [None, 1, 2])
    def test_two_sided_pairing(self, grouped4, num_groups, draft_heads):
        tp = 4 * num_groups
        for g in range(num_groups):
            for r in range(4):
                gen_rank = 4 * g + r
                ctx = _ctx_ri(r, draft_heads=draft_heads)
                gen = _gen_ri(gen_rank, tp, draft_heads=draft_heads)
                assert gen.num_draft_layers == ctx.num_draft_layers

                # Sender: ctx rank r, request routed to group g (the gen peer's advertised dp_rank).
                tx = _registrar(ctx, gen)
                ov = tx.get_peer_overlap(gen, gen.dp_rank)
                assert ov.ranks == [gen_rank]  # exactly the group's attention-TP rank r
                assert ov.overlap_tp_size == 1
                assert (ov.duplicate_head_factor, ov.peer_duplicate_head_factor) == (1, 1)
                assert len(ov.ranks) == 1  # Sender expected_count: one RecvReqInfo per request
                for lg in range(len(ctx.page_table.layer_groups)):
                    assert isinstance(tx.get_kv_map(gen, (lg, 0), (lg, 0)), IntactMapper)  # whole pages
                    assert tx.should_send_pool(ov, gen, lg, 0)
                assert tx.should_send_aux(gen)  # aux (first gen tokens + drafts): every ctx rank to its pair

                # Receiver: gen rank 4g + r, ctx-first request (ContextPhaseParams.ctx_dp_rank = 0 from a TEP ctx).
                rx = _registrar(gen, ctx)
                ov = rx.get_peer_overlap(ctx, 0)
                assert ov.ranks == [r]
                assert len(ov.ranks) == 1  # expected_transfers (KV and aux)
                for lg in range(len(gen.page_table.layer_groups)):
                    assert isinstance(rx.get_kv_map(ctx, (lg, 0), (lg, 0)), IntactMapper)

    def test_every_gen_rank_has_one_writer(self, grouped4):
        """Over the whole H32 shape (DP8TP4-EP32) each gen rank receives from exactly one ctx rank, and each ctx rank
        sends to exactly one rank per group (no incast, no duplicate writers)."""
        tp = 32
        writers = {rank: [] for rank in range(tp)}
        for r in range(4):
            ctx = _ctx_ri(r)
            for g in range(8):
                gen = _gen_ri(4 * g, tp)  # any rank of group g advertises dp_rank g
                for target in _registrar(ctx, gen).get_peer_overlap(gen, g).ranks:
                    writers[target].append(r)
        assert writers == {rank: [rank % 4] for rank in range(tp)}

    def test_base_rank_info_would_fan_in(self, clean_env):
        """Why C1 is needed: the stock RankInfo (dp = tp under ADP) of a 4-head gen rank claims one TP rank per DP
        rank, so the receiver expects 4 ctx writers with head slicing into a 4-head slot (wrong bytes)."""
        gen = _gen_ri(5, 8)  # 4 heads per rank, but advertised as dp 8 / tp-per-dp 1
        assert gen.tp_size_per_dp_group == 1
        rx = _registrar(gen, _ctx_ri(1))
        assert rx.get_peer_overlap(_ctx_ri(1), 0).ranks == [0, 1, 2, 3]


# ------------------------------------------------------------------------------- T2 / T3: t = 2 and DEP regression
class TestOtherShapes:

    def test_t2_two_writers_head_slices(self, clean_env, monkeypatch):
        monkeypatch.setenv(adp_groups.ENV, "2")
        tp = 8  # DP4TP2: 16 heads / 2 = 8 heads per gen rank
        for gen_rank in range(tp):
            g, r2 = divmod(gen_rank, 2)
            gen = _gen_ri(gen_rank, tp, heads=8)
            assert (gen.dp_size, gen.dp_rank, gen.tp_size_per_dp_group) == (4, g, 2)
            ctx = _ctx_ri(0)
            rx = _registrar(gen, ctx)
            assert rx.get_peer_overlap(ctx, 0).ranks == [2 * r2, 2 * r2 + 1]
            assert isinstance(rx.get_kv_map(ctx, (0, 0), (0, 0)), HNDHeadMismatchMapper)
        for r in range(4):
            gen = _gen_ri(2 * 3, tp, heads=8)  # group 3
            assert _registrar(_ctx_ri(r), gen).get_peer_overlap(gen, 3).ranks == [2 * 3 + r // 2]

    def test_dep_unchanged(self, clean_env):
        tp = 8  # DEP8: every rank holds all 16 heads
        for k in range(tp):
            gen = _gen_ri(k, tp, heads=16)
            ctx = _ctx_ri(0)
            rx = _registrar(gen, ctx)
            assert rx.get_peer_overlap(ctx, 0).ranks == [0, 1, 2, 3]  # 4-way fan-in
            assert isinstance(rx.get_kv_map(ctx, (0, 0), (0, 0)), HNDHeadMismatchMapper)
            for r in range(4):
                tx = _registrar(_ctx_ri(r), gen)
                assert tx.get_peer_overlap(gen, k).ranks == [k]
                assert tx.should_send_aux(gen) == (r == 0)  # one aux writer per DEP rank


# ------------------------------------------------------------------------------------- T5: group consensus (threads)
class _GroupBus:
    """In-process stand-in for the MPI group communicators: one barrier-based all-gather per group."""

    def __init__(self):
        self._lock = threading.Lock()
        self._groups = {}
        self.calls = []

    def allgather(self, rank, obj, group_ranks):
        key = tuple(group_ranks)
        with self._lock:
            if key not in self._groups:
                self._groups[key] = (threading.Barrier(len(key)), {})
            barrier, slots = self._groups[key]
            self.calls.append((rank, key))
        slots[rank] = obj
        barrier.wait(timeout=30)
        out = [slots[r] for r in key]
        barrier.wait(timeout=30)
        return out


class _Dist:

    def __init__(self, rank, bus):
        self.rank = rank
        self._bus = bus

    def adp_group_allgather(self, obj, group_ranks):
        return self._bus.allgather(self.rank, obj, group_ranks)

    def pp_allgather(self, obj):
        raise AssertionError("no pp collective expected")

    def allgather(self, obj):
        raise AssertionError("no world collective expected")

    def tp_allgather(self, obj, **_):
        raise AssertionError("no tp collective expected")


class _RxSession:

    def __init__(self):
        self.done = False
        self.failed = False
        self.closed = False
        self.status = SessionStatus.TRANSFERRING
        self.transfer_end_time = None
        self.kv_cache_size_bytes = 0

    def is_completed(self):
        return self.done

    def has_failed(self):
        return self.failed

    def wait_complete(self, blocking=True):
        if self.failed:
            return WaitResult.FAILED
        return WaitResult.COMPLETED if self.done else None

    def kv_write_verified(self):
        return True

    def close(self):
        self.closed = True
        return True


class _Req:

    def __init__(self, rid):
        self.py_request_id = rid
        self.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        self.py_disaggregated_params = None
        self.prompt_len = 64
        self.py_kv_cache_xfer_bytes = 0

    def set_kv_cache_transfer_end(self, _):
        pass

    def set_kv_cache_size(self, _):
        pass


def _transceiver(rank, world, bus):
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    tc = object.__new__(KvCacheTransceiverV2)
    m = _mapping(world, rank, adp=True)
    tc._mapping = m
    tc._dist = _Dist(rank, bus)
    tc._kv_cache_manager = SimpleNamespace()
    tc._fp4_mla_bridge_enabled = False
    tc._dp_rank = adp_groups.dp_rank(m)
    tc._init_sync_policy()
    tc._recv_sessions, tc._recv_reqs = {}, {}
    tc._send_sessions, tc._send_reqs = {}, {}
    tc._ever_had_recv_session = True
    tc._instance_name = "gen"
    return tc


def _run_ranks(tcs, fn):
    out, errs = [None] * len(tcs), []

    def body(i):
        try:
            out[i] = fn(tcs[i])
        except BaseException as e:  # noqa: BLE001 - surfaced below
            errs.append(e)

    threads = [threading.Thread(target=body, args=(i, )) for i in range(len(tcs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errs, errs
    return out


class TestGroupConsensus:
    WORLD = 8  # DP2TP4

    def _setup(self, rids_per_group):
        bus = _GroupBus()
        tcs = _run_ranks(list(range(self.WORLD)), lambda rank: _transceiver(rank, self.WORLD, bus))
        sessions = {}
        for tc in tcs:
            for rid in rids_per_group[tc._dp_rank]:
                s = _RxSession()
                tc._recv_sessions[rid] = s
                tc._recv_reqs[rid] = _Req(rid)
                sessions[(tc._mapping.rank, rid)] = s
        return bus, tcs, sessions

    def test_policy(self, grouped4):
        bus = _GroupBus()
        tcs = _run_ranks(list(range(self.WORLD)), lambda rank: _transceiver(rank, self.WORLD, bus))
        for tc in tcs:
            assert tc._adp_group_tp == 4 and tc._gen_need_sync
            assert tc._adp_group_ranks == adp_groups.group_tp_ranks(tc._mapping.rank // 4, 4)
            assert tc._dp_rank == tc._mapping.rank // 4
        # init created each group's communicator with one collective on every rank of the group, nothing else
        assert sorted(bus.calls) == sorted((r, tuple(adp_groups.group_tp_ranks(r // 4, 4))) for r in range(8))

    def test_completion_waits_for_the_whole_group(self, grouped4):
        _, tcs, sessions = self._setup({0: [7], 1: [9]})
        for rank in (0, 1, 2):  # rank 3 of group 0 has not received its shard yet
            sessions[(rank, 7)].done = True
        for rank in range(4, 8):  # group 1 complete
            sessions[(rank, 9)].done = True
        status = _run_ranks(tcs, lambda tc: tc.check_gen_transfer_status(0))
        for rank in range(4):
            assert status[rank].completed_request_ids == []
            assert tcs[rank]._recv_reqs[7].state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        for rank in range(4, 8):  # groups are independent
            assert status[rank].completed_request_ids == [9]
        sessions[(3, 7)].done = True
        status = _run_ranks(tcs, lambda tc: tc.check_gen_transfer_status(0))
        for rank in range(4):  # all four ranks flip in the same iteration (lockstep admission holds)
            assert status[rank].completed_request_ids == [7]
            assert 7 not in tcs[rank]._recv_sessions and sessions[(rank, 7)].closed

    def test_one_failed_rank_fails_the_group(self, grouped4):
        _, tcs, sessions = self._setup({0: [7], 1: []})
        for rank in range(4):
            sessions[(rank, 7)].done = rank != 2
            sessions[(rank, 7)].failed = rank == 2
        status = _run_ranks(tcs, lambda tc: tc.check_gen_transfer_status(0))
        for rank in range(4):
            assert status[rank].error_request_ids == [7]
            assert status[rank].completed_request_ids == []
        for rank in range(4, 8):
            assert status[rank].error_request_ids == [] and status[rank].completed_request_ids == []

    def test_ctx_consensus_is_group_scoped(self, grouped4):
        bus = _GroupBus()
        tcs = _run_ranks(list(range(self.WORLD)), lambda rank: _transceiver(rank, self.WORLD, bus))
        local = {0: [1, 2], 1: [1], 2: [1, 2], 3: [1, 2], 4: [5], 5: [5], 6: [5], 7: [5]}
        out = _run_ranks(tcs, lambda tc: tc._ctx_consensus(local[tc._mapping.rank]))
        assert out[:4] == [[1]] * 4 and out[4:] == [[5]] * 4

    def test_switch_off_no_collective(self, clean_env):
        from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

        tc = _transceiver(3, self.WORLD, None)  # _Dist would fail on any collective
        assert tc._adp_group_tp == 1 and tc._adp_group_ranks is None
        assert tc._gen_need_sync is False  # stock ADP pp1: per-rank decisions
        assert KvCacheTransceiverV2._adp_group_tp == 1
        tc._ever_had_recv_session = False
        assert tc.check_gen_transfer_status(0) == ([], [], [])  # stock short-circuit, no collective

    def test_refuses_non_mpi_dist(self, grouped4):
        from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

        class NoGroupDist(_Dist):

            def adp_group_allgather(self, obj, group_ranks):
                raise NotImplementedError("TorchDist has no attention-DP group all-gather")

        tc = object.__new__(KvCacheTransceiverV2)
        tc._mapping = _mapping(8, 1, adp=True)
        tc._dist = NoGroupDist(1, None)
        tc._kv_cache_manager = SimpleNamespace()
        tc._fp4_mla_bridge_enabled = False
        tc._dp_rank = 0
        with pytest.raises(ValueError, match="MPI"):
            tc._init_sync_policy()

    def test_refuses_mamba(self, grouped4):
        from tensorrt_llm._torch.disaggregation import transceiver as tmod

        class FakeMamba:
            pass

        tc = object.__new__(tmod.KvCacheTransceiverV2)
        tc._mapping = _mapping(8, 1, adp=True)
        tc._dist = _Dist(1, _GroupBus())
        tc._kv_cache_manager = FakeMamba()
        tc._fp4_mla_bridge_enabled = False
        tc._dp_rank = 0
        with mock.patch.object(tmod, "MambaHybridCacheManager", FakeMamba), pytest.raises(ValueError, match="Mamba"):
            tc._init_sync_policy()


# --------------------------------------------------------------------------- T6: factory, executor gate, routing, MPI
def _real_mapping(rank, world=8):
    from tensorrt_llm.mapping import Mapping

    return Mapping(world_size=world, tp_size=world, moe_ep_size=world, rank=rank, gpus_per_node=4,
                   enable_attention_dp=True)


class TestFactory:

    def _create(self, runtime, backend="NIXL"):
        from tensorrt_llm._torch.disaggregation import kv_cache_transceiver as kct
        from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig

        cfg = CacheTransceiverConfig(backend=backend, transceiver_runtime=runtime, max_tokens_in_buffer=4096)
        built = []

        class StubV2:

            def __init__(self, *args):
                built.append(args)

        with mock.patch("tensorrt_llm._torch.disaggregation.transceiver.KvCacheTransceiverV2", StubV2), \
                mock.patch.object(kct, "BindKvCacheTransceiver", lambda *a, **k: built.append(("cpp", a))):
            out = kct.create_kv_cache_transceiver(_real_mapping(1), mock.MagicMock(), mock.MagicMock(),
                                                  kct.AttentionTypeCpp.DEFAULT, cfg)
        return out, built

    def test_grouped_refuses_cpp_runtime(self, grouped4):
        with pytest.raises(ValueError, match="transceiver_runtime: PYTHON"):
            self._create("CPP")

    def test_grouped_python_nixl_ok(self, grouped4):
        out, built = self._create("PYTHON")
        assert type(out).__name__ == "StubV2" and len(built) == 1

    def test_switch_off_cpp_unchanged(self, clean_env):
        _, built = self._create("CPP")
        assert built and built[0][0] == "cpp"


class TestExecutorGate:

    def _executor(self, **kwargs):
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

        dist = SimpleNamespace(rank=1, mapping=_real_mapping(1), tp_size=8, tp_rank=1)
        engine = mock.MagicMock(enable_attention_dp=True)
        with mock.patch("torch.cuda.current_device", return_value=0), \
                mock.patch("torch.cuda.Stream", mock.MagicMock()):
            return PyExecutor(mock.MagicMock(), mock.MagicMock(), engine, mock.MagicMock(), dist, 16,
                              start_worker=False, **kwargs)

    @pytest.mark.parametrize("transceiver,refused", [(object(), True),
                                                     (SimpleNamespace(supports_adp_groups=True), False)])
    def test_only_group_aware_transceiver_passes(self, grouped4, transceiver, refused):
        seen = {}

        def spy(**kw):
            seen.update(kw)
            return "stop-here"  # abort the constructor right after the gate

        with mock.patch.object(adp_groups, "unsupported_with_groups", spy), pytest.raises(ValueError,
                                                                                          match="stop-here"):
            self._executor(kv_cache_transceiver=transceiver)
        assert seen == {"kv_connector": False, "kv_transceiver": refused}

    def test_python_transceiver_is_group_aware(self):
        from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

        assert KvCacheTransceiverV2.supports_adp_groups is True
        assert "only the Python KV cache transceiver" in adp_groups.unsupported_with_groups(kv_transceiver=True)

    def test_explicit_attention_dp_rank_is_a_group_index(self, grouped4):
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
        from tensorrt_llm.scheduling_params import SchedulingParams

        ex = SimpleNamespace(dist=SimpleNamespace(tp_size=8), _adp_group_tp=4)
        items = [SimpleNamespace(id=i, request=SimpleNamespace(
            py_scheduling_params=SchedulingParams(attention_dp_rank=t, attention_dp_relax=False)))
                 for i, t in enumerate([0, 1, 2, 7, -1, None])]
        items.append(SimpleNamespace(id=9, request=SimpleNamespace()))  # no scheduling params
        items.append(SimpleNamespace(id=10, request=None))
        PyExecutor._check_group_dp_targets(ex, items)
        got = [(it.request.py_scheduling_params.attention_dp_rank, it.request.py_scheduling_params.attention_dp_relax)
               for it in items[:6]]
        # 0 / 1 address the two groups; 2, 7 (tp ranks) and -1 are dropped to load balancing; unset stays unset
        assert got == [(0, False), (1, False), (None, True), (None, True), (None, True), (None, False)]

    def test_group_dp_target(self):
        assert [adp_groups.group_dp_target(t, 2) for t in (None, 0, 1, 2, -1, "1", "x")] == [None, 0, 1, None, None,
                                                                                            1, None]


class TestMpiGroupAllgather:

    def test_singleton_and_membership(self):
        from tensorrt_llm._torch.distributed.communicator import MPIDist

        d = MPIDist(_real_mapping(5))
        assert d.adp_group_allgather("x", [5]) == ["x"]
        with pytest.raises(ValueError, match="not in attention-DP group"):
            d.adp_group_allgather("x", [0, 1, 2, 3])

    def test_group_comm_created_once_over_the_group(self):
        from tensorrt_llm._torch.distributed import communicator as comm_mod

        world = mock.MagicMock()
        world.group.Incl.side_effect = lambda ranks: ("grp", tuple(ranks))
        world.Create_group.side_effect = lambda grp: ("comm", grp[1])
        gathered = []
        with mock.patch.object(comm_mod, "mpi_comm", return_value=world), \
                mock.patch.object(comm_mod, "safe_allgather", lambda c, o: gathered.append(c) or [o] * 4):
            d = comm_mod.MPIDist(_real_mapping(5))
            with mock.patch.object(d, "_validate_world_size"):
                assert d.adp_group_allgather(1, [4, 5, 6, 7]) == [1] * 4
                d.adp_group_allgather(2, [4, 5, 6, 7])
        assert world.Create_group.call_count == 1
        assert gathered == [("comm", (4, 5, 6, 7))] * 2

    def test_base_dist_has_none(self):
        from tensorrt_llm._torch.distributed.communicator import Distributed

        with pytest.raises(NotImplementedError):
            Distributed.adp_group_allgather(SimpleNamespace(), None, [0])

    def test_group_world_ranks(self, grouped4):
        assert adp_groups.group_world_ranks(_real_mapping(6)) == [4, 5, 6, 7]
        assert adp_groups.group_world_ranks(_mapping(8, 2, adp=True)) == [0, 1, 2, 3]

    def test_group_world_ranks_switch_off(self, clean_env):
        assert adp_groups.group_world_ranks(_real_mapping(6)) == [6]
