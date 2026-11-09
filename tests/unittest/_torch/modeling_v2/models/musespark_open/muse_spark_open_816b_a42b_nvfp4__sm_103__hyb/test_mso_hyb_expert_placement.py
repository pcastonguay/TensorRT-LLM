# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the hybrid target's static EP placement (hyb-skew lane; ``TRTLLM_MSO_ENABLE_HYB_EXPERT_PLACEMENT`` +
``TRTLLM_MSO_HYB_EXPERT_PLACEMENT_FILE``, ``expert_placement.py``, a port of the DEP target's module).

Torch-free:
* the switch: off by default, on needs the file, the disable switch wins, typos raise;
* an EP16 file of the lane's format (62 layers, 16 experts per rank) reads back as a balanced permutation per layer;
  the reader's refusals; the per-layer refusals (EP size, load balancer, slots, ownership).

With torch (CPU, real ``musespark_open_weight_mapper``):
* **The real built-in loader through ``PlacedWeights``**: on every EP rank, the router rows, the expert bias, each
  local expert's weights / block scales, and every expert's global and input scales are bitwise the unplaced load's
  of checkpoint expert ``new_to_old[j]``; the key accounting is complete; a lazy checkpoint is read only at this
  rank's experts.
* **Model output invariance** (a reference MSO MoE layer), relabelled vs not: EP1 score order bitwise; EP16 within-rank
  permutation bitwise; EP16 cross-rank placement = same routing, reduction-order output; TORCH_ORDER slot order.
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mso_hyb_load as _load  # noqa: E402

pytestmark = pytest.mark.cpu_only

SW = _load.load()[2]
import importlib  # noqa: E402

EP = importlib.import_module(f"{_load.FAMILY}.{_load.HYB}.expert_placement")
EPS = 16


def _ep16_doc(seed=7):
    rng = random.Random(seed)
    layers = {}
    for layer in range(62):
        owner = [r for r in range(EPS) for _ in range(256 // EPS)]
        rng.shuffle(owner)
        layers[str(layer)] = owner
    return {"format": EP.FORMAT, "num_experts": 256, "ep_size": EPS, "source": "test", "layers": layers}


_TMP = Path(tempfile.mkdtemp(prefix="hyb_place_"))
EP16_FILE = _TMP / "ep16.json"
EP16_FILE.write_text(json.dumps(_ep16_doc()))


def _ep16():
    return EP.read_placement(EP16_FILE)


# ------------------------------------------------------------------------------------------------- switch


def test_switch_off_by_default():
    assert SW.expert_placement_file({}) is None
    assert SW.expert_placement_file({"TRTLLM_MSO_HYB_EXPERT_PLACEMENT_FILE": "/p.json"}) is None


def test_switch_on_needs_the_file_and_disable_wins():
    on = {"TRTLLM_MSO_ENABLE_HYB_EXPERT_PLACEMENT": "1"}
    with pytest.raises(ValueError, match="needs the placement file"):
        SW.expert_placement_file(on)
    assert SW.expert_placement_file({**on, "TRTLLM_MSO_HYB_EXPERT_PLACEMENT_FILE": " /p.json "}) == "/p.json"
    assert (
        SW.expert_placement_file(
            {
                **on,
                "TRTLLM_MSO_DISABLE_HYB_EXPERT_PLACEMENT": "1",
                "TRTLLM_MSO_HYB_EXPERT_PLACEMENT_FILE": "/p.json",
            }
        )
        is None
    )


def test_item_is_known_and_typos_raise():
    assert SW.HYB_EXPERT_PLACEMENT in SW.ITEMS
    assert SW.unknown_items({"TRTLLM_MSO_ENABLE_HYB_EXPERT_PLACEMENT": "1"}) == ()
    assert SW.unknown_items({"TRTLLM_MSO_ENABLE_HYB_EXPERT_PLACEMENTS": "1"}) == (
        "TRTLLM_MSO_ENABLE_HYB_EXPERT_PLACEMENTS",
    )
    with pytest.raises(ValueError):
        SW.expert_placement_file({"TRTLLM_MSO_ENABLE_HYB_EXPERT_PLACEMENT": "2"})


def test_reader_requires_a_file():
    with pytest.raises(ValueError, match="needs a placement file"):
        EP.read_placement(None)


# ------------------------------------------------------------------------------------------- the file


def test_ep16_file_reads_as_balanced_permutations():
    p = _ep16()
    assert (p.ep_size, p.num_experts, p.per_rank) == (16, 256, 16)
    assert sorted(p.new_to_old) == list(range(62))
    doc = json.loads(EP16_FILE.read_text())
    for layer, new_to_old in p.new_to_old.items():
        assert sorted(new_to_old) == list(range(256))
        owner = doc["layers"][str(layer)]
        for r in range(16):
            ids = p.rank_experts(layer, r)
            assert list(ids) == sorted(ids) and all(owner[e] == r for e in ids)
    assert any(tuple(p.new_to_old[layer]) != tuple(range(256)) for layer in p.new_to_old)


def _write(tmp_path, **over):
    doc = {
        "format": EP.FORMAT,
        "num_experts": 8,
        "ep_size": 2,
        "layers": {"0": [0, 1, 0, 1, 0, 1, 0, 1]},
    }
    doc.update(over)
    path = tmp_path / "p.json"
    path.write_text(json.dumps(doc))
    return path


def test_reader_small_file(tmp_path):
    p = EP.read_placement(_write(tmp_path))
    assert p.new_to_old == {0: (0, 2, 4, 6, 1, 3, 5, 7)}
    assert p.rank_experts(0, 1) == (1, 3, 5, 7)


@pytest.mark.parametrize(
    "over, match",
    [
        ({"format": "x"}, "format"),
        ({"ep_size": 3}, "do not split"),
        ({"layers": {"0": [0, 1, 0, 1, 0, 1, 0]}}, "need 8 owner ranks"),
        ({"layers": {"0": [0, 1, 0, 1, 0, 1, 0, 2]}}, "need 8 owner ranks"),
        ({"layers": {"0": [0, 0, 0, 1, 0, 1, 0, 1]}}, "every rank must own 4"),
    ],
)
def test_reader_refusals(tmp_path, over, match):
    with pytest.raises(ValueError, match=match):
        EP.read_placement(_write(tmp_path, **over))


def _experts(rank=0, ep=16, n=256, **over):
    per = n // ep
    e = SimpleNamespace(
        ep_size=ep,
        layer_load_balancer=None,
        num_slots=n,
        initial_local_expert_ids=list(range(rank * per, (rank + 1) * per)),
    )
    for k, v in over.items():
        setattr(e, k, v)
    return e


@pytest.mark.parametrize(
    "experts, match",
    [
        (_experts(ep=8), "ep_size 8 != placement ep_size 16"),
        (_experts(layer_load_balancer=object()), "load balancer"),
        (_experts(num_slots=288), "num_slots"),
        (_experts(initial_local_expert_ids=[0, 2, 4]), "contiguous"),
    ],
)
def test_layer_refusals(experts, match):
    p = _ep16()
    assert EP.refusal(_experts(rank=3), 256, p) is None
    assert match in EP.refusal(experts, 256, p)
    # The backend's attributes are read when the experts wrapper has none.
    assert EP.refusal(SimpleNamespace(backend=_experts(rank=5)), 256, p) is None


def test_apply_refuses_an_ep8_model():
    p = _ep16()
    layers = [
        SimpleNamespace(feed_forward=SimpleNamespace(experts=_experts(ep=8))) for _ in range(62)
    ]
    model = SimpleNamespace(llm=SimpleNamespace(model=SimpleNamespace(layers=layers)))
    with pytest.raises(
        ValueError, match="ep_size 8 != placement ep_size 16.*TRTLLM_MSO_ENABLE_HYB_EXPERT_PLACEMENT"
    ):
        EP.apply(model, {}, p, 256, 8192)
    ep8 = [
        SimpleNamespace(feed_forward=SimpleNamespace(experts=_experts(rank=1))) for _ in range(10)
    ]
    short = SimpleNamespace(llm=SimpleNamespace(model=SimpleNamespace(layers=ep8)))
    with pytest.raises(ValueError, match="the model has 10 layers"):
        EP.apply(short, {}, p, 256, 8192)


# ======================================================================================== with torch

E, H, I, NH, HD, EH = (  # noqa: E741
    16,
    12,
    4,
    2,
    8,
    6,
)  # experts, hidden, intermediate, heads, head dim, expert hidden
LAYERS = 2  # layer 0 BF16 experts, layer 1 NVFP4-shaped experts (scales present)


@pytest.fixture(scope="module")
def wm():
    pytest.importorskip("torch")
    try:
        return importlib.import_module(
            "tensorrt_llm._torch.models.checkpoints.hf.musespark_open_weight_mapper"
        )
    except ImportError as err:  # a torch-only run without the package
        pytest.skip(f"musespark_open_weight_mapper: {err}")


def _checkpoint(seed=0):
    import torch

    g = torch.Generator().manual_seed(seed)

    def r(*shape, dtype=torch.float32):
        return torch.randn(*shape, generator=g).to(dtype)

    w = {
        "model.embed_tokens.weight": r(32, H),
        "model.norm.weight": r(H),
        "lm_head.weight": r(32, H),
    }
    for i in range(LAYERS):
        p, a, f = (
            f"model.layers.{i}",
            f"model.layers.{i}.self_attn",
            f"model.layers.{i}.feed_forward",
        )
        w.update(
            {
                f"{a}.pre_qkv_proj_norm.weight": r(H),
                f"{a}.q_proj.weight": r(NH * HD, H),
                f"{a}.o_gate_proj.weight": r(NH * HD, H),
                f"{a}.k_proj.weight": r(HD, H),
                f"{a}.v_proj.weight": r(HD, H),
                f"{a}.o_proj.weight": r(H, NH * HD),
                f"{p}.add_attn.gate": r(H),
                f"{p}.add_ffn.gate": r(H),
                f"{p}.pre_ffn_norm.weight": r(H),
                f"{p}.post_ffn_norm.weight": r(H),
                f"{f}.router.weight": r(H, E),  # source orientation [hidden, experts]
                f"{f}.expert_bias": r(E),
                f"{f}.pooler.weight": r(EH, H),
                f"{f}.unpooler.weight": r(H, EH),
                f"{f}.pre_expert_norm.weight": r(EH),
                f"{f}.post_expert_norm.weight": r(EH),
            }
        )
        if i == 0:
            w[f"{f}.experts.w13_weight"] = r(E, 2 * I, EH, dtype=torch.bfloat16)
            w[f"{f}.experts.w2_weight"] = r(E, EH, I, dtype=torch.bfloat16)
        else:
            w[f"{f}.experts.w13_weight"] = torch.randint(
                0, 256, (E, 2 * I, EH // 2), generator=g, dtype=torch.uint8
            )
            w[f"{f}.experts.w2_weight"] = torch.randint(
                0, 256, (E, EH, I // 2), generator=g, dtype=torch.uint8
            )
            w[f"{f}.experts.w13_weight_scale"] = r(E, 2 * I, 1).abs().to(torch.float8_e4m3fn)
            w[f"{f}.experts.w2_weight_scale"] = r(E, EH, 1).abs().to(torch.float8_e4m3fn)
            w[f"{f}.experts.w13_weight_scale_2"] = r(E, 2).abs()
            w[f"{f}.experts.w2_weight_scale_2"] = r(E).abs()
            w[f"{f}.experts.w13_input_scale"] = r(E, 2).abs()
            w[f"{f}.experts.w2_input_scale"] = r(E).abs()
    return w


class _Lazy:
    """A lazy safetensors slice: ``get_shape`` and slicing; records every read."""

    def __init__(self, tensor, log, key):
        self.t, self.log, self.key = tensor, log, key

    def get_shape(self):
        return list(self.t.shape)

    def __getitem__(self, index):
        self.log.append((self.key, index))
        return self.t[index]


class _Rec:
    def __init__(self):
        self.loaded = []

    def load_weights(self, weights):
        self.loaded.append(weights)


def _param(*shape):
    import torch

    return torch.nn.Parameter(torch.zeros(*shape), requires_grad=False)


def _mock_llm(ep_size, rank):
    per = E // ep_size
    layers = []
    for _ in range(LAYERS):
        experts = _Rec()
        experts.initial_local_expert_ids = list(range(rank * per, (rank + 1) * per))
        experts.ep_size, experts.num_slots, experts.layer_load_balancer = ep_size, E, None
        experts.has_nvfp4 = False
        ff = SimpleNamespace(
            router=_Rec(), expert_bias=_param(E), pooler=_Rec(), unpooler=_Rec(),
            pre_expert_norm=SimpleNamespace(weight=_param(EH)), post_expert_norm_weight=_param(EH), experts=experts,
        )  # fmt: skip
        attn = SimpleNamespace(
            qkv_proj=_Rec(), o_proj=_Rec(), prepare_qkv_weight_layout=lambda: None
        )
        layers.append(
            SimpleNamespace(
                pre_qkv_proj_norm=SimpleNamespace(weight=_param(H)), self_attn=attn,
                add_attn=SimpleNamespace(gate=_param(H)), add_ffn=SimpleNamespace(gate=_param(H)),
                pre_ffn_norm=SimpleNamespace(weight=_param(H)), post_ffn_norm=SimpleNamespace(weight=_param(H)),
                feed_forward=ff,
            )
        )  # fmt: skip
    config = SimpleNamespace(
        num_hidden_layers=LAYERS, head_dim=HD, num_attention_heads=NH, num_experts=E, hidden_size=H,
        intermediate_size=I, expert_hidden_size=EH,
    )  # fmt: skip
    return SimpleNamespace(
        config=config,
        model=SimpleNamespace(
            embed_tokens=_Rec(), norm=SimpleNamespace(weight=_param(H)), layers=layers
        ),
        lm_head=_Rec(),
    )


def _load(wm, weights, ep_size, rank):
    llm = _mock_llm(ep_size, rank)
    summary = wm.load_musespark_open_weights(llm, weights)
    out = {}
    for i, layer in enumerate(llm.model.layers):
        ff = layer.feed_forward
        (router,) = ff.router.loaded
        (experts,) = ff.experts.loaded
        out[i] = {
            "router": router[0]["weight"],
            "bias": ff.expert_bias.data.clone(),
            "experts": experts[0],
        }
    return out, summary, llm


def _placement(new_to_old_by_layer, ep):
    return EP.Placement(
        path="test", sha256="0", ep_size=ep, num_experts=E, new_to_old=new_to_old_by_layer
    )


def _perm(seed, ep):
    """A random balanced cross-rank placement of E experts over ``ep`` ranks."""
    import torch

    g = torch.Generator().manual_seed(seed)
    owner = [r for r in range(ep) for _ in range(E // ep)]
    owner = [owner[i] for i in torch.randperm(E, generator=g).tolist()]
    return EP.owners_to_new_to_old(owner, ep)


def _equal(a, b):
    import torch

    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return torch.equal(
        a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8)
    )


@pytest.mark.parametrize("ep", [1, 4])
def test_the_real_loader_relabels_bitwise(wm, ep):
    import torch

    placement = _placement({0: _perm(1, 4), 1: _perm(2, 4)}, 4)
    if ep == 1:  # an EP1 model is refused by the target; the view itself is EP-agnostic
        placement = _placement(placement.new_to_old, 1)
    full, _, _ = _load(wm, _checkpoint(), 1, 0)  # every expert, unplaced: the oracle
    for rank in range(ep):
        placed_w = EP.PlacedWeights(_checkpoint(), placement, E, H)
        got, summary, _ = _load(wm, placed_w, ep, rank)
        assert summary == _load(wm, _checkpoint(), ep, rank)[1]  # the same key accounting
        for layer, new_to_old in placement.new_to_old.items():
            idx = torch.tensor(new_to_old)
            assert _equal(got[layer]["router"], full[layer]["router"][idx])
            assert _equal(got[layer]["bias"], full[layer]["bias"][idx])
            per = E // ep
            entries = got[layer]["experts"]
            for j in range(E):
                old = new_to_old[j]
                names = [n for n in full[layer]["experts"] if n.startswith(f"{old}.")]
                for name in names:
                    suffix = name.split(".", 1)[1]
                    local = rank * per <= j < (rank + 1) * per
                    if not local and suffix.split(".")[-1] not in ("weight_scale_2", "input_scale"):
                        assert f"{j}.{suffix}" not in entries
                        continue
                    assert _equal(entries[f"{j}.{suffix}"], full[layer]["experts"][name]), (
                        layer,
                        j,
                        name,
                    )
        assert set(int(k.split(".")[2]) for k in placed_w.served) == {0, 1}


def test_a_lazy_checkpoint_reads_only_the_ranks_experts(wm):
    log = []
    placement = _placement({0: _perm(3, 4), 1: _perm(4, 4)}, 4)
    for rank in range(4):
        log.clear()
        lazy = {k: _Lazy(v, log, k) for k, v in _checkpoint().items()}
        _load(wm, EP.PlacedWeights(lazy, placement, E, H), 4, rank)
        for layer in (0, 1):
            ids = placement.new_to_old[layer][rank * 4 : (rank + 1) * 4]
            runs = []
            for e in ids:
                if runs and e == runs[-1][1]:
                    runs[-1][1] = e + 1
                else:
                    runs.append([e, e + 1])
            key = f"model.layers.{layer}.feed_forward.experts.w13_weight"
            reads = [ix for k, ix in log if k == key]
            assert reads == [slice(a, b) for a, b in runs], (layer, rank, reads, runs)


def test_view_slicing_and_router_axes():
    import torch

    t = torch.arange(E * 3).view(E, 3)
    v = EP.PlacedTensor(t, _perm(5, 4))
    idx = torch.tensor(v.new_to_old)
    assert (
        torch.equal(v[:], t[idx])
        and torch.equal(v[3:9], t[idx[3:9]])
        and torch.equal(v[2], t[idx[2]])
    )
    assert v.get_shape() == [E, 3] and v.shape == (E, 3)
    r = EP.PlacedTensor(t.T.contiguous(), _perm(5, 4), axis=1)
    assert torch.equal(r[:], t[idx].T)
    placed = EP.PlacedWeights(
        {"model.layers.0.feed_forward.router.weight": t.T}, _placement({0: _perm(5, 4)}, 4), E, 3
    )
    assert torch.equal(placed["model.layers.0.feed_forward.router.weight"][:], t[idx].T)
    with pytest.raises(ValueError, match="experts == hidden size"):
        EP.PlacedWeights({}, _placement({}, 4), E, E)
    bad = EP.PlacedWeights(
        {"model.layers.0.feed_forward.expert_bias": torch.zeros(3)},
        _placement({0: _perm(5, 4)}, 4),
        E,
        H,
    )
    with pytest.raises(ValueError, match="expert axis 0"):
        bad["model.layers.0.feed_forward.expert_bias"]
    # Unplaced layers and other keys pass through untouched (same object).
    w = {"model.layers.1.feed_forward.expert_bias": t, "model.norm.weight": t}
    pw = EP.PlacedWeights(w, _placement({0: _perm(5, 4)}, 4), E, H)
    assert pw["model.layers.1.feed_forward.expert_bias"] is t and pw["model.norm.weight"] is t
    pw["x"] = 1
    assert "x" in w and len(pw) == 3 and set(pw.keys()) == set(w)
    del pw["x"]
    assert "x" not in w


# ------------------------------------------------------------------------------ output invariance


def _ref_layer(x, router_w, bias, w1, w3, w2, norm_w, ep, top_k=8, torch_order=False):
    """A reference MSO MoE layer: per-expert router GEMV, sigmoid, bias selection (score order, lowest id on exact
    ties; ``torch_order``: the selected slots in expert-id order), renormalized unbiased weights, SwiGLU experts,
    weight-first RMS post-norm, then the weighted top-k sum per EP rank (local slots in slot order) and the sum of the
    ranks' partials in rank order. fp32. Returns (out, ids, weights)."""
    import torch

    T, n = x.shape[0], router_w.shape[0]
    logits = torch.stack(
        [(x * router_w[e]).sum(-1) for e in range(n)], dim=1
    )  # per-expert reduction, fixed order
    scores = torch.sigmoid(logits)
    ranked = scores + bias
    # Score descending, then lowest id (the fused kernel's sort key).
    order = sorted(range(n), key=lambda e: e)
    ids = torch.empty(T, top_k, dtype=torch.long)
    for t in range(T):
        keyed = sorted(order, key=lambda e: (-float(ranked[t, e]), e))[:top_k]
        ids[t] = torch.tensor(sorted(keyed) if torch_order else keyed)
    picked = scores.gather(1, ids)
    weights = picked / (picked.sum(-1, keepdim=True) + 1e-20)
    per = n // ep
    out = torch.zeros(T, x.shape[1])
    for r in range(ep):
        partial = torch.zeros(T, x.shape[1])
        for s in range(top_k):
            e = ids[:, s]
            local = (e >= r * per) & (e < (r + 1) * per)
            for t in torch.nonzero(local).flatten().tolist():
                ee = int(e[t])
                h = torch.nn.functional.silu(w1[ee] @ x[t]) * (w3[ee] @ x[t])
                y = w2[ee] @ h
                y = y * (norm_w + 1.0)
                y = y * torch.rsqrt(y.pow(2).mean() + 1e-6)
                partial[t] = partial[t] + weights[t, s] * y
        out = out + partial
    return out, ids, weights


def _ref_weights(seed, n=256, h=32, i=16):
    import torch

    g = torch.Generator().manual_seed(seed)
    return dict(
        router_w=torch.randn(n, h, generator=g) * 0.2,
        bias=torch.randn(n, generator=g) * 0.05,
        w1=torch.randn(n, i, h, generator=g) * 0.1,
        w3=torch.randn(n, i, h, generator=g) * 0.1,
        w2=torch.randn(n, h, i, generator=g) * 0.1,
    )


def _relabel(w, new_to_old):
    import torch

    idx = torch.tensor(new_to_old)
    return {k: v[idx] for k, v in w.items()}


def _x(seed, t=24, h=32):
    import torch

    return torch.randn(t, h, generator=torch.Generator().manual_seed(seed))


def test_output_invariant_ep1_score_order_bitwise():
    import torch

    w = _ref_weights(0)
    norm = torch.randn(32, generator=torch.Generator().manual_seed(9)) * 0.1
    x = _x(1)
    p = _ep16()
    for layer in (0, 30, 61):
        n2o = p.new_to_old[layer]
        out0, ids0, wt0 = _ref_layer(x, **w, norm_w=norm, ep=1)
        out1, ids1, wt1 = _ref_layer(x, **_relabel(w, n2o), norm_w=norm, ep=1)
        assert torch.equal(
            torch.tensor(n2o)[ids1], ids0
        )  # same checkpoint experts, same slot order
        assert torch.equal(wt1, wt0)
        assert torch.equal(out1, out0)


def test_output_invariant_ep16_within_rank_permutation_bitwise():
    import torch

    g = torch.Generator().manual_seed(4)
    n2o = tuple(r * 16 + j for r in range(16) for j in torch.randperm(16, generator=g).tolist())
    w = _ref_weights(1)
    norm = torch.zeros(32)
    x = _x(2)
    out0, _, _ = _ref_layer(x, **w, norm_w=norm, ep=16)
    out1, _, _ = _ref_layer(x, **_relabel(w, n2o), norm_w=norm, ep=16)
    assert torch.equal(out1, out0)


def test_output_ep16_cross_rank_is_reduction_order_only():
    import torch

    w = _ref_weights(2)
    norm = torch.zeros(32)
    x = _x(3)
    n2o = _ep16().new_to_old[17]
    out0, ids0, wt0 = _ref_layer(x, **w, norm_w=norm, ep=16)
    out1, ids1, wt1 = _ref_layer(x, **_relabel(w, n2o), norm_w=norm, ep=16)
    assert torch.equal(torch.tensor(n2o)[ids1], ids0) and torch.equal(wt1, wt0)  # routing: bitwise
    rel = ((out1 - out0).abs().max() / out0.abs().max()).item()
    print(
        f"\nEP16 cross-rank placement (layer 17): max |diff| / max |out| = {rel:.3e}; bitwise {torch.equal(out1, out0)}"
    )
    assert rel < 1e-5
    # The same error class vs a float64 evaluation of the same layer.
    w64 = {k: v.double() for k, v in w.items()}
    import torch.nn.functional as F  # noqa: N812

    ref = torch.zeros(x.shape, dtype=torch.float64)
    for t in range(x.shape[0]):
        for s in range(8):
            e = int(ids0[t, s])
            h = F.silu(w64["w1"][e] @ x[t].double()) * (w64["w3"][e] @ x[t].double())
            y = w64["w2"][e] @ h
            y = y * torch.rsqrt(y.pow(2).mean() + 1e-6)
            ref[t] += wt0[t, s].double() * y
    e0, e1 = (out0.double() - ref).norm().item(), (out1.double() - ref).norm().item()
    print(f"error vs float64: unplaced {e0:.3e} placed {e1:.3e}")
    assert e1 < 4 * e0 + 1e-9 and e0 < 4 * e1 + 1e-9


def test_torch_order_slots_follow_the_id():
    import torch

    w = _ref_weights(3)
    norm = torch.zeros(32)
    x = _x(5)
    n2o = _ep16().new_to_old[5]
    out0, ids0, _ = _ref_layer(x, **w, norm_w=norm, ep=1, torch_order=True)
    out1, ids1, _ = _ref_layer(x, **_relabel(w, n2o), norm_w=norm, ep=1, torch_order=True)
    mapped = torch.tensor(n2o)[ids1]
    assert torch.equal(mapped.sort(-1).values, ids0.sort(-1).values)  # same experts
    assert ((out1 - out0).abs().max() / out0.abs().max()).item() < 1e-5
