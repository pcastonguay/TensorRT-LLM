# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Worker-side record / replay hooks of ``test_mso_hyb_attention_parity.py`` (H3 D0, review F1).

Imported by a generated ``sitecustomize`` in every process of the LLM (``MSO_D0_ROLE`` set), so the hooks reach the MPI
workers that build the model. ``install`` wraps ``MuseSparkOpenModel.__init__``: the 62-layer text model (not the
drafter) gets, on every decoder layer,

* a forward pre-hook (kwargs): the layer's inputs (the FP32 residual ``hidden_states`` and ``precomputed_attn_input``);
* a forward hook on ``self_attn``: the attention output (the o_proj partial when the step's hop is armed, else reduced);
* a wrapper on ``add_attn._add_after_rmsnorm_and_norm``: the attention-side join's outputs (the residual after the
  attention and the pre-FFN-normed MoE input), whether the built-in join, the built-in all-reduce + join, or the fused
  post-attention hop produced them.

Only forwards after the driver created ``<dir>/GO`` count (warmup and autotuning forwards are skipped). Role
``record`` (the hybrid target): rank 0 saves every layer's inputs, every rank saves a blake2b digest of every capture
and rank 0 also the captures themselves. Role ``replay`` (the TEP target): every layer's inputs are replaced by the
recorded ones before the layer runs -- so the MoE, which differs between the two targets, cannot reach the next layer's
attention -- and every capture is compared with the record (digest on every rank, ``torch.equal`` + max |diff| on
rank 0). Per forward both roles log the rows, context requests, whether the post-attention hop was armed (layer kwargs
``all_reduce_params.enable_allreduce`` False) and how many fused hop calls ran; at the first counted forward the plan,
the TEP lever registry and every attention's B2 attributes (``_adp_grouped``, ``_group_join``).
"""

from __future__ import annotations

import hashlib
import json
import os

ROLE = os.environ.get("MSO_D0_ROLE", "")
DIR = os.environ.get("MSO_D0_DIR", "")
REF = os.environ.get("MSO_D0_REF", "")
MODULE = "tensorrt_llm._torch.models.modeling_musespark_open"
TEP_DISPATCH = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_103__tep.dispatch"
)
LAYERS = 62
SITES = ("attn", "res", "ffn")


def _rank() -> int:
    from tensorrt_llm._utils import mpi_rank

    return int(mpi_rank())


def _digest(cpu) -> str:
    import torch

    return hashlib.blake2b(cpu.contiguous().view(-1).view(torch.uint8).numpy().tobytes(), digest_size=16).hexdigest()


class _State:
    def __init__(self, model):
        self.model = model
        self.rank = _rank()
        self.fwd = -1
        self.active = False
        self.inputs = []
        self.outputs = {}
        self.ref_in = None
        self.ref_out = None
        self.hop_calls = 0
        self.wide_calls = 0
        self.hop_armed = False
        self.rows = 0
        self.ctx = 0
        self.wrapped_op = False
        self.summary = {"rank": self.rank, "role": ROLE, "compared": 0, "equal": 0, "mismatches": [],
                        "by_kind": {}, "errors": []}
        os.makedirs(DIR, exist_ok=True)
        with open(os.path.join(DIR, f"hooked_r{self.rank}"), "w") as f:
            f.write(type(model).__name__ + "\n")

    # --- per forward -------------------------------------------------------------------------------------------
    def begin(self, kwargs):
        self.active = os.path.exists(os.path.join(DIR, "GO"))
        if not self.active:
            return
        import torch

        self.fwd += 1
        self.inputs, self.outputs, self.hop_calls, self.wide_calls = [], {}, 0, 0
        hs = kwargs["hidden_states"]
        self.rows = int(hs.shape[0])
        md = kwargs.get("attn_metadata")
        self.ctx = int(getattr(md, "num_contexts", -1)) if md is not None else -1
        params = kwargs.get("all_reduce_params")
        self.hop_armed = params is not None and not getattr(params, "enable_allreduce", True)
        if self.fwd == 0:
            self._first()
        if not self.wrapped_op:
            # The 8-row hop's call and (S1b, multi_request_post_attention_hop) the 9..1024-row wide hop's call.
            for attr, counter in (("_post_attn_hop", "hop_calls"), ("_wide_hop", "wide_calls")):
                call = self.model.__dict__.get(attr)
                if call is not None:
                    self._count(call, counter)
            self.wrapped_op = True
        if ROLE == "replay":
            self.ref_in = torch.load(os.path.join(REF, f"in_f{self.fwd}.pt"), map_location="cpu")
            self.ref_out = torch.load(os.path.join(REF, f"out_f{self.fwd}_r{self.rank}.pt"), map_location="cpu")

    def _count(self, call, counter):
        op = call.op

        def counting(*a, **k):
            setattr(self, counter, getattr(self, counter) + 1)
            return op(*a, **k)

        call.op = counting

    def _first(self):
        import importlib

        plan = self.model.__dict__.get("_plan")
        paths = sorted(getattr(plan, "paths", ()) or ())
        try:
            levers = sorted(importlib.import_module(TEP_DISPATCH).DEPENDS_ON)
        except Exception as exc:  # noqa: BLE001
            levers = [f"error: {exc}"]
        attn = [(bool(getattr(l.self_attn, "_adp_grouped", False)), bool(getattr(l.self_attn, "_group_join", False)))
                for l in self.model.layers]
        info = {"rank": self.rank, "class": type(self.model).__name__, "plan": paths, "levers": levers,
                "adp_grouped": sum(a for a, _ in attn), "group_join": sum(b for _, b in attn), "layers": len(attn),
                "post_attn_hop": self.model.__dict__.get("_post_attn_hop") is not None,
                "wide_hop": self.model.__dict__.get("_wide_hop") is not None}
        with open(os.path.join(DIR, f"plan_r{self.rank}.json"), "w") as f:
            json.dump(info, f)

    def end(self):
        import torch

        meta = {"fwd": self.fwd, "rows": self.rows, "ctx": self.ctx, "hop_armed": self.hop_armed,
                "hop_calls": self.hop_calls, "wide_calls": self.wide_calls}
        with open(os.path.join(DIR, f"meta_r{self.rank}.jsonl"), "a") as f:
            f.write(json.dumps(meta) + "\n")
        if ROLE == "record":
            if self.rank == 0:
                torch.save(self.inputs, os.path.join(DIR, f"in_f{self.fwd}.pt"))
            torch.save(self.outputs, os.path.join(DIR, f"out_f{self.fwd}_r{self.rank}.pt"))
        else:
            with open(os.path.join(DIR, f"summary_r{self.rank}.json"), "w") as f:
                json.dump(self.summary, f)
        self.active = False

    # --- sites -------------------------------------------------------------------------------------------------
    def layer_in(self, index, kwargs):
        if index == 0:
            self.begin(kwargs)
        if not self.active:
            return None
        hs, pre = kwargs["hidden_states"], kwargs.get("precomputed_attn_input")
        if ROLE == "record":
            if self.rank == 0:
                self.inputs.append((hs.detach().cpu().clone(), None if pre is None else pre.detach().cpu().clone()))
            return None
        rhs, rpre = self.ref_in[index]
        if tuple(rhs.shape) != tuple(hs.shape) or rhs.dtype != hs.dtype:
            msg = (f"fwd {self.fwd} layer {index}: input {tuple(hs.shape)} {hs.dtype} vs record "
                   f"{tuple(rhs.shape)} {rhs.dtype} (the two runs scheduled different steps)")
            self.summary["errors"].append(msg)
            with open(os.path.join(DIR, f"summary_r{self.rank}.json"), "w") as f:
                json.dump(self.summary, f)
            raise RuntimeError(f"[mso d0 parity] {msg}")
        kwargs = dict(kwargs)
        kwargs["hidden_states"] = rhs.to(device=hs.device)
        kwargs["precomputed_attn_input"] = None if rpre is None else rpre.to(device=hs.device)
        return kwargs

    def capture(self, index, site, tensor):
        if not self.active:
            return
        cpu = tensor.detach().cpu().clone()
        dig = _digest(cpu)
        key = f"{index}:{site}"
        if ROLE == "record":
            self.outputs[key] = (dig, cpu if self.rank == 0 else None, tuple(cpu.shape))
            return
        import torch

        rdig, rcpu, rshape = self.ref_out[key]
        kind = f"{'ctx' if self.ctx else 'gen'} rows {self.rows} hop {'on' if self.hop_armed else 'off'} {site}"
        bk = self.summary["by_kind"].setdefault(kind, [0, 0])
        bk[0] += 1
        self.summary["compared"] += 1
        same = dig == rdig and tuple(cpu.shape) == tuple(rshape)
        if rcpu is not None:
            same = same and torch.equal(cpu, rcpu)
        if same:
            bk[1] += 1
            self.summary["equal"] += 1
        elif len(self.summary["mismatches"]) < 200:
            diff = None
            if rcpu is not None and rcpu.shape == cpu.shape:
                diff = float((cpu.float() - rcpu.float()).abs().max())
            self.summary["mismatches"].append({"fwd": self.fwd, "layer": index, "site": site, "kind": kind,
                                               "max_abs_diff": diff})


_STATE = None


def _hook_model(model):
    global _STATE
    if _STATE is not None or len(getattr(model, "layers", ())) != LAYERS:
        return
    st = _STATE = _State(model)
    last = len(model.layers) - 1
    for index, layer in enumerate(model.layers):
        def pre(module, args, kwargs, index=index):
            new = st.layer_in(index, kwargs)
            return None if new is None else (args, new)

        layer.register_forward_pre_hook(pre, with_kwargs=True)

        def attn_out(module, args, kwargs, output, index=index):
            out = output[0] if isinstance(output, (tuple, list)) else output
            st.capture(index, "attn", out)

        layer.self_attn.register_forward_hook(attn_out, with_kwargs=True)
        join = layer.add_attn

        def joined(*a, _join=join, _index=index, **k):
            result = type(_join)._add_after_rmsnorm_and_norm(_join, *a, **k)
            st.capture(_index, "res", result[0])
            st.capture(_index, "ffn", result[1])
            return result

        object.__setattr__(join, "_add_after_rmsnorm_and_norm", joined)

        def post(module, args, kwargs, output, index=index):
            if index == last and st.active:
                st.end()

        layer.register_forward_hook(post, with_kwargs=True)


def install():
    """Wrap ``MuseSparkOpenModel.__init__`` once its module is imported (no-op unless ``MSO_D0_ROLE`` is set)."""
    if ROLE not in ("record", "replay") or not DIR:
        return
    import importlib.abc
    import importlib.machinery
    import sys

    def patch(module):
        cls = module.MuseSparkOpenModel
        init = cls.__init__

        def __init__(self, *a, **k):
            init(self, *a, **k)
            _hook_model(self)

        cls.__init__ = __init__

    if MODULE in sys.modules:
        patch(sys.modules[MODULE])
        return

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != MODULE:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None:
                return spec
            exec_module = spec.loader.exec_module

            def wrapped(module):
                exec_module(module)
                patch(module)

            spec.loader.exec_module = wrapped
            return spec

    sys.meta_path.insert(0, Finder())
