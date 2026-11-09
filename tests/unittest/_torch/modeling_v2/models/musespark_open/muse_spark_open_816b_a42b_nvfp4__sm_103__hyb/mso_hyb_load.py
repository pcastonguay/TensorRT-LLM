# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load the Muse Spark Open routing module and the hybrid target's torch-free modules from their files.

As ``mso_dep_load`` (the DEP target's tests), under its own synthetic package: ``_router_index`` is a stub
(``NoTarget`` only) and every target's ``modeling`` module is a stub carrying a class of the target's name, so ``route``
returns that class without importing modeling code (no torch).
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[7]
FAMILY_DIR = ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open"
PKG = "_mso_hyb_under_test"
FAMILY = f"{PKG}.models.musespark_open"
TEP = "muse_spark_open_816b_a42b_nvfp4__sm_103__tep"
DEP = "muse_spark_open_816b_a42b_nvfp4__sm_107__dep"
HYB = "muse_spark_open_816b_a42b_nvfp4__sm_103__hyb"
TEP_CLASS = "ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep"
DEP_CLASS = "ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep"
HYB_CLASS = "ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Hyb"


class NoTarget(Exception):
    pass


def _package(name: str, path=None) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__path__ = [str(path)] if path is not None else []
    sys.modules[name] = module
    return module


def load():
    """(routing, hyb engagement, hyb switches, hyb group_view, hyb levers, dep switches), loaded once per process."""
    if f"{FAMILY}.routing" not in sys.modules:
        _package(PKG)
        index = types.ModuleType(f"{PKG}._router_index")
        index.NoTarget = NoTarget
        sys.modules[index.__name__] = index
        _package(f"{PKG}.models")
        _package(FAMILY, FAMILY_DIR)
        for target, cls in ((TEP, TEP_CLASS), (DEP, DEP_CLASS), (HYB, HYB_CLASS)):
            _package(f"{FAMILY}.{target}", FAMILY_DIR / target)
            stub = types.ModuleType(f"{FAMILY}.{target}.modeling")
            setattr(stub, cls, type(cls, (), {"__module__": stub.__name__}))
            sys.modules[stub.__name__] = stub
    return (
        importlib.import_module(f"{FAMILY}.routing"),
        importlib.import_module(f"{FAMILY}.{HYB}.engagement"),
        importlib.import_module(f"{FAMILY}.{HYB}.switches"),
        importlib.import_module(f"{FAMILY}.{HYB}.group_view"),
        importlib.import_module(f"{FAMILY}.{HYB}.levers"),
        importlib.import_module(f"{FAMILY}.{DEP}.switches"),
    )
