# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load the Muse Spark Open family's routing module and the DEP target's torch-free modules from their files.

The modules are imported under a synthetic package whose ``_router_index`` is a stub (``NoTarget`` only), so the
tests need neither torch nor the built extensions. A target's ``modeling`` module is replaced by a stub carrying a
class of the target's name, so ``route`` returns that class without importing modeling code.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[7]
FAMILY_DIR = ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open"
PKG = "_mso_dep_under_test"
FAMILY = f"{PKG}.models.musespark_open"
TEP = "muse_spark_open_816b_a42b_nvfp4__sm_103__tep"
DEP = "muse_spark_open_816b_a42b_nvfp4__sm_107__dep"
TEP_CLASS = "ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep"
#: Since #21754 (separate sm103 / sm107 TEP targets) a TEP mapping on sm107 routes to the sm107 target.
TEP_CLASS_SM107 = "ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Tep"


def tep_class(sm) -> str:
    """The TEP target class a TEP mapping on ``sm`` (a capability tuple) routes to."""
    return TEP_CLASS_SM107 if tuple(sm) == (10, 7) else TEP_CLASS
DEP_CLASS = "ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep"


class NoTarget(Exception):
    pass


def _package(name: str, path=None) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__path__ = [str(path)] if path is not None else []
    sys.modules[name] = module
    return module


def load():
    """(routing, engagement, switches) modules, loaded once per process."""
    if f"{FAMILY}.routing" not in sys.modules:
        _package(PKG)
        index = types.ModuleType(f"{PKG}._router_index")
        index.NoTarget = NoTarget
        sys.modules[index.__name__] = index
        _package(f"{PKG}.models")
        _package(FAMILY, FAMILY_DIR)
        for target, cls in ((TEP, TEP_CLASS), (DEP, DEP_CLASS)):
            _package(f"{FAMILY}.{target}", FAMILY_DIR / target)
            stub = types.ModuleType(f"{FAMILY}.{target}.modeling")
            setattr(stub, cls, type(cls, (), {"__module__": stub.__name__}))
            sys.modules[stub.__name__] = stub
    return (
        importlib.import_module(f"{FAMILY}.routing"),
        importlib.import_module(f"{FAMILY}.{DEP}.engagement"),
        importlib.import_module(f"{FAMILY}.{DEP}.switches"),
    )
