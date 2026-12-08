"""MSKL on the Hugging Face Kernel Hub.

MSKL is the Mojo Snapdragon Kernel Library: one fused HVX/HMX kernel that runs a
whole token of a small LLM on a Hexagon DSP. This package is the *consumer* side
of the Hub kernel: it turns a downloaded build variant into a runnable session.

    from kernels import get_kernel
    kernel = get_kernel("yuduow/mskl-hub", version=1)
    with kernel.Session(weights=..., manifest=...) as s:
        s.generate([760, 6511, 314], max_tokens=8)

`get_kernel` returns *this module from the downloaded variant*, so `kernel` and
`mskl_hub` are the same code: the artifact you download is the library you
import.

The kernel knows how to run a *model plan*, not a model. A plan is data (shapes,
schedule, formats, state map); weights are a parameter, never part of a kernel.
"""

from __future__ import annotations

__version__ = "1.0.0"

try:  # normal package import (a checkout, or `import mskl_hub`)
    from .kernel import Kernel, KernelNotFound, Variant, find_variant, get_mskl
    from .model import (
        ArenaLayout,
        ModelPlan,
        PlanError,
        arena_layout,
        build_table,
        rope_tables,
    )
    from .session import Session, SessionError, StepResult, load_plan, open_model
except ImportError:  # the Hub loader imports this file as a bare module
    import importlib.util as _ilu
    import sys as _sys
    from pathlib import Path as _Path

    _pkg = _sys.modules.get("mskl_hub")
    if _pkg is None:
        _here = _Path(__file__).resolve()
        _spec = _ilu.spec_from_file_location("mskl_hub", _here, submodule_search_locations=[str(_here.parent)])
        _pkg = _ilu.module_from_spec(_spec)
        _sys.modules["mskl_hub"] = _pkg
        # Deliberately not exec'd here: this module *is* that package, and
        # re-executing it would recurse. The submodules below import cleanly
        # because `mskl_hub` now resolves to this directory.
    from mskl_hub.kernel import Kernel, KernelNotFound, Variant, find_variant, get_mskl
    from mskl_hub.model import (
        ArenaLayout,
        ModelPlan,
        PlanError,
        arena_layout,
        build_table,
        rope_tables,
    )
    from mskl_hub.session import (
        Session,
        SessionError,
        StepResult,
        load_plan,
        open_model,
    )

__all__ = [
    # resolution
    "Kernel",
    "KernelNotFound",
    "Variant",
    "find_variant",
    "get_mskl",
    # plans
    "ArenaLayout",
    "ModelPlan",
    "PlanError",
    "arena_layout",
    "build_table",
    "rope_tables",
    # running
    "Session",
    "SessionError",
    "StepResult",
    "load_plan",
    "open_model",
]
