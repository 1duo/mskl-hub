"""Allocation-free device assertions, enabled by MSKL_ASSERT=all at build time.

MAXMO_ASSERT and HEXMO_ASSERT are accepted as compatibility aliases during the
extraction; the consumer-prefixed switches are removed in v1.0.

The standard debug_assert failure path imports host stdio/compiler-runtime
symbols which the CDSP loader does not supply. Trap instead: a failed internal
assertion is fatal to this debug session, not a recoverable command error.
Untrusted commands must be rejected by runtime.c before any worker starts.
"""
from std.sys.defines import get_defined_string
from std.sys.intrinsics import llvm_intrinsic

comptime _MSKL_ASSERT = get_defined_string["MSKL_ASSERT", "none"]()
comptime _MAXMO_ASSERT = get_defined_string["MAXMO_ASSERT", "none"]()
comptime _HEXMO_ASSERT = get_defined_string["HEXMO_ASSERT", "none"]()
comptime CHECKS = _MSKL_ASSERT == "all" or _MAXMO_ASSERT == "all" or _HEXMO_ASSERT == "all"


@inline(.always)
def device_assert(condition: Bool, message: StaticString):
    _ = message  # Kept at the call site for source/disassembly debugging.
    comptime if CHECKS:
        if not condition:
            llvm_intrinsic["llvm.trap", NoneType, has_side_effect=True]()
