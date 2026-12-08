"""Elementwise kernels: residual add and SiLU(gate) * up."""

from compat_math import mskl_tanh32
from qaic_std.target import npu_thread_idx
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from model_gen import HVX_WORKERS, REQUIRES_HADAMARD
from tune import PF_SILU_FAST, SILU_TANH
from prim_hvx import F, _silu_fast, _vec_silu


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_silu_mul_f32(
    y: Pointer[Float32, MutUntrackedOrigin],
    gate: Pointer[Float32, ImmUntrackedOrigin],
    up: Pointer[Float32, ImmUntrackedOrigin],
    n: Int,
) abi("C"):
    """y = silu(gate) * up, n a multiple of 64."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for c in range(tid, n // 64, HVX_WORKERS):
        var g = gate.unsafe_load[width=64](c * 64)
        comptime if REQUIRES_HADAMARD and not SILU_TANH:
            # Ternary models only (the other models' fused SiLU kernels keep their measured form): sigmoid via the
            # vector tanh has no divide, which HVX fp32 lowers to 32 scalar reciprocals per vector.
            var h = g * SIMD[F, 64](0.5)
            var t = mskl_tanh32(h.slice[32, offset=0]()).join(
                mskl_tanh32(h.slice[32, offset=32]()))
            y.unsafe_store(c * 64, (h + h * t) * up.unsafe_load[width=64](c * 64))
        else:
            y.unsafe_store(c * 64, _vec_silu(g) * up.unsafe_load[width=64](c * 64))


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_silu_mul_tanh_f32(
    y: Pointer[Float32, MutUntrackedOrigin],
    gate: Pointer[Float32, ImmUntrackedOrigin],
    up: Pointer[Float32, ImmUntrackedOrigin],
    n: Int,
) abi("C"):
    """y = silu(gate) * up over n floats (n % 64 == 0), sigmoid = 0.5 + 0.5 tanh(x / 2): no fp32 divide. Prefill
    passes all M rows of the FFN as one contiguous n = M * INTER."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    comptime if PF_SILU_FAST:
        for c in range(tid, n // 128, HVX_WORKERS):
            y.unsafe_store(c * 128, _silu_fast[128](gate.unsafe_load[width=128](c * 128)) * up.unsafe_load[width=128](c * 128))
        for c in range(n // 128 * 2 + tid, n // 64, HVX_WORKERS):
            y.unsafe_store(c * 64, _silu_fast[64](gate.unsafe_load[width=64](c * 64)) * up.unsafe_load[width=64](c * 64))
        return
    for c in range(tid, n // 64, HVX_WORKERS):
        var g = gate.unsafe_load[width=64](c * 64)
        var h = g * SIMD[F, 64](0.5)
        var t = mskl_tanh32(h.slice[32, offset=0]()).join(
            mskl_tanh32(h.slice[32, offset=32]()))
        y.unsafe_store(c * 64, (h + h * t) * up.unsafe_load[width=64](c * 64))


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_add_f32(
    x: Pointer[Float32, MutUntrackedOrigin],
    y: Pointer[Float32, ImmUntrackedOrigin],
    n: Int,
) abi("C"):
    """x += y, n a multiple of 64."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for c in range(tid, n // 64, HVX_WORKERS):
        x.unsafe_store(c * 64, x.unsafe_load[width=64](c * 64) + y.unsafe_load[width=64](c * 64))
