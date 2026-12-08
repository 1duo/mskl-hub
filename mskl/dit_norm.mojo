"""Diffusion-transformer row kernels: adaLN-modulated LayerNorm and the gated residual add (Sana-Sprint block)."""

from qaic.softmax.reduce import reduce_add
from qaic_std.target import npu_thread_idx
from std.math import sqrt
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from model_gen import HVX_WORKERS
from prim_hvx import F


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def hexmo_adaln_f32(
    y: Pointer[Float32, MutUntrackedOrigin],
    x: Pointer[Float32, ImmUntrackedOrigin],
    shift: Pointer[Float32, ImmUntrackedOrigin],
    scale: Pointer[Float32, ImmUntrackedOrigin],
    rows: Int,
    n: Int,
    eps: Float32,
) abi("C"):
    """y[r] = layernorm(x[r]) * (1 + scale) + shift for rows of n floats (n % 64 == 0), no affine of its own.
    shift and scale are one row of n floats shared by every row (adaLN-single). Rows go round-robin to the workers;
    x is read-only, so no barrier is needed."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for r in range(tid, rows, HVX_WORKERS):
        var xr = x.unsafe_offset(r * n)
        var yr = y.unsafe_offset(r * n)
        var s = SIMD[F, 64](0)
        for j in range(0, n, 64):
            s += xr.unsafe_load[width=64](j)
        var mean = SIMD[F, 64](reduce_add(s)[0] / Float32(n))
        var q = SIMD[F, 64](0)
        for j in range(0, n, 64):
            var d = xr.unsafe_load[width=64](j) - mean
            q += d * d
        var inv = SIMD[F, 64](1.0 / sqrt(reduce_add(q)[0] / Float32(n) + eps))
        for j in range(0, n, 64):
            var nv = (xr.unsafe_load[width=64](j) - mean) * inv
            yr.unsafe_store(j, nv * (scale.unsafe_load[width=64](j) + 1.0) + shift.unsafe_load[width=64](j))


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def hexmo_gate_add_f32(
    x: Pointer[Float32, MutUntrackedOrigin],
    y: Pointer[Float32, ImmUntrackedOrigin],
    gate: Pointer[Float32, ImmUntrackedOrigin],
    rows: Int,
    n: Int,
) abi("C"):
    """x[r] += gate * y[r] for rows of n floats (n % 64 == 0); gate is one row of n floats shared by every row."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for r in range(tid, rows, HVX_WORKERS):
        var xr = x.unsafe_offset(r * n)
        var yr = y.unsafe_offset(r * n)
        for j in range(0, n, 64):
            xr.unsafe_store(j, xr.unsafe_load[width=64](j) + gate.unsafe_load[width=64](j) * yr.unsafe_load[width=64](j))
