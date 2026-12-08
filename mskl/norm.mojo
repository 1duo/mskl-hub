"""Normalization kernels: RMSNorm, RMSNorm fused with the residual add, and RMSNorm fused with activation
quantization (the int8 family's projection input)."""

from qaic_std.target import npu_thread_idx
from std.math import sqrt
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from model_gen import HVX_WORKERS
from prim_hvx import F
from prim_quant import _quant_block_act


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_norm_quant(
    xn: Pointer[Float32, MutUntrackedOrigin],
    act: Pointer[UInt8, MutUntrackedOrigin],
    x: Pointer[Float32, ImmUntrackedOrigin],
    gamma: Pointer[Float32, ImmUntrackedOrigin],
    k: Int,
    eps: Float32,
    two: Int,
    perm: Int,
) abi("C"):
    """xn = x * rsqrt(mean(x^2)+eps) * gamma and act = quantize(xn), fused.

    x is read-only, so every worker can redundantly compute the reduction
    without a barrier and then normalize/quantize a disjoint set of 64-float
    chunks. Saves one kernel launch and one phase barrier per norm."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var acc = SIMD[F, 64](0)
    for c in range(k // 64):
        var v = x.unsafe_load[width=64](c * 64)
        acc += v * v
    var inv = SIMD[F, 64](1.0 / sqrt(acc.reduce_add() / Float32(k) + eps))
    for c in range(tid, k // 64, HVX_WORKERS):
        var v = x.unsafe_load[width=64](c * 64)
        var nv = v * inv * gamma.unsafe_load[width=64](c * 64)
        xn.unsafe_store(c * 64, nv)
        _quant_block_act(act, nv.slice[32, offset=0](), 2 * c, k, two, perm)
        _quant_block_act(act, nv.slice[32, offset=32](), 2 * c + 1, k, two, perm)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_rmsnorm_f32(
    y: Pointer[Float32, MutUntrackedOrigin],
    x: Pointer[Float32, ImmUntrackedOrigin],
    gamma: Pointer[Float32, ImmUntrackedOrigin],
    rows: Int,
    length: Int,
    stride: Int,
    eps: Float32,
) abi("C"):
    """Per-row y = x * rsqrt(mean(x^2)+eps) * gamma. Row r starts at r*stride (so a head can be normed in place
    inside a wider interleaved buffer). GGUF stores the Qwen3.5 RMSNorm weight as (1 + w), so gamma is used as is.

    Exactly 4 * HVX_WORKERS rows (the prefill chunk) give each worker four rows: the sum-of-squares loop and the
    write loop then carry four independent chains, so the HVX pipeline is not stalled on one row's reduction.
    The group is the worker's own rows tid, tid + HVX_WORKERS, ... -- the original round-robin assignment -- so a
    caller that follows this kernel with another row-split kernel (decode's fused QK norm -> RoPE) still has each
    row normed by the worker that reads it, and the output is bit-identical.  Every other row count keeps the
    original one-row path."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    if rows == 4 * HVX_WORKERS:
        var x0 = x.unsafe_offset(tid * stride)
        var x1 = x0.unsafe_offset(HVX_WORKERS * stride)
        var x2 = x1.unsafe_offset(HVX_WORKERS * stride)
        var x3 = x2.unsafe_offset(HVX_WORKERS * stride)
        var y0 = y.unsafe_offset(tid * stride)
        var y1 = y0.unsafe_offset(HVX_WORKERS * stride)
        var y2 = y1.unsafe_offset(HVX_WORKERS * stride)
        var y3 = y2.unsafe_offset(HVX_WORKERS * stride)
        var a0 = SIMD[F, 64](0)
        var a1 = SIMD[F, 64](0)
        var a2 = SIMD[F, 64](0)
        var a3 = SIMD[F, 64](0)
        for j in range(0, length, 64):
            var v0 = x0.unsafe_load[width=64](j)
            var v1 = x1.unsafe_load[width=64](j)
            var v2 = x2.unsafe_load[width=64](j)
            var v3 = x3.unsafe_load[width=64](j)
            a0 += v0 * v0
            a1 += v1 * v1
            a2 += v2 * v2
            a3 += v3 * v3
        var i0 = SIMD[F, 64](1.0 / sqrt(a0.reduce_add() / Float32(length) + eps))
        var i1 = SIMD[F, 64](1.0 / sqrt(a1.reduce_add() / Float32(length) + eps))
        var i2 = SIMD[F, 64](1.0 / sqrt(a2.reduce_add() / Float32(length) + eps))
        var i3 = SIMD[F, 64](1.0 / sqrt(a3.reduce_add() / Float32(length) + eps))
        for j in range(0, length, 64):
            var g = gamma.unsafe_load[width=64](j)
            y0.unsafe_store(j, x0.unsafe_load[width=64](j) * i0 * g)
            y1.unsafe_store(j, x1.unsafe_load[width=64](j) * i1 * g)
            y2.unsafe_store(j, x2.unsafe_load[width=64](j) * i2 * g)
            y3.unsafe_store(j, x3.unsafe_load[width=64](j) * i3 * g)
        return
    for rr in range(tid, rows, HVX_WORKERS):
        var xr = x.unsafe_offset(rr * stride)
        var yr = y.unsafe_offset(rr * stride)
        var acc = SIMD[F, 64](0)
        for j in range(0, length, 64):
            var v = xr.unsafe_load[width=64](j)
            acc += v * v
        var inv = SIMD[F, 64](1.0 / sqrt(acc.reduce_add() / Float32(length) + eps))
        for j in range(0, length, 64):
            yr.unsafe_store(j, xr.unsafe_load[width=64](j) * inv * gamma.unsafe_load[width=64](j))


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_rmsnorm_add_f32(
    x: Pointer[Float32, MutUntrackedOrigin],
    o: Pointer[Float32, ImmUntrackedOrigin],
    gamma: Pointer[Float32, ImmUntrackedOrigin],
    n: Int,
    eps: Float32,
) abi("C"):
    """x += rmsnorm(o) * gamma for one row of n elements, in one pass.

    o is read-only, so each worker redundantly reduces it and adds its own
    disjoint 64-float chunks into x. Used by sandwich-norm models, where the
    post-op and post-FFN norms were a norm kernel plus an add kernel and two
    barriers."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var acc = SIMD[F, 64](0)
    for c in range(n // 64):
        var v = o.unsafe_load[width=64](c * 64)
        acc += v * v
    var inv = SIMD[F, 64](1.0 / sqrt(acc.reduce_add() / Float32(n) + eps))
    for c in range(tid, n // 64, HVX_WORKERS):
        var nv = o.unsafe_load[width=64](c * 64) * inv * gamma.unsafe_load[width=64](c * 64)
        var xv = x.unsafe_load[width=64](c * 64)
        x.unsafe_store(c * 64, xv + nv)
