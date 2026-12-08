"""Shared vector math helpers that are not HVX primitives and not model-specific."""

from compat_math import mskl_tanh32

from prim_hvx import F


@inline(.always)
def _silu_tanh(z: SIMD[F, 64]) -> SIMD[F, 64]:
    """z * sigmoid(z) with sigmoid = 0.5 + 0.5 * tanh(z / 2): no fp32 divide (which lowers to scalar reciprocals)."""
    var hz = z * SIMD[F, 64](0.5)
    var tz = mskl_tanh32(hz.slice[32, offset=0]()).join(
        mskl_tanh32(hz.slice[32, offset=32]()))
    return z * (SIMD[F, 64](0.5) + SIMD[F, 64](0.5) * tz)
