"""Shared weight-tile geometry and the format-specialized GEMV tile.

The block sizes and byte counts live in maxmo/formats and reach the kernels as generated constants; the
per-format tile body lives here so every GEMV variant reads the same code.
"""

from std.math import iota
from std.memory import bitcast
from std.origin import ImmUntrackedOrigin

from formats import WeightFormat
from model_gen import (ACT_STRIDE, FMT_Q4_0_BYTES, FMT_Q4_0_ELEMS, FMT_Q4_1_ELEMS, FMT_Q5_K_ELEMS, FMT_Q6C_ELEMS, FMT_Q6_K_ELEMS, FMT_Q8_0_ELEMS)
from prim_hvx import F, _add_qf, _mul_qf, _qf_to_sf, _splat_f, _vrmpy_acc, _w_to_sf, _wvec


comptime I32x32 = SIMD[DType.int32, 32]


comptime PREFETCH = True


comptime PF_AHEAD = 1


comptime PF_AHEAD_LONG = 3   # the 7760-tile LM head: deeper lookahead pays; the 28-192-tile layer GEMVs prefer 1


@inline(.always)
def _nib_acc(bp: Pointer[UInt8, ImmUntrackedOrigin], cw: Pointer[Int32, ImmUntrackedOrigin]) -> I32x32:
    """4 packed-nibble vectors (lo nibble = element 4i+j, hi nibble = element 16+4i+j) against 8 activation words."""
    var m_lo = I32x32(0x0F0F0F0F)
    var m_hi = I32x32(-0x0F0F0F10)  # 0xF0F0F0F0
    var lo = I32x32(0)
    var hi = I32x32(0)
    for i in range(4):
        var p = _wvec(bp, i * 128)
        lo = _vrmpy_acc(lo, p & m_lo, cw[unsafe_offset=i])
        hi = _vrmpy_acc(hi, p & m_hi, cw[unsafe_offset=4 + i])
    return lo + (hi >> 4)


@inline(.always)
def _byte_acc(bp: Pointer[UInt8, ImmUntrackedOrigin], cw: Pointer[Int32, ImmUntrackedOrigin], nvec: Int) -> I32x32:
    var acc = I32x32(0)
    for g in range(nvec):
        acc = _vrmpy_acc(acc, _wvec(bp, g * 128), cw[unsafe_offset=g])
    return acc


@inline(.always)
def _q5k_contrib(
    bp: Pointer[UInt8, ImmUntrackedOrigin],
    codes: Pointer[Int32, ImmUntrackedOrigin],
    asc: Pointer[Float32, ImmUntrackedOrigin],
    s16: Pointer[Int32, ImmUntrackedOrigin],
    b: Int,
) -> I32x32:
    """One q5_k block's qf32 contribution (8 data vectors + the -M*sum(act) offset term) for one activation stage."""
    var acc = _byte_acc(bp, codes.unsafe_offset(b * 8), 8)
    var asf = asc[unsafe_offset=b]
    var s32 = Float32(s16[unsafe_offset=2 * b] + s16[unsafe_offset=2 * b + 1])
    var ds = _qf_to_sf(_mul_qf(_wvec(bp, 1024), _splat_f(asf)))
    return _add_qf(_mul_qf(_w_to_sf(acc), ds), _mul_qf(_wvec(bp, 1152), _splat_f(-asf * s32)))


@inline(.always)
def _q4_contrib_masked(
    l0: I32x32,
    l1: I32x32,
    l2: I32x32,
    l3: I32x32,
    h0: I32x32,
    h1: I32x32,
    h2: I32x32,
    h3: I32x32,
    wsc: I32x32,
    codes: Pointer[Int32, ImmUntrackedOrigin],
    asc: Pointer[Float32, ImmUntrackedOrigin],
    s16: Pointer[Int32, ImmUntrackedOrigin],
    b: Int,
) -> I32x32:
    """One q4_0 block's qf32 contribution for one activation stage, from nibble vectors the caller has already
    masked so a second stage reuses them instead of masking the data again."""
    var lo = _vrmpy_acc(I32x32(0), l0, codes[unsafe_offset=b * 8 + 0])
    lo = _vrmpy_acc(lo, l1, codes[unsafe_offset=b * 8 + 1])
    lo = _vrmpy_acc(lo, l2, codes[unsafe_offset=b * 8 + 2])
    lo = _vrmpy_acc(lo, l3, codes[unsafe_offset=b * 8 + 3])
    var hi = _vrmpy_acc(I32x32(0), h0, codes[unsafe_offset=b * 8 + 4])
    hi = _vrmpy_acc(hi, h1, codes[unsafe_offset=b * 8 + 5])
    hi = _vrmpy_acc(hi, h2, codes[unsafe_offset=b * 8 + 6])
    hi = _vrmpy_acc(hi, h3, codes[unsafe_offset=b * 8 + 7])
    var acc = lo + (hi >> 4)
    acc -= I32x32(8 * (s16[unsafe_offset=2 * b] + s16[unsafe_offset=2 * b + 1]))
    var ds = _qf_to_sf(_mul_qf(wsc, _splat_f(asc[unsafe_offset=b])))
    return _mul_qf(_w_to_sf(acc), ds)


@inline(.always)
def _gemv_tile_impl[kind: Int, npass: Int](
    act: Pointer[UInt8, ImmUntrackedOrigin],
    tp: Pointer[UInt8, ImmUntrackedOrigin],
    t: Int,
    n: Int,
    k: Int,
) -> SIMD[F, 32]:
    comptime assert 0 <= kind <= 5 and 1 <= npass <= 2, "invalid specialization"
    var nb32 = k // 32
    var total = I32x32(0)  # qf32 zero is all-zero bits
    if kind == 0:
        # Two activation stages share ONE pass over the tile: the four data vectors and the scale of a block
        # are loaded once and both stages' vrmpybus chains run on them (stage 2 only when it is used).
        # Tile: nb32*512 data bytes then nb32*64 bytes of fp16 scales.
        var sp = tp.unsafe_offset(nb32 * 512)
        var codes1 = act.unsafe_offset(0).unsafe_bitcast[Int32]()
        var asc1 = act.unsafe_offset(k).unsafe_bitcast[Float32]()
        var s16a = act.unsafe_offset(k + 4 * nb32).unsafe_bitcast[Int32]()
        var codes2 = act.unsafe_offset(ACT_STRIDE).unsafe_bitcast[Int32]()
        var asc2 = act.unsafe_offset(ACT_STRIDE + k).unsafe_bitcast[Float32]()
        var s16b = act.unsafe_offset(ACT_STRIDE + k + 4 * nb32).unsafe_bitcast[Int32]()
        var total2 = I32x32(0)
        var m_lo = I32x32(0x0F0F0F0F)
        var m_hi = I32x32(-0x0F0F0F0F10)  # 0xF0F0F0F0
        for b in range(nb32):
            var bp = tp.unsafe_offset(b * 512)
            var p0 = _wvec(bp, 0)
            var p1 = _wvec(bp, 128)
            var p2 = _wvec(bp, 256)
            var p3 = _wvec(bp, 384)
            var wsc = bitcast[DType.int32, 32](sp.unsafe_offset(b * 64).unsafe_bitcast[Float16]().unsafe_load[width=32, alignment=64](0).cast[DType.float32]())
            var l0 = p0 & m_lo
            var l1 = p1 & m_lo
            var l2 = p2 & m_lo
            var l3 = p3 & m_lo
            var h0 = p0 & m_hi
            var h1 = p1 & m_hi
            var h2 = p2 & m_hi
            var h3 = p3 & m_hi
            total = _add_qf(total, _q4_contrib_masked(l0, l1, l2, l3, h0, h1, h2, h3, wsc, codes1, asc1, s16a, b))
            if npass == 2:
                total2 = _add_qf(total2, _q4_contrib_masked(l0, l1, l2, l3, h0, h1, h2, h3, wsc, codes2, asc2, s16b, b))
        if npass == 2:
            total = _add_qf(total, total2)
    else:
        var fused = (kind == 3) and (npass == 2)  # q5_k is the only two-stage format left on this path
        if fused:
            # Same idea for q5_k: the 10 vectors of a block are loaded once and used by both stages.
            var codes1 = act.unsafe_offset(0).unsafe_bitcast[Int32]()
            var asc1 = act.unsafe_offset(k).unsafe_bitcast[Float32]()
            var s16a = act.unsafe_offset(k + 4 * nb32).unsafe_bitcast[Int32]()
            var codes2 = act.unsafe_offset(ACT_STRIDE).unsafe_bitcast[Int32]()
            var asc2 = act.unsafe_offset(ACT_STRIDE + k).unsafe_bitcast[Float32]()
            var s16b = act.unsafe_offset(ACT_STRIDE + k + 4 * nb32).unsafe_bitcast[Int32]()
            var total2 = I32x32(0)
            for b in range(nb32):
                var bp = tp.unsafe_offset(b * 1280)
                total = _add_qf(total, _q5k_contrib(bp, codes1, asc1, s16a, b))
                total2 = _add_qf(total2, _q5k_contrib(bp, codes2, asc2, s16b, b))
            total = _add_qf(total, total2)
        for ps in range(0 if fused else npass):
            var codes = act.unsafe_offset(ps * ACT_STRIDE).unsafe_bitcast[Int32]()
            var asc = act.unsafe_offset(ps * ACT_STRIDE + k).unsafe_bitcast[Float32]()
            var s16 = act.unsafe_offset(ps * ACT_STRIDE + k + 4 * nb32).unsafe_bitcast[Int32]()
            if kind == 1:
                for b in range(nb32):
                    var bp = tp.unsafe_offset(b * 768)
                    var acc = _nib_acc(bp, codes.unsafe_offset(b * 8))
                    var asf = asc[unsafe_offset=b]
                    var s32 = Float32(s16[unsafe_offset=2 * b] + s16[unsafe_offset=2 * b + 1])
                    var ds = _qf_to_sf(_mul_qf(_wvec(bp, 512), _splat_f(asf)))
                    total = _add_qf(total, _mul_qf(_w_to_sf(acc), ds))
                    total = _add_qf(total, _mul_qf(_wvec(bp, 640), _splat_f(asf * s32)))
            elif kind == 2:
                for b in range(nb32):
                    var bp = tp.unsafe_offset(b * 1152)
                    var acc = _byte_acc(bp, codes.unsafe_offset(b * 8), 8)
                    acc -= I32x32(128 * (s16[unsafe_offset=2 * b] + s16[unsafe_offset=2 * b + 1]))
                    var ds = _qf_to_sf(_mul_qf(_wvec(bp, 1024), _splat_f(asc[unsafe_offset=b])))
                    total = _add_qf(total, _mul_qf(_w_to_sf(acc), ds))
            elif kind == 3:
                for b in range(nb32):
                    var bp = tp.unsafe_offset(b * 1280)
                    var acc = _byte_acc(bp, codes.unsafe_offset(b * 8), 8)
                    var asf = asc[unsafe_offset=b]
                    var s32 = Float32(s16[unsafe_offset=2 * b] + s16[unsafe_offset=2 * b + 1])
                    var ds = _qf_to_sf(_mul_qf(_wvec(bp, 1024), _splat_f(asf)))
                    total = _add_qf(total, _mul_qf(_w_to_sf(acc), ds))
                    total = _add_qf(total, _mul_qf(_wvec(bp, 1152), _splat_f(-asf * s32)))
            elif kind == 4:
                var nb16 = k // 16
                for b in range(nb16):
                    var bp = tp.unsafe_offset(b * 640)
                    var cw = codes.unsafe_offset(b * 4)
                    var acc = _vrmpy_acc(I32x32(0), _wvec(bp, 0), cw[unsafe_offset=0])
                    acc = _vrmpy_acc(acc, _wvec(bp, 128), cw[unsafe_offset=1])
                    acc = _vrmpy_acc(acc, _wvec(bp, 256), cw[unsafe_offset=2])
                    acc = _vrmpy_acc(acc, _wvec(bp, 384), cw[unsafe_offset=3])
                    acc -= I32x32(32 * s16[unsafe_offset=b])
                    var ds = _qf_to_sf(_mul_qf(_wvec(bp, 512), _splat_f(asc[unsafe_offset=b // 2])))
                    total = _add_qf(total, _mul_qf(_w_to_sf(acc), ds))
            else:
                # compact q6_k (kind 5): 384 B data (low0 | low1 | high) + int8 sc plane + per-256 fp32 d
                # plane per 16 values. Groups A=[0,4,8,12], B=[1,5,9,13], C=[2,6,10,14], D=[3,7,11,15];
                # the 2-bit high fields are used directly as bytes and the activation is permuted to match.
                var nb16 = k // 16
                var scp = tp.unsafe_offset(nb16 * 384)
                for kb in range(nb16 // 16):
                    for st in range(16):
                        var b = kb * 16 + st
                        var bp = tp.unsafe_offset(b * 384)
                        var low0 = _wvec(bp, 0)
                        var low1 = _wvec(bp, 128)
                        var high = _wvec(bp, 256)
                        var b0 = (low0 & I32x32(0x0F0F0F0F)) | ((high & I32x32(0x03030303)) << 4)
                        var b1 = ((low0 >> 4) & I32x32(0x0F0F0F0F)) | (((high >> 2) & I32x32(0x03030303)) << 4)
                        var b2 = (low1 & I32x32(0x0F0F0F0F)) | (((high >> 4) & I32x32(0x03030303)) << 4)
                        var b3 = ((low1 >> 4) & I32x32(0x0F0F0F0F)) | (((high >> 6) & I32x32(0x03030303)) << 4)
                        var cw = codes.unsafe_offset(b * 4)
                        var acc = _vrmpy_acc(I32x32(0), b0, cw[unsafe_offset=0])
                        acc = _vrmpy_acc(acc, b1, cw[unsafe_offset=1])
                        acc = _vrmpy_acc(acc, b2, cw[unsafe_offset=2])
                        acc = _vrmpy_acc(acc, b3, cw[unsafe_offset=3])
                        acc -= I32x32(32 * s16[unsafe_offset=b])
                        var scv = scp.unsafe_offset(b * 64).unsafe_bitcast[Float16]().unsafe_load[width=32, alignment=64](0).cast[DType.float32]()
                        var ds = _qf_to_sf(_mul_qf(bitcast[DType.int32, 32](scv), _splat_f(asc[unsafe_offset=b // 2])))
                        total = _add_qf(total, _mul_qf(_w_to_sf(acc), ds))
    var out = bitcast[DType.float32, 32](_qf_to_sf(total))
    var valid = n - t * 32
    if valid < 32:  # last tile: lanes past n are padding rows; their qf32 zero converts to a denormal, so mask them
        out = iota[DType.int32, 32]().lt(SIMD[DType.int32, 32](valid)).select(out, SIMD[DType.float32, 32](0))
    return out


@inline(.always)
def gemv_tile[Fmt: WeightFormat, npass: Int](
    act: Pointer[UInt8, ImmUntrackedOrigin], tp: Pointer[UInt8, ImmUntrackedOrigin],
    t: Int, n: Int, k: Int,
) -> SIMD[DType.float32, 32]:
    """One output tile in one compile-time format: no runtime kind switch in the tile body."""
    return _gemv_tile_impl[Fmt.KIND, npass](act, tp, t, n, k)


def check_tile_formats() -> None:
    """Fail the build if a format no longer has the block size the inline tile-size expressions assume."""
    comptime assert FMT_Q4_0_ELEMS == 32 and FMT_Q4_1_ELEMS == 32 and FMT_Q8_0_ELEMS == 32 and FMT_Q5_K_ELEMS == 32, "the 32-element select assumes 32-element blocks"
    comptime assert FMT_Q6C_ELEMS == 16 and FMT_Q6_K_ELEMS == 16, "the 16-element kinds"


@inline(.always)
def _q4_0_tile_bytes(k: Int) -> Int:
    """Bytes of one 32-row q4_0 tile of a K-wide matrix."""
    return (k // FMT_Q4_0_ELEMS) * FMT_Q4_0_BYTES
