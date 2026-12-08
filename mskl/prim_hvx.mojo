"""HVX primitives shared by every kernel: SIMD aliases, qf32 arithmetic, int8 dot products (vrmpy),
sigmoid/SiLU on vectors, weight-vector loads and L2 prefetch. No model shapes and no kernels live here."""

from prim_assert import device_assert
from compat_math import mskl_exp32, mskl_tanh32
from std.math import exp
from std.memory import bitcast
from std.origin import ImmUntrackedOrigin
from std.sys.intrinsics import llvm_intrinsic
from tune import SILU_TANH


comptime F = DType.float32


@inline(.always)
def _vec_exp32(x: SIMD[F, 32]) -> SIMD[F, 32]:
    return mskl_exp32(x)


@inline(.always)
def _vec_exp64(x: SIMD[F, 64]) -> SIMD[F, 64]:
    return mskl_exp32(x.slice[32, offset=0]()).join(mskl_exp32(x.slice[32, offset=32]()))


@inline(.always)
def _vec_tanh32(x: SIMD[F, 32]) -> SIMD[F, 32]:
    return mskl_tanh32(x)


@inline(.always)
def _vec_tanh64(x: SIMD[F, 64]) -> SIMD[F, 64]:
    return mskl_tanh32(x.slice[32, offset=0]()).join(mskl_tanh32(x.slice[32, offset=32]()))


comptime LOG2E = 1.4426950408889634
comptime EXP2_P5 = 0.0013390863314270973
comptime EXP2_P4 = 0.009676031768321991
comptime EXP2_P3 = 0.055503569543361664
comptime EXP2_P2 = 0.2402210682630539
comptime EXP2_P1 = 0.6931471824645996
comptime EXP2_P0 = 1.0000001192092896
comptime EXP_REDUCE_MAGIC = 12582912.0
comptime EXP_REDUCE_BIAS = 0x4B400000


@inline(.always)
def _sigmoid(x: Float32) -> Float32:
    """exp is only evaluated on a non-positive argument (e^-x overflows for x << 0; this is the
    gated-SiLU overflow trap shared by the family kernels)."""
    if x >= 0:
        return 1.0 / (1.0 + exp(-x))
    var e = exp(x)
    return e / (1.0 + e)


@inline(.always)
def _vec_sigmoid(x: SIMD[F, 64]) -> SIMD[F, 64]:
    """sigmoid on 64 lanes with the DSP's vector exp (two 32-lane calls); _vec_sigmoid32 is the 32-lane form. exp only sees -|x| <= 0, so it cannot overflow:
    sigmoid(x) = 1/(1+e^-x) for x >= 0, e^x/(1+e^x) for x < 0 (the Qwen3 SiLU overflow bug)."""
    var neg = x.lt(SIMD[F, 64](0))
    var z = neg.select(x, -x)  # -|x|
    var e = mskl_exp32(z.slice[32, offset=0]()).join(
        mskl_exp32(z.slice[32, offset=32]())
    )
    var d = SIMD[F, 64](1.0) + e
    return neg.select(e, SIMD[F, 64](1.0)) / d


@inline(.always)
def _vec_silu(x: SIMD[F, 64]) -> SIMD[F, 64]:
    """x * sigmoid(x). With SILU_TANH, sigmoid(x) = 0.5 + 0.5 * tanh(x / 2): the vector tanh has no divide, while
    `a / b` on HVX fp32 lowered to 32 scalar sfrecipa Newton sequences per vector (the SiLU pass was 79 us/layer)."""
    comptime if SILU_TANH:
        var h = x * SIMD[F, 64](0.5)
        var t = mskl_tanh32(h.slice[32, offset=0]()).join(
            mskl_tanh32(h.slice[32, offset=32]()))
        return h + h * t
    else:
        return x * _vec_sigmoid(x)


# One 32-bit lane per OUTPUT ROW (32 rows per tile): vrmpybus multiplies the 4 unsigned weight bytes of a lane by the 4
# signed activation bytes of ONE scalar word and sums them, so the activation is a scalar (no replication) and no
# horizontal reduction is ever needed. Activations are quantized per 32-element block to int8 once per projection group.
# Activation buffer: [codes int8 K][scale f32 K/32][sum16 i32 K/16].

comptime I32x32 = SIMD[DType.int32, 32]


@inline(.always)
def _w_to_f32(x: I32x32) -> SIMD[F, 32]:
    """int32 -> fp32 with the native v73 `vconv_sf_w`. `.cast[float32]()` lowers to a ~30-instruction
    integer emulation (vcl0/vasl/vmux)."""
    return bitcast[F, 32](llvm_intrinsic["llvm.hexagon.V6.vconv.sf.w.128B", I32x32, has_side_effect=False](x))


@inline(.always)
def _sf_to_w(x: SIMD[F, 32]) -> I32x32:
    """fp32 -> int32 with the native v73 `vconv_w_sf` (truncates toward zero; callers add +-0.5 first to
    round half away from zero). `.cast[int32]()` is emulated."""
    return llvm_intrinsic["llvm.hexagon.V6.vconv.w.sf.128B", I32x32, has_side_effect=False](bitcast[DType.int32, 32](x))


@inline(.always)
def _vrmpy_acc(acc: I32x32, u: I32x32, rt: Int32) -> I32x32:
    """acc.w += sum over 4 bytes of (u.ub * rt.b): one instruction, 128 multiply-accumulates."""
    return llvm_intrinsic["llvm.hexagon.V6.vrmpybus.acc.128B", I32x32, has_side_effect=False](acc, u, rt)


@inline(.always)
def _w_to_sf(v: I32x32) -> I32x32:
    """int32 -> f32 bits via the hardware convert (a plain cast[] lowers to ~25 instructions)."""
    return llvm_intrinsic["llvm.hexagon.V6.vconv.sf.w.128B", I32x32, has_side_effect=False](v)


@inline(.always)
def _mul_qf(a: I32x32, b: I32x32) -> I32x32:
    return llvm_intrinsic["llvm.hexagon.V6.vmpy.qf32.sf.128B", I32x32, has_side_effect=False](a, b)


@inline(.always)
def _add_qf(a: I32x32, b: I32x32) -> I32x32:
    return llvm_intrinsic["llvm.hexagon.V6.vadd.qf32.128B", I32x32, has_side_effect=False](a, b)


@inline(.always)
def _qf_to_sf(a: I32x32) -> I32x32:
    return llvm_intrinsic["llvm.hexagon.V6.vconv.sf.qf32.128B", I32x32, has_side_effect=False](a)


@inline(.always)
def _splat_f(x: Float32) -> I32x32:
    return I32x32(bitcast[DType.int32, 1](x)[0])


@inline(.always)
def _l2fetch(p: Pointer[UInt8, ImmUntrackedOrigin], nbytes: Int):
    """Hint: pull `nbytes` (<= 65535) starting at p into L2 (reference's hvx_l2fetch). Pure hint: a bad address is ignored."""
    var ctrl = (UInt64(nbytes) << 32) | (UInt64(nbytes) << 16) | UInt64(1)   # stride | width | height=1
    llvm_intrinsic["llvm.hexagon.Y5.l2fetch", NoneType, has_side_effect=True](p, ctrl)


@inline(.always)
def _l2fetch_rows(p: Pointer[UInt8, ImmUntrackedOrigin], width: Int, stride: Int, rows: Int):
    """Hint: `rows` (<= 65535) rows of `width` bytes, `stride` bytes apart (both < 65536), into L2: one 2-D
    l2fetch for a column block of a row-major matrix."""
    var ctrl = (UInt64(stride) << 32) | (UInt64(width) << 16) | UInt64(rows)
    llvm_intrinsic["llvm.hexagon.Y5.l2fetch", NoneType, has_side_effect=True](p, ctrl)


@inline(.always)
def _l2fetch_range(p: Pointer[UInt8, ImmUntrackedOrigin], nbytes: Int):
    """Same hint for a range larger than the 16-bit l2fetch length field."""
    var off = 0
    while off < nbytes:
        _l2fetch(p.unsafe_offset(off), min(nbytes - off, 65280))
        off += 65280


@inline(.always)
def _wvec(p: Pointer[UInt8, ImmUntrackedOrigin], off: Int) -> I32x32:
    device_assert(off % 128 == 0, "weight vector offset must be 128B aligned")
    return p.unsafe_offset(off).unsafe_bitcast[Int32]().unsafe_load[width=32, alignment=128](0)


@inline(.always)
def _vec_sigmoid32(x: SIMD[F, 32]) -> SIMD[F, 32]:
    """32-lane sigmoid with the DSP vector exp; exp only sees -|x| <= 0, so it cannot overflow."""
    var neg = x.lt(SIMD[F, 32](0))
    var z = neg.select(x, -x)
    var e = mskl_exp32(z)
    var d = SIMD[F, 32](1.0) + e
    return neg.select(e, SIMD[F, 32](1.0)) / d


@inline(.always)
def _vec_silu32(x: SIMD[F, 32]) -> SIMD[F, 32]:
    """32-lane _vec_silu (tanh form under SILU_TANH)."""
    comptime if SILU_TANH:
        var h = x * SIMD[F, 32](0.5)
        return h + h * mskl_tanh32(h)
    else:
        return x * _vec_sigmoid32(x)


@inline(.always)
def _rsqrt_fast[w: Int](x: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    """1 / sqrt(x) for x > 0: the 0x5f3759df guess and three Newton steps (relative error ~1e-7); no divide."""
    comptime VF = SIMD[DType.float32, w]
    comptime VI = SIMD[DType.int32, w]
    var y = bitcast[DType.float32, w](VI(0x5F3759DF) - (bitcast[DType.int32, w](x) >> VI(1)))
    var hx = x * VF(0.5)
    comptime for _ in range(3):
        y = y * (VF(1.5) - hx * y * y)
    return y


@inline(.always)
def _exp_fast[w: Int](x: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    """e^x inline: 2^z, z = x log2(e) clamped to [-126, 126], by round-to-integer and the degree-5 polynomial of
    _sigmoid_fast (relative error ~2e-7 in fp32). Below -87 it returns ~1e-38, not 0: callers that need exact zeros
    (masked softmax lanes) select them."""
    comptime VF = SIMD[DType.float32, w]
    comptime VI = SIMD[DType.int32, w]
    var z = min(max(x * VF(LOG2E), VF(-126.0)), VF(126.0))
    var tt = z + VF(EXP_REDUCE_MAGIC)
    var r = tt - VF(EXP_REDUCE_MAGIC)
    var f = z - r
    var p = VF(EXP2_P5)
    p = p * f + VF(EXP2_P4)
    p = p * f + VF(EXP2_P3)
    p = p * f + VF(EXP2_P2)
    p = p * f + VF(EXP2_P1)
    p = p * f + VF(EXP2_P0)
    var n = bitcast[DType.int32, w](tt) - VI(EXP_REDUCE_BIAS)
    return bitcast[DType.float32, w](bitcast[DType.int32, w](p) + (n << 23))


@inline(.always)
def _exp_fast3[w: Int](x: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    """e^x with a degree-3 2^f polynomial (max relative error 1.4e-4 on f in [-0.5, 0.5]); same range
    reduction and exponent insertion as _exp_fast, two fewer FMAs."""
    comptime VF = SIMD[DType.float32, w]
    comptime VI = SIMD[DType.int32, w]
    var z = min(max(x * VF(LOG2E), VF(-126.0)), VF(126.0))
    var tt = z + VF(EXP_REDUCE_MAGIC)
    var r = tt - VF(EXP_REDUCE_MAGIC)
    var f = z - r
    var p = VF(0.05502926645155067)
    p = p * f + VF(0.24225698192662354)
    p = p * f + VF(0.6932530549963463)
    p = p * f + VF(0.9999513386570421)
    var n = bitcast[DType.int32, w](tt) - VI(EXP_REDUCE_BIAS)
    return bitcast[DType.float32, w](bitcast[DType.int32, w](p) + (n << 23))


@inline(.always)
def _exp_fast_f32(x: Float32) -> Float32:
    """Scalar e^x with the same degree-5 2^f polynomial as _exp_fast (for the softmax max-correction)."""
    var z = min(max(x * Float32(LOG2E), Float32(-126.0)), Float32(126.0))
    var tt = z + Float32(EXP_REDUCE_MAGIC)
    var r = tt - Float32(EXP_REDUCE_MAGIC)
    var f = z - r
    var p = Float32(EXP2_P5)
    p = p * f + Float32(EXP2_P4)
    p = p * f + Float32(EXP2_P3)
    p = p * f + Float32(EXP2_P2)
    p = p * f + Float32(EXP2_P1)
    p = p * f + Float32(EXP2_P0)
    var n = bitcast[DType.int32](tt) - Int32(EXP_REDUCE_BIAS)
    return bitcast[DType.float32](bitcast[DType.int32](p) + (n << 23))


@inline(.always)
def _sigmoid_fast[w: Int](g: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    """sigmoid(g) = 1 / (1 + 2^z), z = -g log2(e), inline: 2^z by round-to-integer (the 1.5 * 2^23 add, whose
    result is an integer however it rounds) and a degree-5 polynomial on the remainder, 1 / d by three Newton
    steps from the exponent-flip guess (llama.cpp's hvx_vec_inverse_f32). Max relative error 3.7e-6 (numpy,
    |g| <= 100); no runtime call and no divide. One serial chain of ~45 ops per vector, so callers pass
    w = 128 (four independent HVX vectors) for the scheduler to interleave."""
    comptime VF = SIMD[DType.float32, w]
    comptime VI = SIMD[DType.int32, w]
    var z = min(max(g * VF(-LOG2E), VF(-126.0)), VF(126.0))
    var tt = z + VF(EXP_REDUCE_MAGIC)
    var r = tt - VF(EXP_REDUCE_MAGIC)
    var f = z - r
    var p = VF(EXP2_P5)
    p = p * f + VF(EXP2_P4)
    p = p * f + VF(EXP2_P3)
    p = p * f + VF(EXP2_P2)
    p = p * f + VF(EXP2_P1)
    p = p * f + VF(EXP2_P0)
    var n = bitcast[DType.int32, w](tt) - VI(EXP_REDUCE_BIAS)
    var d = VF(1.0) + bitcast[DType.float32, w](bitcast[DType.int32, w](p) + (n << 23))
    var rr = bitcast[DType.float32, w](VI(0x7EF311C7) - bitcast[DType.int32, w](d))
    comptime for _ in range(3):
        rr = rr * (VF(2.0) - d * rr)
    return rr


@inline(.always)
def _silu_fast[w: Int](g: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    """g * sigmoid(g) with _sigmoid_fast."""
    return g * _sigmoid_fast[w](g)
