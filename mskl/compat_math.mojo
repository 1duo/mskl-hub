# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""HVX implementations of math functions."""

from std.bit import count_leading_zeros
from std.memory import bitcast
from std.sys import bit_width_of, llvm_intrinsic
from std.utils.numerics import FPUtils, inf


@inline(.always)
def _vavg[
    dt: DType, w: SIMDLength, //
](a: SIMD[dt, w], b: SIMD[dt, w]) -> SIMD[dt, w]:
    """Computes `floor((a + b) / 2)` without overflow, like HVX `vavg`."""
    return (a & b) + ((a ^ b) >> type_of(a)(1))


@inline(.always)
def exp(x: SIMD) -> type_of(x):
    """Computes `e^x` for float32 or float16, ported from the SDK's
    `qaic_exp_sf`.

    Computes `e^x = 2^b * p(d)` with `b = round(x * log2(e))` and
    `d = x - b * ln(2)`. Returns `inf` above `ln(max)` and 0 where the result
    would be subnormal or below. Results near the subnormal range are not
    accurate.

    Args:
        x: The input vector.

    Returns:
        `e^x` for each element.
    """
    comptime assert x.dtype in (DType.float32, DType.float16)
    comptime F = type_of(x)
    comptime IT = DType.int32 if x.dtype == .float32 else DType.int16
    comptime UT = DType.uint32 if x.dtype == .float32 else DType.uint16
    comptime I = SIMD[IT, x.length]
    comptime U = SIMD[UT, x.length]
    comptime n = bit_width_of[x.dtype]()
    comptime m = FPUtils[x.dtype].mantissa_width()
    comptime e = n - m - 1
    comptime bias = FPUtils[x.dtype].exponent_bias()

    var a = x * F(1.442695)
    comptime if x.dtype == .float32:
        # Clamp to the int32 range.
        a = a.clamp(-2147483648.0, 2147483520.0)

    # b = round(a), with integer ops only.
    var bi = bitcast[IT](a)
    var neg_one = I(-1)
    var mant = (bi << I(e)) | I(Scalar[IT].MIN)

    var rshval = min(
        I(bias + n - 3) - ((bi >> I(m)) & I((1 << e) - 1)), I(n - 1)
    )
    var not_bigval = rshval.gt(I(0))
    rshval = not_bigval.select(rshval, rshval + I(1))
    var overflow = rshval.lt(I(0))
    mant = overflow.select(neg_one, mant)
    rshval = max(rshval, I(0))

    mant = (mant.cast[UT]() >> U(1)).cast[IT]()
    mant = mant >> rshval
    mant = _vavg(mant, not_bigval.select(I(0), mant))

    var signbit = overflow.select(neg_one, bi >> I(n - 1))
    var b = overflow.select(mant, mant + signbit) ^ signbit

    # c = float(b), with integer ops only.
    var sign = b.cast[UT]() & U(1 << (n - 1))
    var is_pos = b.gt(I(0))
    var magnitude = is_pos.select(b, (b + neg_one) ^ neg_one).cast[UT]()
    var clz = count_leading_zeros(magnitude)
    var exponent = (U(n - 1) - clz) + U(bias)
    # Clamped so the shift stays in range for saturated lanes.
    var shift = min(max(clz.cast[IT]() - I(e), I(0)), I(n - 1))
    var mantissa = (magnitude << shift.cast[UT]()) & U((1 << m) - 1)
    var c_u = mantissa | sign | (exponent << U(m))
    var c = bitcast[x.dtype](b.eq(I(0)).select(U(0), c_u))

    # ln(2) is split in two parts for precision.
    var d = x - c * F(0.69335937) + c * F(2.1219444e-4)
    var p = F(1.3981999e-3) + d * F(1.9875691e-4)
    p = F(8.333452e-3) + d * p
    p = F(4.1665796e-2) + d * p
    p = F(0.16666666) + d * p
    p = F(0.5) + d * p
    var j = F(1.0) + (d + d * d * p)

    # Multiply by 2^b by adding b to the exponent bits.
    var k = bitcast[x.dtype](bitcast[IT](j) + (b << I(m)))

    # ln(max), and -bias / log2(e): below it the exponent add underflows into
    # the sign bit.
    comptime hi = 88.72283 if x.dtype == .float32 else 11.0898
    comptime lo = -88.02969 if x.dtype == .float32 else -10.39721
    var big = x.gt(F(hi)).select(F(inf[x.dtype]()), k)
    return x.gt(F(lo)).select(big, F(0))


@inline(.always)
def _rcp_f32(x: SIMD) -> type_of(x):
    """Computes `1 / x` for positive normal float32 `x`, since HVX has no
    divide."""
    var y = bitcast[x.dtype](
        SIMD[.int32, x.length](0x7EF311C7) - bitcast[.int32](x)
    )
    comptime for _ in range(3):
        y = y * (type_of(x)(2) - x * y)
    return y


@inline(.always)
def _tanh_rational(x: SIMD) -> type_of(x):
    """Computes `tanh(x)` for float32 with the stdlib rational approximation,
    with the divide done as a reciprocal and Newton steps."""
    comptime assert x.dtype == .float32
    comptime F = type_of(x)
    var xc = x.clamp(-9, 9)
    var x2 = xc * xc
    var p = F(-2.76076847742355e-16)
    p = p * x2 + F(2.00018790482477e-13)
    p = p * x2 + F(-8.60467152213735e-11)
    p = p * x2 + F(5.12229709037114e-08)
    p = p * x2 + F(1.48572235717979e-05)
    p = p * x2 + F(6.37261928875436e-04)
    p = p * x2 + F(4.89352455891786e-03)
    var q = F(1.19825839466702e-06)
    q = q * x2 + F(1.18534705686654e-04)
    q = q * x2 + F(2.26843463243900e-03)
    q = q * x2 + F(4.89352518554385e-03)
    # Rounding can give results just above 1.
    return (xc * p * _rcp_f32(q)).clamp(-1, 1)


# Degree 4 polynomials in x for tanh on 16 segments of [-4, 4], from the
# SDK's `c*_coeffs_tanh_vhf`.
comptime _TANH_C0 = SIMD[.float32, 16](
    -0.7345475568120874,
    -0.5546634274947786,
    -0.30910780976401864,
    -0.03278632152275207,
    0.1451431871609979,
    0.10766217429485533,
    0.00868195702352681,
    -1.7514519177197485e-06,
    8.292502804402302e-06,
    -0.010083668774086577,
    -0.11160466734648895,
    -0.1423492306273432,
    0.03791699296918527,
    0.3108887084130798,
    0.5568707173016321,
    0.7351867835097498,
)
comptime _TANH_C1 = SIMD[.float32, 16](
    0.23781742408639406,
    0.44509672718558563,
    0.7751567819158192,
    1.2199672730840527,
    1.5735557090323564,
    1.4559804828809917,
    1.0544128734574438,
    0.999606617628598,
    0.9994000347080412,
    1.0622444462007428,
    1.4687812706016867,
    1.567101502683713,
    1.210914489892121,
    0.7725397578509926,
    0.4423809161815425,
    0.23714001854743097,
)
comptime _TANH_C2 = SIMD[.float32, 16](
    0.08144078486916961,
    0.17110220387799052,
    0.3377054448836596,
    0.6067882186508622,
    0.8710696625833367,
    0.7345206542995165,
    0.11581799000544123,
    -0.007520214044069634,
    0.009243812060476073,
    -0.13197942905812982,
    -0.7500264757233861,
    -0.8654927560645292,
    -0.6008088538722232,
    -0.3362648607271686,
    -0.16985008941642982,
    -0.08117175178897969,
)
comptime _TANH_C3 = SIMD[.float32, 16](
    0.01259477976101088,
    0.029850008787884196,
    0.06727817506142127,
    0.13977522109163484,
    0.22783343445816834,
    0.1580474139580918,
    -0.2709405374639698,
    -0.38175545343565576,
    -0.386990904558361,
    -0.25633433312502546,
    0.16635275531069293,
    0.22569714036915725,
    0.13802300125524244,
    0.06692611557939782,
    0.029593631074237056,
    0.01254732129361526,
)
comptime _TANH_C4 = SIMD[.float32, 16](
    0.000740239521641662,
    0.001986780527810875,
    0.005144262527834039,
    0.012483887160861117,
    0.023520628015600863,
    0.010251174828734264,
    -0.1026295908183462,
    -0.1302874253678156,
    0.13551707922046544,
    0.09774867864572642,
    -0.011911047031281314,
    -0.02321452612417025,
    -0.01229166335433884,
    -0.00511203312936808,
    -0.001967109660154271,
    -0.0007371019869240934,
)


def _half_table(c: SIMD[.float32, 16], hi: Bool) -> SIMD[.int32, 32]:
    """Returns a `vlut16` table with the low or high 16 bits of `c` in the
    low half of words 0 to 15."""
    var bits = bitcast[.int32, 16](c)
    var half = ((bits >> 16) if hi else bits) & 0xFFFF
    return half.join(SIMD[.int32, 16](0))


@inline(.always)
def _vlut16(idx: SIMD[.int32, 32], table: SIMD[.int32, 32]) -> SIMD[.int32, 32]:
    """Returns `table.h[2 * idx[i]]` for each halfword `i`, in lane order.

    `idx` holds one index in 0..15 per halfword, in the low byte. The high
    byte must not match, so set it to 0xF0.
    """
    var pair = llvm_intrinsic[
        "llvm.hexagon.V6.vlutvwh.128B",
        SIMD[.int32, 64],
        has_side_effect=False,
    ](idx, table, Int32(0))
    # Even bytes go to the low vector, odd bytes (all unmatched) to the high.
    return pair.slice[32]()


@inline(.always)
def _lookup_f32[
    length: SIMDLength, //, c: SIMD[.float32, 16]
](idx: SIMD[.uint16, length]) -> SIMD[.float32, length]:
    """Returns `c[idx[i]]` for each of the 64 indices in `idx`."""
    comptime lo_table = _half_table(c, False)
    comptime hi_table = _half_table(c, True)
    var i = bitcast[.int32, 32](idx)
    var lo = _vlut16(i, lo_table)
    var hi = _vlut16(i, hi_table)
    # Interleave halfwords: word i = lo.h[i] | hi.h[i] << 16.
    var words = llvm_intrinsic[
        "llvm.hexagon.V6.vshuffvdd.128B",
        SIMD[.int32, 64],
        has_side_effect=False,
    ](hi, lo, Int32(-2))
    return bitcast[.float32, length](words)


@inline(.always)
def _tanh_lut(x: SIMD) -> type_of(x):
    """Computes `tanh(x)` for float16 x 64, ported from the SDK's
    `qhmath_hvx_tanh_vhf`.

    Uses `x` for |x| < 0.03, a degree 4 polynomial per segment of width 0.5
    on [-4, 4] computed in float32, a line on 4 < |x| <= 5, and 1 beyond.
    """
    comptime assert x.dtype == .float16 and x.length == 64
    comptime F = type_of(x)

    # t in [16, 32), so the top 4 mantissa bits are the segment index.
    var t = (x.clamp(-4, 3.99) + F(4)) * F(2) + F(16)
    comptime U = SIMD[.uint16, x.length]
    var idx = ((bitcast[.uint16](t) >> U(6)) & U(0xF)) | U(0xF000)

    var xf = x.cast[.float32]()
    var p = _lookup_f32[_TANH_C4](idx)
    p = p * xf + _lookup_f32[_TANH_C3](idx)
    p = p * xf + _lookup_f32[_TANH_C2](idx)
    p = p * xf + _lookup_f32[_TANH_C1](idx)
    p = p * xf + _lookup_f32[_TANH_C0](idx)
    var poly = p.cast[x.dtype]()

    # Line from (4, tanh(4)) to (5, tanh(5)), capped at 1, with the sign of x.
    comptime slope = 1 - 0.9993296
    var a = abs(x)
    var line = min(F(1 - 5 * slope) + F(slope) * a, F(1))
    line = bitcast[x.dtype](
        bitcast[.uint16](line) | (bitcast[.uint16](x) & U(0x8000))
    )
    # The segment fits are not exact at 0, so use tanh(x) ~= x there. The
    # error x^3 / 3 is below half an ulp.
    var r = a.gt(F(4)).select(line, poly)
    return a.lt(F(0.03)).select(x, r)


@inline(.always)
def tanh(x: SIMD) -> type_of(x):
    """Computes `tanh(x)` for float32 or float16 x 64.

    Float32 uses a rational approximation. Float16 uses a piecewise
    polynomial picked with `vlut16`, ported from the SDK.

    Args:
        x: The input vector.

    Returns:
        `tanh(x)` for each element.
    """
    comptime if x.dtype == .float32:
        return _tanh_rational(x)
    else:
        return _tanh_lut(x)

# MSKL vector math wrappers. The MaxMo source imported the SDK runtime names;
# MSKL provides the same math from this module so both toolchains emit inline
# HVX code and the skel has no undefined _hexagon_runtime_* imports.
@inline(.always)
def mskl_exp32(x: SIMD[DType.float32, 32]) -> SIMD[DType.float32, 32]:
    return exp(x)


@inline(.always)
def mskl_exp64(x: SIMD[DType.float32, 64]) -> SIMD[DType.float32, 64]:
    return exp(x)


@inline(.always)
def mskl_tanh32(x: SIMD[DType.float32, 32]) -> SIMD[DType.float32, 32]:
    return tanh(x)


@inline(.always)
def mskl_tanh64(x: SIMD[DType.float32, 64]) -> SIMD[DType.float32, 64]:
    return tanh(x)
