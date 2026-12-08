"""Elementwise epilogues for the Sana VAE projection ops.

The decoder's SiLU was four host numpy passes over every activation: 27 calls
and 4.8 GB of fp32 traffic in one image, 5.9 s of the 34 s VAE. Both epilogues
run on the projection output while it is still in the y slot, so the host copy
that already happens carries the finished result and the host pass disappears.

`epi_rows` is the bias + SiLU epilogue of a dense 1x1 (GLUMB `conv_inverted`) or
a fused 3x3 strip (`res_block.conv1`); `dw_gate` is the gated GLUMB depthwise,
which keeps the whole chain in the worker that owns the channels. `_silu_fast`
is the inline polynomial sigmoid (3.7e-6 max relative error, no divide and no
runtime call): the passes are DDR-bound, and the host reference uses the same
tolerance class.
"""

from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from qaic_std.target import npu_thread_idx
from prim_assert import device_assert

from model_gen import HVX_WORKERS
from prim_hvx import F, _silu_fast


def epi_rows(
    y: Pointer[Float32, MutUntrackedOrigin],
    bias: Pointer[Float32, ImmUntrackedOrigin],
    rows: Int,
    n: Int,
    ldy: Int,
    flags: Int,
):
    """y[r][j] = silu(y[r][j] + bias[j]) over `rows` rows of n columns.

    flags bit 0 adds the bias row, bit 1 applies SiLU. n must be a multiple of 64
    (every VAE channel count is; the 3-channel image head keeps its bias on the
    host because a scalar tail costs more than the whole head product). The
    padded projection rows the host never copies out are harmless.
    """
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var use_bias = flags & 1 != 0
    var use_silu = flags & 2 != 0
    for r in range(tid, rows, HVX_WORKERS):
        var yr = y.unsafe_offset(r * ldy)
        for j in range(0, n, 64):
            var v = yr.unsafe_load[width=64](j)
            if use_bias:
                v += bias.unsafe_load[width=64](j)
            if use_silu:
                v = _silu_fast[64](v)
            yr.unsafe_store(j, v)


def dw_gate(
    y: Pointer[Float32, MutUntrackedOrigin],
    x: Pointer[Float32, ImmUntrackedOrigin],
    taps: Pointer[Float32, ImmUntrackedOrigin],
    bias: Pointer[Float32, ImmUntrackedOrigin],
    vtcm: Pointer[UInt8, MutUntrackedOrigin],
    vtcm_bytes: Int,
    h: Int,
    wd: Int,
    c: Int,
    k: Int,
):
    """y[h][wd][c/2] = (dw_lo + b_lo) * silu(dw_hi + b_hi), c = 2 * f channels.

    One worker owns a 64-channel block of the low half and its partner block of
    the high half, so the gate reads only values that worker produced. (A second
    pass over the y slot reads blocks written by the other workers, and those
    stores are not visible inside the same op.)
    """
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    device_assert(c % 128 == 0, "dw_gate: c must be a multiple of 128")
    var p = k // 2
    var f = c // 2
    var zero = SIMD[DType.float32, 64](0)
    # The k source rows of both halves and this block's k*k taps are staged in the worker's VTCM region first, so
    # the k*k window loads hit VTCM at a 64-float stride instead of DDR at a `c * 4` stride. The staged row also
    # carries the k//2-column zero margin, so at k == 3 the inner loop has no bounds test and three accumulators
    # per half (three chains of three) instead of one chain of nine. Two halves: lo at j, hi at f + j.
    var pz = k // 2
    var sw = wd + 2 * pz
    var row_f = sw * 128
    var tap_f = k * k * 128
    var per = row_f * k + tap_f
    var band = k == 3 and per * HVX_WORKERS * 4 <= vtcm_bytes
    if band:
        var vt = vtcm.unsafe_bitcast[Float32]().unsafe_offset(tid * per)
        var vtt = vt.unsafe_offset(row_f * k)
        for jb in range(tid, f // 64, HVX_WORKERS):
            var j = jb * 64
            for t in range(9):
                var tp = taps.unsafe_offset(t * c)
                vtt.unsafe_store(t * 128, tp.unsafe_load[width=64](j))
                vtt.unsafe_store(t * 128 + 64, tp.unsafe_load[width=64](f + j))
            for r in range(h):
                for dy in range(3):
                    var rr = r + dy - 1
                    var row = vt.unsafe_offset(dy * row_f)
                    if rr < 0 or rr >= h:
                        for q in range(sw):
                            row.unsafe_store(q * 128, zero)
                            row.unsafe_store(q * 128 + 64, zero)
                    else:
                        var src = x.unsafe_offset((rr * wd) * c)
                        row.unsafe_store(0, zero)
                        row.unsafe_store(64, zero)
                        for px in range(wd):
                            row.unsafe_store((1 + px) * 128, src.unsafe_load[width=64](px * c + j))
                            row.unsafe_store((1 + px) * 128 + 64, src.unsafe_load[width=64](px * c + f + j))
                        row.unsafe_store((1 + wd) * 128, zero)
                        row.unsafe_store((1 + wd) * 128 + 64, zero)
                for col in range(wd):
                    var l0 = zero
                    var l1 = zero
                    var l2 = zero
                    var h0 = zero
                    var h1 = zero
                    var h2 = zero
                    comptime for dy in range(3):
                        comptime for dx in range(3):
                            var o = (dy * row_f) + (col + dx) * 128
                            var t = (dy * 3 + dx) * 128
                            var s = vt.unsafe_load[width=64](o)
                            var sh = vt.unsafe_load[width=64](o + 64)
                            var tl = vtt.unsafe_load[width=64](t)
                            var th = vtt.unsafe_load[width=64](t + 64)
                            comptime if dy == 0:
                                l0 += s * tl
                                h0 += sh * th
                            elif dy == 1:
                                l1 += s * tl
                                h1 += sh * th
                            else:
                                l2 += s * tl
                                h2 += sh * th
                    var lo = l0 + l1 + l2 + bias.unsafe_load[width=64](j)
                    var hi = h0 + h1 + h2 + bias.unsafe_load[width=64](f + j)
                    y.unsafe_store((r * wd + col) * f + j, lo * _silu_fast[64](hi))
        return
    for jb in range(tid, f // 64, HVX_WORKERS):
        var j = jb * 64
        for r in range(h):
            for col in range(wd):
                var alo = zero
                var ahi = zero
                for dy in range(k):
                    var rr = r + dy - p
                    if rr < 0 or rr >= h:
                        continue
                    for dx in range(k):
                        var cc = col + dx - p
                        if cc < 0 or cc >= wd:
                            continue
                        var src = x.unsafe_offset((rr * wd + cc) * c)
                        var tp = taps.unsafe_offset((dy * k + dx) * c)
                        alo += src.unsafe_load[width=64](j) * tp.unsafe_load[width=64](j)
                        ahi += src.unsafe_load[width=64](f + j) * tp.unsafe_load[width=64](f + j)
                var lo = alo + bias.unsafe_load[width=64](j)
                var hi = ahi + bias.unsafe_load[width=64](f + j)
                y.unsafe_store((r * wd + col) * f + j, lo * _silu_fast[64](hi))
