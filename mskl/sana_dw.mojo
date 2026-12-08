"""Depthwise 3x3/5x5 for the Sana VAE's (h, w, c) tensors.

The VAE host path used to build the padded tensor and run nine (or twenty-five)
broadcast multiply-add passes per call. This kernel keeps one 64-channel block
in registers while it walks the grid.

`_dw_band` stages an output row's whole k-row window and that block's k*k taps
into the worker's own VTCM region before computing the row, so every load in the
inner loop is a VTCM access at a 64-float stride instead of a `c * 4` byte DDR
stride. That took k=5 from 3.36 to 5.20 GMAC/s; the staged row also carries the
k//2-column zero margin, so with `k` fixed at compile time the inner loop has no
bounds test at all and one accumulator per tap row (k chains of k instead of one
chain of k*k).
"""

from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin

from model_gen import HVX_WORKERS
from prim_assert import device_assert
from qaic_std.target import npu_thread_idx


def _dw_pixel(
    y: Pointer[Float32, MutUntrackedOrigin],
    x: Pointer[Float32, ImmUntrackedOrigin],
    taps: Pointer[Float32, ImmUntrackedOrigin],
    h: Int,
    wd: Int,
    c: Int,
    j: Int,
    r: Int,
    col: Int,
    k: Int,
):
    """One output pixel of one channel block, zero-padded (the generic path)."""
    var p = k // 2
    var acc = SIMD[DType.float32, 64](0)
    for dy in range(k):
        var rr = r + dy - p
        if rr < 0 or rr >= h:
            continue
        for dx in range(k):
            var cc = col + dx - p
            if cc < 0 or cc >= wd:
                continue
            acc += x.unsafe_load[width=64]((rr * wd + cc) * c + j) * \
                taps.unsafe_load[width=64](((dy * k + dx) * c) + j)
    y.unsafe_store((r * wd + col) * c + j, acc)


@inline(.always)
def _band_row(
    row: Pointer[Float32, MutUntrackedOrigin],
    src: Pointer[Float32, ImmUntrackedOrigin],
    zero: SIMD[DType.float32, 64],
    p: Int,
    wd: Int,
    c: Int,
):
    """One staged source row: k//2 zero columns, the wd pixels, k//2 zero columns."""
    for q in range(p):
        row.unsafe_store(q * 64, zero)
    for sc in range(wd):
        row.unsafe_store((p + sc) * 64, src.unsafe_load[width=64](sc * c))
    for q in range(p):
        row.unsafe_store((p + wd + q) * 64, zero)


@inline(.always)
def _dw_band_k[k: Int](
    y: Pointer[Float32, MutUntrackedOrigin],
    x: Pointer[Float32, ImmUntrackedOrigin],
    taps: Pointer[Float32, ImmUntrackedOrigin],
    vt: Pointer[Float32, MutUntrackedOrigin],
    vtt: Pointer[Float32, MutUntrackedOrigin],
    h: Int,
    wd: Int,
    c: Int,
    tid: Int,
):
    """The banded depthwise with k fixed: no bounds test in the inner loop, k accumulator chains."""
    comptime P = k // 2
    var sw = wd + 2 * P
    var row_f = sw * 64
    var zero = SIMD[DType.float32, 64](0)
    for jb in range(tid, c // 64, HVX_WORKERS):
        var j = jb * 64
        comptime for t in range(k * k):
            vtt.unsafe_store(t * 64, taps.unsafe_load[width=64](t * c + j))
        for r in range(h):
            var row = vt
            comptime for dy in range(k):
                var rr = r + dy - P
                if rr < 0 or rr >= h:
                    for q in range(sw):
                        row.unsafe_store(q * 64, zero)
                else:
                    _band_row(row, x.unsafe_offset((rr * wd) * c + j), zero, P, wd, c)
                row = row.unsafe_offset(row_f)
            for col in range(wd):
                var acc0 = zero
                var acc1 = zero
                var acc2 = zero
                var acc3 = zero
                var acc4 = zero
                comptime for dy in range(k):
                    comptime for dx in range(k):
                        var v = vt.unsafe_load[width=64](dy * row_f + (col + dx) * 64)
                        var t = vtt.unsafe_load[width=64]((dy * k + dx) * 64)
                        comptime if dy == 0:
                            acc0 += v * t
                        elif dy == 1:
                            acc1 += v * t
                        elif dy == 2:
                            acc2 += v * t
                        elif dy == 3:
                            acc3 += v * t
                        else:
                            acc4 += v * t
                comptime if k == 3:
                    y.unsafe_store((r * wd + col) * c + j, acc0 + acc1 + acc2)
                else:
                    y.unsafe_store((r * wd + col) * c + j, acc0 + acc1 + acc2 + acc3 + acc4)


def _dw_band_fits(wd: Int, k: Int, halves: Int) -> Int:
    """Floats per worker: k staged rows of (wd + k - 1) pixels and k*k taps, `halves` channel blocks each."""
    return ((wd + 2 * (k // 2)) * 64 * k + k * k * 64) * halves


def maxmo_sana_dw(
    y: Pointer[Float32, MutUntrackedOrigin],
    x: Pointer[Float32, ImmUntrackedOrigin],
    taps: Pointer[Float32, ImmUntrackedOrigin],
    vtcm: Pointer[UInt8, MutUntrackedOrigin],
    vtcm_bytes: Int,
    h: Int,
    wd: Int,
    c: Int,
    k: Int,
):
    """y[h][wd][c] = depthwise(x, taps), taps in [k*k][c] order."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    device_assert(c % 64 == 0, "sana_dw: channels must be a multiple of 64")
    var per = _dw_band_fits(wd, k, 1)
    if (k == 3 or k == 5) and c % 64 == 0 and per * HVX_WORKERS * 4 <= vtcm_bytes:
        var vt = vtcm.unsafe_bitcast[Float32]().unsafe_offset(tid * per)
        var vtt = vt.unsafe_offset((wd + 2 * (k // 2)) * 64 * k)
        if k == 3:
            _dw_band_k[3](y, x, taps, vt, vtt, h, wd, c, tid)
        else:
            _dw_band_k[5](y, x, taps, vt, vtt, h, wd, c, tid)
        return
    for jb in range(tid, c // 64, HVX_WORKERS):
        var j = jb * 64
        for r in range(h):
            for col in range(wd):
                _dw_pixel(y, x, taps, h, wd, c, j, r, col, k)
