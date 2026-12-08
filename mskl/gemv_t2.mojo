"""Ternary (t2) GEMV: 2-bit slots + fp16 group scale, 32-row tiles (PrismML PQ2_0 weights).

A separate module on purpose: gemv_i8._gemv_tile is the hot path the int8 models execute, so a seventh format
there would change their emitted code. The generated REQUIRES_HADAMARD gates the call sites; for a model that
does not set it nothing here is emitted.

Layout, identical to maxmo/formats/t2.py (the contract this must match)::

    per 32 x 128 block:  8 vectors x 128 B of slots  +  1 vector x 64 B of fp16 scales
    lane r, vector v, byte j holds elements 16v + 4j + {0,1,2,3} of row r
    value = (code - 1) * d,  code = (byte >> 2s) & 3

Arithmetic, exactly maxmo/formats/t2.emu_gemv and the reference forward: the integer dot product of the codes
with the int8 activations per 32-element sub-block, scaled per sub-block."""

from qaic_std.target import npu_thread_idx
from std.math import iota
from std.memory import bitcast
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from model_gen import HVX_WORKERS
from formats import T2_BLOCK_BYTES, T2_BLOCK_ELEMS, T2_SCALE_BYTES, T2_SLOT_BYTES, T2_VECS
from tune import T2_GROUP, T2_PAIR, T2_PROBE, T2_SPLITPAIR
from prim_dma import DMA_SLOT, _dma_buf, _dma_start, _dma_start2, _dma_wait
from prim_hvx import _add_qf, _mul_qf, _qf_to_sf, _splat_f, _vrmpy_acc, _w_to_sf, _wvec


comptime I32x32 = SIMD[DType.int32, 32]


comptime BLOCK_ELEMS = T2_BLOCK_ELEMS   # elements per weight block (maxmo/formats)


comptime SUBS = BLOCK_ELEMS // 32 # 32-element activation sub-blocks per block


comptime VECS = T2_VECS # vectors per block (16 elements per lane per vector)


comptime SLOT_BYTES = T2_SLOT_BYTES        # 8 vectors x 128 B


comptime SCALE_BYTES = T2_SCALE_BYTES         # 32 rows x fp16


comptime BLOCK_BYTES = T2_BLOCK_BYTES   # = SLOT_BYTES + SCALE_BYTES; decode_contract asserts it


@inline(.always)
def _t2_tile_bytes(k: Int) -> Int:
    """Bytes of one 32-row tile of a K-wide ternary matrix."""
    return (k // BLOCK_ELEMS) * BLOCK_BYTES


comptime MASK2 = I32x32(0x03030303)


comptime MASK2_S1 = I32x32(0x0C0C0C0C)


comptime MASK2_S2 = I32x32(0x30303030)


comptime MASK2_S3 = I32x32(-1061109568)   # 0xC0C0C0C0


@inline(.always)
def _t2_contrib(
    tp: Pointer[UInt8, ImmUntrackedOrigin],
    codes: Pointer[Int32, ImmUntrackedOrigin],
    asc: Pointer[Float32, ImmUntrackedOrigin],
    s16: Pointer[Int32, ImmUntrackedOrigin],
    b: Int,
    sub: Int,
) -> I32x32:
    """One 32-element sub-block of group `b`: its integer dot, times the activation scale, as qf32.

    The 2-bit field s of every byte is isolated in place (`p & (3 << 2s)`), not shifted down, so the unsigned
    byte is `code * 4^s` and its vrmpy accumulator is exactly `4^s` times the true sum.  Four independent
    accumulators (one per field) break the vrmpy dependency chain, and one arithmetic shift per field at the end
    (exact: every term is a multiple of `4^s`) replaces the per-vrmpy vasr."""
    var a0 = I32x32(0)
    var a1 = I32x32(0)
    var a2 = I32x32(0)
    var a3 = I32x32(0)
    comptime for v in range(2):
        var vi = 2 * sub + v
        var p = _wvec(tp, b * SLOT_BYTES + vi * 128)
        var cbase = b * 32 + vi * 4          # int32 word holding four activation codes
        a0 = _vrmpy_acc(a0, p & MASK2, codes[unsafe_offset=cbase])
        a1 = _vrmpy_acc(a1, p & MASK2_S1, codes[unsafe_offset=cbase + 1])
        a2 = _vrmpy_acc(a2, p & MASK2_S2, codes[unsafe_offset=cbase + 2])
        a3 = _vrmpy_acc(a3, p & MASK2_S3, codes[unsafe_offset=cbase + 3])
    var acc = a0 + (a1 >> I32x32(2)) + (a2 >> I32x32(4)) + (a3 >> I32x32(6))
    var t = b * SUBS + sub
    acc -= I32x32(s16[unsafe_offset=2 * t] + s16[unsafe_offset=2 * t + 1])
    # Scale by the activation only; the group's weight scale is applied once per block by the caller.
    return _mul_qf(_w_to_sf(acc), _splat_f(asc[unsafe_offset=t]))


@inline(.always)
def _store_tile(y: Pointer[Float32, MutUntrackedOrigin], total: I32x32, t: Int, n: Int):
    var out = bitcast[DType.float32, 32](_qf_to_sf(total))
    var valid = n - t * 32
    if valid < 32:
        out = iota[DType.int32, 32]().lt(SIMD[DType.int32, 32](valid)).select(out, SIMD[DType.float32, 32](0))
    y.unsafe_store(t * 32, out)


@inline(.always)
def _t2_tile2(
    y: Pointer[Float32, MutUntrackedOrigin],
    tpa: Pointer[UInt8, ImmUntrackedOrigin],
    tpb: Pointer[UInt8, ImmUntrackedOrigin],
    codes: Pointer[Int32, ImmUntrackedOrigin],
    asc: Pointer[Float32, ImmUntrackedOrigin],
    s16: Pointer[Int32, ImmUntrackedOrigin],
    nb: Int,
    t: Int,
    t2: Int,
    n: Int,
):
    """Tiles t (tpa) and t2 (tpb) together: each activation word, the sub-block scale splat and the sum
    correction are loaded once and used for both tiles' accumulators."""
    var spa = tpa.unsafe_offset(nb * SLOT_BYTES)
    var spb = tpb.unsafe_offset(nb * SLOT_BYTES)
    var tota = I32x32(0)
    var totb = I32x32(0)
    for b in range(nb):
        var wsa = bitcast[DType.int32, 32](
            spa.unsafe_offset(b * SCALE_BYTES).unsafe_bitcast[Float16]()
              .unsafe_load[width=32, alignment=64](0).cast[DType.float32]())
        var wsb = bitcast[DType.int32, 32](
            spb.unsafe_offset(b * SCALE_BYTES).unsafe_bitcast[Float16]()
              .unsafe_load[width=32, alignment=64](0).cast[DType.float32]())
        var blka = I32x32(0)
        var blkb = I32x32(0)
        comptime for sub in range(SUBS):
            var ti = b * SUBS + sub
            var corr = I32x32(s16[unsafe_offset=2 * ti] + s16[unsafe_offset=2 * ti + 1])
            var ascv = _splat_f(asc[unsafe_offset=ti])
            var a0 = I32x32(0)
            var a1 = I32x32(0)
            var a2 = I32x32(0)
            var a3 = I32x32(0)
            var c0 = I32x32(0)
            var c1 = I32x32(0)
            var c2 = I32x32(0)
            var c3 = I32x32(0)
            comptime for v in range(2):
                var vi = 2 * sub + v
                var pa = _wvec(tpa, b * SLOT_BYTES + vi * 128)
                var pb = _wvec(tpb, b * SLOT_BYTES + vi * 128)
                var cbase = b * 32 + vi * 4
                var w0 = codes[unsafe_offset=cbase]
                var w1 = codes[unsafe_offset=cbase + 1]
                var w2 = codes[unsafe_offset=cbase + 2]
                var w3 = codes[unsafe_offset=cbase + 3]
                a0 = _vrmpy_acc(a0, pa & MASK2, w0)
                c0 = _vrmpy_acc(c0, pb & MASK2, w0)
                a1 = _vrmpy_acc(a1, pa & MASK2_S1, w1)
                c1 = _vrmpy_acc(c1, pb & MASK2_S1, w1)
                a2 = _vrmpy_acc(a2, pa & MASK2_S2, w2)
                c2 = _vrmpy_acc(c2, pb & MASK2_S2, w2)
                a3 = _vrmpy_acc(a3, pa & MASK2_S3, w3)
                c3 = _vrmpy_acc(c3, pb & MASK2_S3, w3)
            var acca = a0 + (a1 >> I32x32(2)) + (a2 >> I32x32(4)) + (a3 >> I32x32(6)) - corr
            var accb = c0 + (c1 >> I32x32(2)) + (c2 >> I32x32(4)) + (c3 >> I32x32(6)) - corr
            blka = _add_qf(blka, _mul_qf(_w_to_sf(acca), ascv))
            blkb = _add_qf(blkb, _mul_qf(_w_to_sf(accb), ascv))
        tota = _add_qf(tota, _mul_qf(_qf_to_sf(blka), wsa))
        totb = _add_qf(totb, _mul_qf(_qf_to_sf(blkb), wsb))
    _store_tile(y, tota, t, n)
    _store_tile(y, totb, t2, n)


@inline(.always)
def _t2_tile(
    y: Pointer[Float32, MutUntrackedOrigin],
    tp: Pointer[UInt8, ImmUntrackedOrigin],
    codes: Pointer[Int32, ImmUntrackedOrigin],
    asc: Pointer[Float32, ImmUntrackedOrigin],
    s16: Pointer[Int32, ImmUntrackedOrigin],
    nb: Int,
    t: Int,
    n: Int,
):
    """One 32-row tile (`nb` blocks) to y[t*32 : t*32+32]; rows past n store zero."""
    var sp = tp.unsafe_offset(nb * SLOT_BYTES)
    var total = I32x32(0)
    for b in range(nb):
        var wsc = bitcast[DType.int32, 32](
            sp.unsafe_offset(b * SCALE_BYTES).unsafe_bitcast[Float16]()
              .unsafe_load[width=32, alignment=64](0).cast[DType.float32]())
        # Sum the block's four sub-blocks in qf32, then apply the group's weight scale once (it is shared by all
        # four), instead of converting and multiplying the scale for every sub-block.
        var blk = _t2_contrib(tp, codes, asc, s16, b, 0)
        comptime for sub in range(1, SUBS):
            blk = _add_qf(blk, _t2_contrib(tp, codes, asc, s16, b, sub))
        total = _add_qf(total, _mul_qf(_qf_to_sf(blk), wsc))
    var out = bitcast[DType.float32, 32](_qf_to_sf(total))
    var valid = n - t * 32
    if valid < 32:
        out = iota[DType.int32, 32]().lt(SIMD[DType.int32, 32](valid)).select(out, SIMD[DType.float32, 32](0))
    y.unsafe_store(t * 32, out)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_gemv_t2(
    y: Pointer[Float32, MutUntrackedOrigin],
    act: Pointer[UInt8, ImmUntrackedOrigin],
    w: Pointer[UInt8, ImmUntrackedOrigin],
    k: Int,
    n: Int,
    primed: Int,
) abi("C"):
    """y[n] = W[n,k] @ x from t2 tiles.  `act` is the usual int8 packet
    (codes int8[K] | scale f32[K/32] | sum16 int32[K/16]).  `primed` != 0: maxmo_t2_prime already started this
    worker's first group into slot 0 (same group size), so the ring skips its cold start."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var nb = k // BLOCK_ELEMS
    var ntile = (n + 31) // 32
    var tb = nb * BLOCK_BYTES
    var codes = act.unsafe_bitcast[Int32]()
    var asc = act.unsafe_offset(k).unsafe_bitcast[Float32]()
    var s16 = act.unsafe_offset(k + 4 * (k // 32)).unsafe_bitcast[Int32]()

    comptime if T2_PROBE == 3:
        return
    comptime if T2_SPLITPAIR:
        if tb <= DMA_SLOT and 2 * tb > DMA_SLOT:
            # A tile fits a slot but two do not (the 9B ffn_down): pair this worker's consecutive tiles
            # (t, t + HVX_WORKERS), each in its own slot, with two slot-pairs alternating so the next pair streams
            # while this one is computed.  Slots (0,1) and (2,3).
            var m = 0
            if tid < ntile:
                m = (ntile - tid + HVX_WORKERS - 1) // HVX_WORKERS
            # Units of work: a primed first tile is a unit of one (it is already in flight in slot 0; starting a
            # second descriptor on top of it would put two in flight on this thread), then pairs; a trailing odd
            # tile is a unit of one.  Every dmstart below follows a dmwait.  Unit u uses slots (2*(u%2), 2*(u%2)+1).
            var single_first = primed != 0 and m > 0
            var nunits = 0
            if m > 0:
                nunits = (1 + (m) // 2) if single_first else (m + 1) // 2
                if single_first:
                    nunits = 1 + (m - 1 + 1) // 2
            for u in range(nunits):
                var s0 = 0
                var c = 1
                if single_first:
                    if u > 0:
                        s0 = 1 + 2 * (u - 1)
                        c = min(2, m - s0)
                else:
                    s0 = 2 * u
                    c = min(2, m - s0)
                var ta = tid + s0 * HVX_WORKERS
                var tbb = ta + HVX_WORKERS
                var set = u % 2
                if u == 0 and not single_first:
                    if c == 2:
                        _dma_start2(tid, 0, 1, w.unsafe_offset(ta * tb), w.unsafe_offset(tbb * tb), tb)
                    else:
                        _dma_start(tid, 0, w.unsafe_offset(ta * tb), tb)
                _ = _dma_wait()
                if u + 1 < nunits:
                    var n0 = s0 + c
                    var nc = min(2, m - n0)
                    var tn = tid + n0 * HVX_WORKERS
                    var s2 = 2 * (set ^ 1)
                    if nc == 2:
                        _dma_start2(tid, s2, s2 + 1, w.unsafe_offset(tn * tb), w.unsafe_offset((tn + HVX_WORKERS) * tb), tb)
                    else:
                        _dma_start(tid, s2, w.unsafe_offset(tn * tb), tb)
                var b0 = Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=Int(_dma_buf(tid, 2 * set)))
                comptime if T2_PROBE == 1:
                    y.unsafe_store(ta * 32, SIMD[DType.float32, 32](0))
                else:
                    if c == 2:
                        var b1 = Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=Int(_dma_buf(tid, 2 * set + 1)))
                        _t2_tile2(y, b0, b1, codes, asc, s16, nb, ta, tbb, n)
                    else:
                        _t2_tile(y, b0, codes, asc, s16, nb, ta, n)
            return
    if tb <= DMA_SLOT:
        # DDR -> VTCM ring: each worker owns whole groups of tiles (one descriptor per group), the next
        # group streaming into the other slot while this one is computed.
        var group = max(1, min(T2_GROUP, DMA_SLOT // tb))
        var ngroups = (ntile + group - 1) // group
        var buf = 0
        var gi = tid
        var started = primed != 0
        while gi < ngroups:
            var t0 = gi * group
            var cnt = min(group, ntile - t0)
            comptime if T2_PROBE == 2:
                if not started:
                    _dma_start(tid, buf, w.unsafe_offset(t0 * tb), cnt * tb)
                    _ = _dma_wait()
                var pbase = Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=Int(_dma_buf(tid, 0)))
                for j in range(cnt):
                    _t2_tile(y, pbase.unsafe_offset(j * tb), codes, asc, s16, nb, t0 + j, n)
                started = True
                gi += HVX_WORKERS
                continue
            if not started:
                _dma_start(tid, buf, w.unsafe_offset(t0 * tb), cnt * tb)
            _ = _dma_wait()
            var gn = gi + HVX_WORKERS
            if gn < ngroups:
                _dma_start(tid, buf ^ 1, w.unsafe_offset(gn * group * tb), min(group, ntile - gn * group) * tb)
            var base = Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=Int(_dma_buf(tid, buf)))
            comptime if T2_PROBE == 1:
                y.unsafe_store(t0 * 32, SIMD[DType.float32, 32](0))
            else:
                var j = 0
                comptime if T2_PAIR:
                    while j + 1 < cnt:
                        _t2_tile2(y, base.unsafe_offset(j * tb), base.unsafe_offset((j + 1) * tb),
                                  codes, asc, s16, nb, t0 + j, t0 + j + 1, n)
                        j += 2
                while j < cnt:
                    _t2_tile(y, base.unsafe_offset(j * tb), codes, asc, s16, nb, t0 + j, n)
                    j += 1
            buf ^= 1
            started = True
            gi += HVX_WORKERS
    else:
        for t in range(tid, ntile, HVX_WORKERS):
            _t2_tile(y, w.unsafe_offset(t * tb), codes, asc, s16, nb, t, n)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_t2_prime(
    w: Pointer[UInt8, ImmUntrackedOrigin],
    k: Int,
    n: Int,
) abi("C"):
    """Start this worker's first DMA group of the t2 GEMV (w, k, n) into slot 0; pair with primed=1.  Returns
    having started nothing when the GEMV would not use the ring (tile larger than a slot) or the worker has no group."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var tb = (k // BLOCK_ELEMS) * BLOCK_BYTES
    if tb > DMA_SLOT:
        return
    var group = max(1, min(T2_GROUP, DMA_SLOT // tb))
    var ntile = (n + 31) // 32
    var ngroups = (ntile + group - 1) // group
    if tid < ngroups:
        _dma_start(tid, 0, w.unsafe_offset(tid * group * tb), min(group, ntile - tid * group) * tb)
