"""NVFP4 GEMV: E2M1 4-bit codes through a 16-entry LUT with two f16 scales per 32-K half.

Layout, identical to ``hexmo/formats/nvfp4.py`` (the contract this must match)::

    per 32 x 64 block: two 32-K halves; each half is 4 x 128 B nibble vectors + 2 x 64 B f16 scale planes
    data vector v, lane r, byte j: low nibble = K 4v + j, high nibble = K 16 + 4v + j (within the half)
    scale plane s (0/1): f16[32] for K 16s .. 16s + 15, already folded with the per-tensor ``.scale``

Arithmetic: ``kvalues_fp4`` doubles the E2M1 values, so the code table is {0,1,2,3,4,6,8,12} with the sign in
code bit 3.  ``vrmpybus`` needs unsigned weight bytes, so the LUT stores ``value + 16`` and the kernel removes
``16 * sum(act)`` per 16-value group from the activation packet's ``sum16`` plane.  The integer dot is then scaled
by the sub-block's f16 weight scale and the 32-value activation scale, the same factors
``hexmo/formats/nvfp4.tiles_to_matrix`` applies per element.
"""

from qaic_std.target import npu_thread_idx
from std.math import iota
from std.memory import bitcast
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from std.sys.intrinsics import llvm_intrinsic
from model_gen import FMT_NVFP4_BYTES, FMT_NVFP4_ELEMS, HVX_WORKERS
from prim_assert import device_assert
from prim_dma import DMA_SLOT, _dma_buf, _dma_start, _dma_wait
from prim_hvx import _add_qf, _mul_qf, _qf_to_sf, _splat_f, _vrmpy_acc, _w_to_sf, _wvec


comptime I32x32 = SIMD[DType.int32, 32]


comptime BLOCK_ELEMS = FMT_NVFP4_ELEMS       # 64 K values per packed block


comptime BLOCK_BYTES = FMT_NVFP4_BYTES       # 1280 B per 32 x 64 tile


comptime HALF_ELEMS = BLOCK_ELEMS // 2       # the q4_0-shaped 32-K half


comptime HALF_BYTES = BLOCK_BYTES // 2       # data + two scale planes


comptime DATA_BYTES = 4 * 128                # four q4_0 nibble vectors


comptime SCALE_OFF = DATA_BYTES              # two f16 planes, 32 rows each


comptime SUB_SCALE_BYTES = 64


comptime BIAS = 16                           # stored code = kvalue + 16, unsigned for vrmpybus


comptime MASK_LO = I32x32(0x0F0F0F0F)


# E2M1 magnitudes, doubled (the GGUF kvalues_fp4 table).  Codes 8..15 are the negatives of 0..7.
comptime NVFP4_MAG = (0, 1, 2, 3, 4, 6, 8, 12)


def _nvfp4_lut() -> SIMD[DType.uint8, 128]:
    """The vlut32 table: entry c at byte 2c, holding ``KVALUES[c] + 16``.

    In 128-byte mode a vlut32 pass with Rt=0 reads byte ``2c`` for an input byte ``c`` (the same layout
    ``ggml``'s MXFP4 Hexagon kernel builds), so the 16 entries occupy the even bytes of the first 32-byte group.
    """
    var v = SIMD[DType.uint8, 64](0)
    comptime for c in range(8):
        v[c] = UInt8(BIAS + NVFP4_MAG[c])
        v[8 + c] = UInt8(BIAS - NVFP4_MAG[c])
    return v.interleave(SIMD[DType.uint8, 64](0))


comptime NVFP4_LUT = _nvfp4_lut()


@inline(.always)
def _vlut32(idx: I32x32) -> I32x32:
    """Map every nibble in `idx` (0..15) to its biased value byte; Rt=0 matches all of them."""
    return llvm_intrinsic["llvm.hexagon.V6.vlutvvb.128B", I32x32, has_side_effect=False](
        idx, bitcast[DType.int32, 32](NVFP4_LUT), Int32(0))


@inline(.always)
def _nvfp4_tile(
    y: Pointer[Float32, MutUntrackedOrigin],
    tp: Pointer[UInt8, ImmUntrackedOrigin],
    codes: Pointer[Int32, ImmUntrackedOrigin],
    asc: Pointer[Float32, ImmUntrackedOrigin],
    s16: Pointer[Int32, ImmUntrackedOrigin],
    nb: Int,
    t: Int,
    n: Int,
):
    """One 32-row tile (`nb` 64-K blocks) to y[t*32 : t*32+32]; rows past n store zero."""
    var total = I32x32(0)
    for b in range(nb):
        var data = tp.unsafe_offset(b * BLOCK_BYTES)
        comptime for half in range(2):
            var hp = data.unsafe_offset(half * HALF_BYTES)
            var word = b * (BLOCK_ELEMS // 4) + half * (HALF_ELEMS // 4)
            var grp = b * (BLOCK_ELEMS // 16) + half * (HALF_ELEMS // 16)
            var lo = I32x32(0)
            var hi = I32x32(0)
            comptime for v in range(4):
                var p = _wvec(hp, v * 128)
                lo = _vrmpy_acc(lo, _vlut32(p & MASK_LO), codes[unsafe_offset=word + v])
                hi = _vrmpy_acc(hi, _vlut32((p >> I32x32(4)) & MASK_LO), codes[unsafe_offset=word + 4 + v])
            lo -= I32x32(s16[unsafe_offset=grp] * Int32(BIAS))
            hi -= I32x32(s16[unsafe_offset=grp + 1] * Int32(BIAS))
            var asf = bitcast[DType.float32, 32](_splat_f(asc[unsafe_offset=b * (BLOCK_ELEMS // 32) + half]))
            var wlo = bitcast[DType.float32, 32](
                hp.unsafe_offset(SCALE_OFF).unsafe_bitcast[Float16]()
                  .unsafe_load[width=32, alignment=64](0).cast[DType.float32]())
            var whi = bitcast[DType.float32, 32](
                hp.unsafe_offset(SCALE_OFF + SUB_SCALE_BYTES).unsafe_bitcast[Float16]()
                  .unsafe_load[width=32, alignment=64](0).cast[DType.float32]())
            total = _add_qf(total, _mul_qf(_w_to_sf(lo), bitcast[DType.int32, 32](wlo * asf)))
            total = _add_qf(total, _mul_qf(_w_to_sf(hi), bitcast[DType.int32, 32](whi * asf)))
    var out = bitcast[DType.float32, 32](_qf_to_sf(total))
    # A qf32 zero converts to a denormal; a padded row (code 0, scale 0) must be exactly zero.
    out = total.eq(I32x32(0)).select(SIMD[DType.float32, 32](0), out)
    var valid = n - t * 32
    if valid < 32:
        out = iota[DType.int32, 32]().lt(SIMD[DType.int32, 32](valid)).select(out, SIMD[DType.float32, 32](0))
    y.unsafe_store(t * 32, out)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_gemv_nvfp4(
    y: Pointer[Float32, MutUntrackedOrigin],
    act: Pointer[UInt8, ImmUntrackedOrigin],
    w: Pointer[UInt8, ImmUntrackedOrigin],
    k: Int,
    n: Int,
    primed: Int,
) abi("C"):
    """y[n] = W[n,k] @ x from NVFP4 tiles.  `act` is the usual int8 packet
    (codes int8[K] | scale f32[K/32] | sum16 int32[K/16]).

    `primed` != 0 means a caller already started this worker's first DMA group in slot 0; the direct path
    (a tile larger than a slot, e.g. the 9B's K=12288 ffn_down) ignores it.
    """
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var nb = k // BLOCK_ELEMS
    var ntile = (n + 31) // 32
    var tb = nb * BLOCK_BYTES
    var codes = act.unsafe_bitcast[Int32]()
    var asc = act.unsafe_offset(k).unsafe_bitcast[Float32]()
    var s16 = act.unsafe_offset(k + 4 * (k // 32)).unsafe_bitcast[Int32]()
    device_assert(k > 0 and k % BLOCK_ELEMS == 0, "nvfp4 gemv: k must be a positive multiple of 64")
    device_assert(n > 0, "nvfp4 gemv: n must be positive")
    device_assert(tb > 0, "nvfp4 gemv: empty weight tile")
    if tb <= DMA_SLOT:
        # Each worker owns whole contiguous groups of tiles; one descriptor per group, the next group streaming
        # into the other slot while this one is computed.
        var group = max(1, DMA_SLOT // tb)
        var ngroups = (ntile + group - 1) // group
        var buf = 0
        var started = primed != 0
        var gi = tid
        while gi < ngroups:
            var t0 = gi * group
            var cnt = min(group, ntile - t0)
            if not started:
                _dma_start(tid, buf, w.unsafe_offset(t0 * tb), cnt * tb)
            _ = _dma_wait()
            var gn = gi + HVX_WORKERS
            if gn < ngroups:
                _dma_start(tid, buf ^ 1, w.unsafe_offset(gn * group * tb),
                           min(group, ntile - gn * group) * tb)
            var base = Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=Int(_dma_buf(tid, buf)))
            for j in range(cnt):
                _nvfp4_tile(y, base.unsafe_offset(j * tb), codes, asc, s16, nb, t0 + j, n)
            buf ^= 1
            started = True
            gi += HVX_WORKERS
    else:
        # The tile exceeds the largest VTCM slot (the 9B's 240 KiB ffn_down): read it from DDR directly.
        for t in range(tid, ntile, HVX_WORKERS):
            _nvfp4_tile(y, w.unsafe_offset(t * tb), codes, asc, s16, nb, t, n)
