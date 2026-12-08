    """Fused 3x3 conv projection: the stable HMX projection with a conv3 activation pack.

The host sends an unpadded strip of the image (rows + 2 rows, or fewer at the
image edges) and this module builds each pixel's 9c K values from the 3x3
neighbors with the halo clamped to the border, instead of reading a host im2col
matrix or a host-padded tensor. The projection pipeline, dequant, staging and
unpack are the stable `gemm_hmx_proj` helpers, imported unchanged.
"""

from std.ffi import external_call
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from qaic_std.target import npu_thread_idx

from model_gen import (FMT_T2_ELEMS, HMX_THREADS, HVX_WORKERS, KIND_F16, KIND_F32, KIND_Q4_0, KIND_Q4_1,
                       KIND_Q5_K, KIND_Q6C, KIND_Q6_K, KIND_Q8_0, KIND_T2, THREADS)
from prim_hmx import (HMX_TILE, HMX_TILE_BYTES, HMX_TILE_ELEMS, hmx_gemm_tiles, hmx_gemm_tiles_t,
                      hmx_rows_from_f32)
from prim_assert import device_assert
from prim_dma import DMA_SLOT, _dma_wait
from prim_hvx import _l2fetch_rows
from tune import PF_FINE_DEQ, PF_N_TILES, PF_PROJ_PF, PF_T2_STAGE_K, PF_W_DMA
from gemm_hmx_proj import (ABI_REQUESTED, _bar, _dequant_group, _prefetch_group, _stage, _stage_t2_k,
                           _tile_bytes, _unpack_group)

comptime HMX_TID = THREADS - 1


@inline(.always)
def _pack_act_conv3(
    dst: Pointer[Float16, MutUntrackedOrigin],
    x: Pointer[Float32, ImmUntrackedOrigin],
    m: Int,
    start: Int,
    wd: Int,
    h: Int,
    row: Int,
    c: Int,
    tid: Int,
):
    """An unpadded (rows + 2) x wd x c strip -> K=9c activation tiles.

    Pixel p = start + r maps to output (p // wd, p % wd); its 9c K values are
    the 3x3 neighbors' c channels, tap-major (dy, dx, cin), matching the
    packer's conv3x3 roll. `x` holds image rows [row - 1, row + rows + 1) with no
    horizontal padding, so the halo is resolved here: an out-of-range tap
    contributes zeros (Conv2d's zero padding), exactly what the host used to
    materialise as an 8 GB padded copy per image. The two-row packing is the
    stable projection's.
    """
    var kt = (9 * c) // HMX_TILE
    var taps = c // HMX_TILE
    var npairs = m // 2
    var rp0 = (npairs * tid) // HVX_WORKERS
    var rp1 = (npairs * (tid + 1)) // HVX_WORKERS
    var last_row = h - 1
    var last_col = wd - 1
    var first = max(row - 1, 0)
    var zero = SIMD[DType.float32, 32](0)
    var half = HMX_TILE // 2
    for rp in range(rp0, rp1):
        var r = 2 * rp
        var p0 = start + r
        var p1 = p0 + 1
        var row0 = p0 // wd
        var col0 = p0 - row0 * wd
        var row1 = p1 // wd
        var col1 = p1 - row1 * wd
        # the tile row and the row-pair slot depend only on rp
        var base = (r // HMX_TILE) * kt * HMX_TILE_ELEMS + (rp % half) * 64
        for tap in range(9):
            var dy = tap // 3
            var dx = tap - 3 * dy
            # resolve the tap once; its c/32 K blocks reuse the offset and the mask.
            # The pixel's image row is row + row0; the tap's is one above it, and
            # the buffer starts at image row `first`.
            var gr0 = row + row0 + dy - 1
            var gr1 = row + row1 + dy - 1
            var gc0 = col0 + dx - 1
            var gc1 = col1 + dx - 1
            var ok0 = gr0 >= 0 and gr0 < h and gc0 >= 0 and gc0 < wd
            var ok1 = gr1 >= 0 and gr1 < h and gc1 >= 0 and gc1 < wd
            var b0 = (min(max(gr0, 0), last_row) - first) * wd + min(max(gc0, 0), last_col)
            var b1 = (min(max(gr1, 0), last_row) - first) * wd + min(max(gc1, 0), last_col)
            b0 *= c
            b1 *= c
            var tb = base + tap * taps * HMX_TILE_ELEMS
            # The border test is per tap, not per K block: hoist it so the
            # interior path (every pixel but the image edge) runs the K loop
            # without a branch, two blocks per iteration.
            if ok0 and ok1:
                var cb = 0
                while cb + 1 < taps:
                    var lo = x.unsafe_load[width=64](b0 + cb * HMX_TILE)
                    var hi = x.unsafe_load[width=64](b1 + cb * HMX_TILE)
                    dst.unsafe_offset(tb + cb * HMX_TILE_ELEMS).unsafe_store(
                        hmx_rows_from_f32(lo.slice[32, offset=0](), hi.slice[32, offset=0]())
                    )
                    dst.unsafe_offset(tb + (cb + 1) * HMX_TILE_ELEMS).unsafe_store(
                        hmx_rows_from_f32(lo.slice[32, offset=32](), hi.slice[32, offset=32]())
                    )
                    cb += 2
                if cb < taps:
                    dst.unsafe_offset(tb + cb * HMX_TILE_ELEMS).unsafe_store(
                        hmx_rows_from_f32(
                            x.unsafe_load[width=32](b0 + cb * HMX_TILE),
                            x.unsafe_load[width=32](b1 + cb * HMX_TILE),
                        )
                    )
            elif ok0:
                for cb in range(taps):
                    dst.unsafe_offset(tb + cb * HMX_TILE_ELEMS).unsafe_store(
                        hmx_rows_from_f32(x.unsafe_load[width=32](b0 + cb * HMX_TILE), zero)
                    )
            elif ok1:
                for cb in range(taps):
                    dst.unsafe_offset(tb + cb * HMX_TILE_ELEMS).unsafe_store(
                        hmx_rows_from_f32(zero, x.unsafe_load[width=32](b1 + cb * HMX_TILE))
                    )
            else:
                for cb in range(taps):
                    dst.unsafe_offset(tb + cb * HMX_TILE_ELEMS).unsafe_store(
                        hmx_rows_from_f32(zero, zero)
                    )


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_hmx_proj_conv3(
    y: Pointer[Float32, MutUntrackedOrigin],
    x: Pointer[Float32, ImmUntrackedOrigin],
    w: Pointer[UInt8, ImmUntrackedOrigin],
    vtcm: Pointer[UInt8, MutUntrackedOrigin],
    vtcm_bytes: Int,
    m: Int,
    n: Int,
    k: Int,
    ldx: Int,
    ldy: Int,
    accumulate: Int,
    kind: Int,
    start: Int,
    wd: Int,
    c: Int,
    h: Int,
    row: Int,
    times: Pointer[UInt64, MutUntrackedOrigin],
) abi("C"):
    """y[m][n] (+)= x[m][k] @ W^T for W[n][k] (KIND_Q4_0 / Q4_1 / Q8_0 / Q5_K) in the decode tile layout; m, k
    multiples of 32, n a multiple of 32 (a narrower matrix is padded to 32 rows by the packer: pass n rounded up
    and an output row stride that holds it). `accumulate` bit 0: add to y; bit 1: the VTCM already holds x's
    activation tiles from the previous call (same x, m, k; nothing wrote the VTCM's first tiles since), or
    from maxmo_hmx_pack_swiglu; bit 3: the output goes as fp16 activation tiles [m/32][n/32] to the VTCM at y
    (outside this call's region); bit 4: those resident tiles g become silu(g) * (x @ W^T) (PF_PROJ_PF only);
    bit 6: force direct weight loads instead of the DMA stage (a device-written weight buffer is not coherent
    with the DMA engine).

    Pipeline over groups of `g` output-row tiles, one barrier per step: HVX dequantizes group s and unpacks
    group s - 2 while HMX multiplies group s - 1, so the three never touch the same buffer. `g` is the largest
    group (<= PF_N_TILES) whose double-buffered weight and output tiles fit the VTCM after the activation.
    `times` gets qtimer ticks: [0] activation pack, [1] pipeline (worker 0), [2] worker 0's dequant + unpack
    work inside the pipeline, [3] the HMX worker's fire time inside it, [4] / [5] worker 0's DMA wait / dequant."""
    comptime if HMX_THREADS == 0:
        return
    comptime assert ABI_REQUESTED == "4", "MSKL_KERNEL_ABI mismatch: this kernel tree implements ABI 4"
    comptime assert KIND_F16 != KIND_Q4_0 and KIND_F16 != KIND_Q4_1 and KIND_F16 != KIND_Q8_0 and KIND_F16 != KIND_Q5_K and KIND_F16 != KIND_Q6_K and KIND_F16 != KIND_Q6C and KIND_F16 != KIND_T2, "KIND_F16 must not alias a block format"
    comptime assert KIND_F32 != KIND_Q4_0 and KIND_F32 != KIND_Q4_1 and KIND_F32 != KIND_Q8_0 and KIND_F32 != KIND_Q5_K and KIND_F32 != KIND_Q6_K and KIND_F32 != KIND_Q6C and KIND_F32 != KIND_T2, "KIND_F32 must not alias a block format"
    device_assert(kind == KIND_Q4_0 or kind == KIND_Q4_1 or kind == KIND_Q8_0 or kind == KIND_Q5_K
                  or kind == KIND_T2 or kind == KIND_F32 or kind == KIND_F16,
                  "maxmo_hmx_proj_conv3: unknown weight kind")
    var tid = Int(npu_thread_idx())
    var t0 = external_call["maxmo_qtimer", UInt64]()
    var mt = m // HMX_TILE
    var kt = k // HMX_TILE
    var n_tiles = n // HMX_TILE
    var act = vtcm.unsafe_bitcast[Float16]()
    var act_bytes = mt * kt * HMX_TILE_BYTES
    # HMX operand tiles must sit on 2048-byte boundaries, so the 256-byte scale table takes a whole tile slot.
    var scales = vtcm.unsafe_offset(act_bytes)
    var free = vtcm_bytes - act_bytes - HMX_TILE_BYTES
    var tbytes = _tile_bytes(kind, k)                    # raw bytes of one output-row tile
    # A tile larger than a DMA slot, or an F32 alpha/beta tile, is read from DDR directly; never stage it.
    var w_dma = (tbytes <= DMA_SLOT) and PF_W_DMA and kind != KIND_F32
    if accumulate & 64 != 0:
        w_dma = False
    # f32's block transpose needs 1024 fp32 of per-worker scratch (a stack array overran the thread stack at
    # K >= 1536 when the block was inlined into the dequant loop).
    var scratch_bytes = HVX_WORKERS * HMX_TILE_ELEMS * 4 if kind == KIND_F32 else 0
    free -= scratch_bytes
    var f32_scratch = vtcm.unsafe_bitcast[Float32]()
    if kind == KIND_F32:
        f32_scratch = vtcm.unsafe_offset(vtcm_bytes - scratch_bytes + tid * HMX_TILE_ELEMS * 4).unsafe_bitcast[
            Float32]()
    var per_tile = 2 * (kt + mt) * HMX_TILE_BYTES        # weight + output tiles, double-buffered
    comptime if PF_W_DMA:
        if w_dma:
            per_tile += 2 * tbytes                        # + the raw tiles, double-buffered
    var g = min(PF_N_TILES, n_tiles, free // per_tile)
    if g < 1:
        return                                           # the runtime refuses shapes that cannot fit
    var wbuf = scales.unsafe_offset(HMX_TILE_BYTES).unsafe_bitcast[Float16]()
    var obuf = wbuf.unsafe_offset(2 * g * kt * HMX_TILE_ELEMS)
    var wstride = g * kt * HMX_TILE_ELEMS
    var ostride = mt * g * HMX_TILE_ELEMS
    var rawbuf = obuf.unsafe_bitcast[UInt8]().unsafe_offset(2 * ostride * 2)
    var rstride = g * tbytes
    if tid < HVX_WORKERS:
        if accumulate & 2 == 0:
            _pack_act_conv3(act, x, m, start, wd, h, row, c, tid)
        if tid == 0:
            scales.unsafe_bitcast[UInt32]().unsafe_store(SIMD[DType.uint32, 32](0x3C00))
            scales.unsafe_bitcast[UInt32]().unsafe_offset(32).unsafe_store(SIMD[DType.uint32, 32](0))
    _bar()
    var t1 = external_call["maxmo_qtimer", UInt64]()
    var groups = (n_tiles + g - 1) // g
    # a group narrower than the worker team: split its dequant by blocks.  With PF_T2_STAGE_K each worker stages
    # its own contiguous quarter of the tile's data and scales with one linked DMA chain, so the cross-worker
    # publish barrier is unnecessary; otherwise every worker's staged copy must be published before the split.
    var fine = w_dma and PF_FINE_DEQ and g < HVX_WORKERS
    var fine_k = False
    comptime if PF_T2_STAGE_K:
        fine_k = fine and g == 1 and kind == KIND_T2 and ((k // FMT_T2_ELEMS) % HVX_WORKERS == 0)
    if tid < HVX_WORKERS:
        comptime if PF_W_DMA:
            if w_dma:
                if fine_k:
                    _stage_t2_k(UInt32(Int(rawbuf)), UInt32(Int(w)), 0, 0, rstride, tbytes, k, tid)
                else:
                    _stage(UInt32(Int(rawbuf)), UInt32(Int(w)), 0, min(g, n_tiles), tbytes, tid)
            else:
                _prefetch_group(w, 0, min(g, n_tiles), k, kind, tid)
        else:
            _prefetch_group(w, 0, min(g, n_tiles), k, kind, tid)
    var busy = UInt64(0)
    var t_wait = UInt64(0)
    var t_deq = UInt64(0)
    for s in range(groups + 2):
        var b0 = external_call["maxmo_qtimer", UInt64]()
        if tid < HVX_WORKERS:
            comptime if PF_W_DMA:
                if w_dma and s < groups:
                    _ = _dma_wait()                       # this worker's share of group s has landed
        if fine and not fine_k:
            _bar()
        if tid < HVX_WORKERS:
            comptime if PF_W_DMA:
                if w_dma:
                    if s + 1 < groups:
                        if fine_k:
                            _stage_t2_k(UInt32(Int(rawbuf)), UInt32(Int(w)), (s + 1) * g, (s + 1) % 2,
                                        rstride, tbytes, k, tid)
                        else:
                            _stage(UInt32(Int(rawbuf.unsafe_offset(((s + 1) % 2) * rstride))), UInt32(Int(w)),
                                   (s + 1) * g, min(g, n_tiles - (s + 1) * g), tbytes, tid)
                else:
                    if s + 1 < groups:
                        _prefetch_group(w, (s + 1) * g, min(g, n_tiles - (s + 1) * g), k, kind, tid)
            else:
                if s + 1 < groups:
                    _prefetch_group(w, (s + 1) * g, min(g, n_tiles - (s + 1) * g), k, kind, tid)
            comptime if PF_PROJ_PF:
                # L2 hint for the output block group s - 1 writes at step s + 1 (stores and the accumulate's
                # loads would otherwise each wait on DDR); this worker's quarter of the rows
                if s >= 1 and s <= groups:
                    var f = s - 1
                    var r0 = 2 * (((m // 2) * tid) // HVX_WORKERS)
                    var r1 = 2 * (((m // 2) * (tid + 1)) // HVX_WORKERS)
                    if r1 > r0 and accumulate & 24 == 0:
                        _l2fetch_rows(y.unsafe_offset(r0 * ldy + f * g * HMX_TILE).unsafe_bitcast[UInt8](),
                                      min(g, n_tiles - f * g) * HMX_TILE * 4, ldy * 4, r1 - r0)
            var b1 = external_call["maxmo_qtimer", UInt64]()
            t_wait += b1 - b0
            if s < groups:
                var wb = wbuf.unsafe_offset((s % 2) * wstride)
                var rb = rawbuf.unsafe_offset((s % 2) * rstride).unsafe_bitcast[UInt8]()
                comptime if PF_W_DMA:
                    if w_dma:
                        if fine_k:
                            _dequant_group(wb, rb, 0, 1, k, kind, tid, fine, True, f32_scratch, 1)
                        else:
                            _dequant_group(wb, rb, 0, min(g, n_tiles - s * g), k, kind, tid, fine, True,
                                           f32_scratch, 0)
                    else:
                        _dequant_group(wb, w, s * g, min(g, n_tiles - s * g), k, kind, tid, False, False,
                                       f32_scratch, 0)
                else:
                    _dequant_group(wb, w, s * g, min(g, n_tiles - s * g), k, kind, tid, fine, False, f32_scratch, 0)
            t_deq += external_call["maxmo_qtimer", UInt64]() - b1
            # A resident fp16 output (mode 2) is stored by the HMX thread, so this worker enqueues no unpack.
            if s >= 2 and not (accumulate & 8 != 0 and accumulate & 16 == 0 and PF_PROJ_PF):
                var u = s - 2
                var mode = 3 if accumulate & 16 != 0 else (2 if accumulate & 8 != 0 else accumulate & 1)
                _unpack_group(y, obuf.unsafe_offset((u % 2) * ostride), u * g, min(g, n_tiles - u * g), m,
                              n_tiles if mode >= 2 else ldy, mode, tid)
        elif tid == HMX_TID and s >= 1 and s <= groups:
            var f = s - 1
            comptime if PF_PROJ_PF:
                if accumulate & 8 != 0 and accumulate & 16 == 0:
                    # resident fp16 output (mode 2): an output tile has the activation layout of its block, so HMX
                    # stores it straight into tile (i, f * g + j) of the resident [m/32][n/32] area; no unpack
                    hmx_gemm_tiles_t(UInt32(Int(y) + f * g * HMX_TILE_BYTES), UInt32(Int(act)),
                                     UInt32(Int(wbuf.unsafe_offset((f % 2) * wstride))), UInt32(Int(scales)),
                                     mt, min(g, n_tiles - f * g), kt, n_tiles, 1)
                    busy += external_call["maxmo_qtimer", UInt64]() - b0
                    _bar()
                    continue
            hmx_gemm_tiles(UInt32(Int(obuf.unsafe_offset((f % 2) * ostride))), UInt32(Int(act)),
                           UInt32(Int(wbuf.unsafe_offset((f % 2) * wstride))), UInt32(Int(scales)),
                           mt, min(g, n_tiles - f * g), kt)
        busy += external_call["maxmo_qtimer", UInt64]() - b0
        _bar()
    if tid == 0:
        times[unsafe_offset=0] = t1 - t0
        times[unsafe_offset=1] = external_call["maxmo_qtimer", UInt64]() - t1
        times[unsafe_offset=2] = busy
        times[unsafe_offset=4] = t_wait
        times[unsafe_offset=5] = t_deq
    if tid == HMX_TID:
        times[unsafe_offset=3] = busy