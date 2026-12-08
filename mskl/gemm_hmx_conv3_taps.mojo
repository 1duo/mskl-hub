"""Fused 3x3 conv as three accumulating dy passes.

The im2col form of the same product writes 9c of activation per pixel: for each
output pixel it gathers all nine taps into one K = 9c tile row. That pack is 53%
of the stage-0 conv3 and it is read-bound -- 4.6 GB of 9x-redundant reads of the
same 3-row window per call at 17 GB/s effective.

This form factors the sum over taps by `dy` instead:

    y[p] = sum_dy  A_dy[p] . W_dy            A_dy = [ x[s][col-1] | x[s][col] | x[s][col+1] ]
                                             W_dy = W[:, (3*dy)*c : (3*dy+3)*c]

`A_dy` is 3c wide and belongs to source row `s = row + dy - 1`, and the weight's
K order inside a dy slice is already (dx, cin) -- the packer's conv3x3 roll -- so
a pass is an ordinary K = 3c projection with the weight base advanced by
3 * dy * c * 2 bytes. Each source row is packed once for the whole call, so the
pack writes 3c per pixel instead of 9c, and each source row is read three times
(once per dx) instead of nine.

A call covers `rows` output rows. It packs `rows + 2` source rows, then runs one
HMX pass per dy with the output tiles held in the accumulator between passes
(`hmx_gemm_acc_tiles`), and unpacks them once. VTCM for the VAE shapes:
(rows + 2) * wd * 3c * 2 bytes of activation + rows * wd * n * 2 of output, which
is 6.3 MB at rows = 5 for stage 0 -- `rows` is chosen by the adapter from the
grant, not here.
"""

from std.ffi import external_call
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from qaic_std.target import npu_thread_idx
from qaic_std.hmx_isa_v73 import hmx_clear_acc_hf, hmx_set_bias, hmx_store_hf, hmx_sync

from model_gen import HMX_THREADS, HVX_WORKERS, KIND_F16, THREADS
from prim_hmx import HMX_TILE, HMX_TILE_BYTES, HMX_TILE_ELEMS, _dot_run, hmx_rows_from_f32
from gemm_hmx_proj import _bar, _unpack_group

comptime HMX_TID = THREADS - 1
comptime KPASS = 3                       # the three dx shifts of a source row


@inline(.always)
def _gemm_pass(obuf: Pointer[Float16, MutUntrackedOrigin], act: Pointer[Float16, ImmUntrackedOrigin],
               wbuf: Pointer[Float16, ImmUntrackedOrigin], scales: Pointer[UInt8, MutUntrackedOrigin], mt: Int,
               nt: Int, kt: Int, mt_row: Int, dy: Int):
    """obuf[mt][nt] = act[(i + dy * mt_row)][kt] x wbuf[nt][kt], one store per output tile.

    One dy pass: the output tile set stays in VTCM across the three passes and the unpack adds passes 2 and 3 into
    the fp32 output, because the HMX accumulator holds a single tile and cannot carry mt * nt of them.

    Local to the conv3 image: adding it to prim_hmx changes the Sana block image, whose bytes must stay fixed.
    """
    hmx_set_bias(UInt32(Int(scales)))
    var a0 = UInt32(Int(act))
    var w0 = UInt32(Int(wbuf))
    var dst = UInt32(Int(obuf))
    for i in range(mt):
        var a = a0 + UInt32((i + dy * mt_row) * kt * HMX_TILE_BYTES)
        for j in range(nt):
            hmx_clear_acc_hf()
            _dot_run(a, w0 + UInt32(j * kt * HMX_TILE_BYTES), kt)
            hmx_store_hf(dst + UInt32((i * nt + j) * HMX_TILE_BYTES), UInt32(0))
    hmx_sync()


@inline(.always)
def _stage_w16(wbuf: Pointer[Float16, MutUntrackedOrigin], w: Pointer[UInt8, ImmUntrackedOrigin], dy: Int, nt: Int,
               c: Int, kt: Int, tid: Int):
    """The dy weight slice -> wbuf, tile j * kt + kb, 2048 bytes each.

    The arena's fp16 conv3 weight is [output-row tile j][9c/32 K tiles] already in HMX order, so a slice is a tile
    copy: source byte j * 9c * 64 + 3 * dy * c * 64 + kb * 2048 (the K offset is tile-major, 64 bytes per K
    column, not the 2 bytes of a row-major fp16 row).
    """
    var tb9 = 9 * c * 64
    var total = nt * kt
    var per = (total + HVX_WORKERS - 1) // HVX_WORKERS
    var hi = min(tid * per + per, total)
    for t in range(tid * per, hi):
        var j = t // kt
        var kb = t - j * kt
        var s = w.unsafe_offset(j * tb9 + KPASS * dy * c * 64 + kb * HMX_TILE_BYTES).unsafe_bitcast[Float16]()
        var d = wbuf.unsafe_offset(t * HMX_TILE_ELEMS)
        for v in range(0, HMX_TILE_ELEMS, 64):
            d.unsafe_store(v, s.unsafe_load[width=64](v))


@inline(.always)
def _pack_rows(
    act: Pointer[Float16, MutUntrackedOrigin],
    x: Pointer[Float32, ImmUntrackedOrigin],
    row: Int,
    x_first: Int,
    act_rows: Int,
    wd: Int,
    h: Int,
    c: Int,
    tid: Int,
):
    """Source rows [row - 1, row + act_rows - 1) -> act[a][wd/32][3c/32] tiles.

    Act row `a` is image row `row - 1 + a`; a row outside [0, h) is all zeros (Conv2d's zero padding). `x` is the
    strip the host sent, whose row 0 is image row `x_first`, so the buffer row is the clamped image row minus
    `x_first`. Tile (a * mt_row + i) * kt + dx * cb_n + cb holds the c channels of pixels 32*i .. 32*i+31 shifted
    by dx - 1, zero outside the image.
    """
    var cb_n = c // HMX_TILE
    var kt = KPASS * cb_n
    var mt_row = wd // HMX_TILE
    var zero = SIMD[DType.float32, 32](0)
    var last_col = wd - 1
    var last_row = h - 1
    var row_pairs = wd // 2
    var npairs = act_rows * row_pairs
    for pp in range((npairs * tid) // HVX_WORKERS, (npairs * (tid + 1)) // HVX_WORKERS):
        var s = pp // row_pairs
        var half = pp - s * row_pairs
        var px0 = 2 * half
        var img_row = row - 1 + s
        var ok_row = img_row >= 0 and img_row < h
        var src = x.unsafe_offset((min(max(img_row, 0), last_row) - x_first) * wd * c)
        var tile_row = s * mt_row + px0 // HMX_TILE
        var slot = (half % (HMX_TILE // 2)) * 64
        for dx in range(KPASS):
            var col0 = px0 + dx - 1
            var col1 = col0 + 1
            var ok0 = ok_row and col0 >= 0 and col0 < wd
            var ok1 = ok_row and col1 >= 0 and col1 < wd
            var b0 = (min(max(col0, 0), last_col)) * c
            var b1 = (min(max(col1, 0), last_col)) * c
            var tb = (tile_row * kt + dx * cb_n) * HMX_TILE_ELEMS + slot
            if ok0 and ok1:
                var cb = 0
                while cb + 1 < cb_n:
                    var lo = src.unsafe_load[width=64](b0 + cb * HMX_TILE)
                    var hi_v = src.unsafe_load[width=64](b1 + cb * HMX_TILE)
                    act.unsafe_offset(tb + cb * HMX_TILE_ELEMS).unsafe_store(
                        hmx_rows_from_f32(lo.slice[32, offset=0](), hi_v.slice[32, offset=0]())
                    )
                    act.unsafe_offset(tb + (cb + 1) * HMX_TILE_ELEMS).unsafe_store(
                        hmx_rows_from_f32(lo.slice[32, offset=32](), hi_v.slice[32, offset=32]())
                    )
                    cb += 2
                if cb < cb_n:
                    act.unsafe_offset(tb + cb * HMX_TILE_ELEMS).unsafe_store(
                        hmx_rows_from_f32(
                            src.unsafe_load[width=32](b0 + cb * HMX_TILE),
                            src.unsafe_load[width=32](b1 + cb * HMX_TILE),
                        )
                    )
            elif ok0:
                for cb in range(cb_n):
                    act.unsafe_offset(tb + cb * HMX_TILE_ELEMS).unsafe_store(
                        hmx_rows_from_f32(src.unsafe_load[width=32](b0 + cb * HMX_TILE), zero)
                    )
            elif ok1:
                for cb in range(cb_n):
                    act.unsafe_offset(tb + cb * HMX_TILE_ELEMS).unsafe_store(
                        hmx_rows_from_f32(zero, src.unsafe_load[width=32](b1 + cb * HMX_TILE))
                    )
            else:
                for cb in range(cb_n):
                    act.unsafe_offset(tb + cb * HMX_TILE_ELEMS).unsafe_store(hmx_rows_from_f32(zero, zero))


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_hmx_conv3_taps(
    y: Pointer[Float32, MutUntrackedOrigin],
    x: Pointer[Float32, ImmUntrackedOrigin],
    w: Pointer[UInt8, ImmUntrackedOrigin],
    vtcm: Pointer[UInt8, MutUntrackedOrigin],
    vtcm_bytes: Int,
    n: Int,
    c: Int,
    wd: Int,
    h: Int,
    row: Int,
    rows: Int,
    x_first: Int,
    times: Pointer[UInt64, MutUntrackedOrigin],
) abi("C"):
    """y[rows * wd][n] = conv3(x, W) for output rows [row, row + rows), three accumulating dy passes.

    `x` holds image rows from `x_first` on with no horizontal padding; `w` is the fp16 tile weight of the 3x3 in
    the packer's (dy, dx, cin) K order. n is a multiple of 32; c and wd are multiples of 32. `times` gets qtimer
    ticks: [0] pack, [1] pipeline, [2] worker 0's weight staging, [3] the HMX worker's passes.
    """
    comptime if HMX_THREADS == 0:
        return
    var tid = Int(npu_thread_idx())
    var t0 = external_call["maxmo_qtimer", UInt64]()
    var cb_n = c // HMX_TILE
    var kt = KPASS * cb_n
    var mt_row = wd // HMX_TILE
    var mt = rows * mt_row
    var nt = n // HMX_TILE
    var act_rows = rows + 2
    var act_bytes = act_rows * mt_row * kt * HMX_TILE_BYTES
    var o_bytes = mt * nt * HMX_TILE_BYTES
    var w_bytes = nt * kt * HMX_TILE_BYTES
    if act_bytes + o_bytes + w_bytes + 2 * HMX_TILE_BYTES > vtcm_bytes:
        return                                       # the adapter sizes `rows` from the grant
    var act = vtcm.unsafe_bitcast[Float16]()
    var scales = vtcm.unsafe_offset(act_bytes)
    var obuf = scales.unsafe_offset(HMX_TILE_BYTES).unsafe_bitcast[Float16]()
    var wbuf = obuf.unsafe_offset(o_bytes // 2)      # obuf is Float16: elements, not bytes
    if tid < HVX_WORKERS:
        _pack_rows(act, x, row, x_first, act_rows, wd, h, c, tid)
        if tid == 0:
            scales.unsafe_bitcast[UInt32]().unsafe_store(SIMD[DType.uint32, 32](0x3C00))
            scales.unsafe_bitcast[UInt32]().unsafe_offset(32).unsafe_store(SIMD[DType.uint32, 32](0))
    _bar()
    var t1 = external_call["maxmo_qtimer", UInt64]()
    var t_stage = UInt64(0)
    var t_hmx = UInt64(0)
    for dy in range(KPASS):
        var d0 = external_call["maxmo_qtimer", UInt64]()
        if tid < HVX_WORKERS:
            _stage_w16(wbuf, w, dy, nt, c, kt, tid)
        _bar()
        t_stage += external_call["maxmo_qtimer", UInt64]() - d0
        var h0 = external_call["maxmo_qtimer", UInt64]()
        if tid == HMX_TID:
            _gemm_pass(obuf, act, wbuf, scales, mt, nt, kt, mt_row, dy)
        _bar()
        t_hmx += external_call["maxmo_qtimer", UInt64]() - h0
        if tid < HVX_WORKERS:
            # passes 2 and 3 add into the fp32 output; pass 1 overwrites it
            _unpack_group(y, obuf, 0, nt, mt * HMX_TILE, n, 1 if dy != 0 else 0, tid)
        _bar()
    if tid == 0:
        times[unsafe_offset=0] = t1 - t0
        times[unsafe_offset=1] = external_call["maxmo_qtimer", UInt64]() - t1
        times[unsafe_offset=2] = t_stage
    if tid == HMX_TID:
        times[unsafe_offset=3] = t_hmx


# --- the ring variant: one output row per call, a three-slot activation ring ---


@inline(.always)
def _pack_row(
    dst: Pointer[Float16, MutUntrackedOrigin],
    x: Pointer[Float32, ImmUntrackedOrigin],
    img_row: Int,
    x_first: Int,
    wd: Int,
    h: Int,
    c: Int,
    up2: Int,
    tid: Int,
):
    """One source row -> a ring slot: [wd/32][3c/32] tiles, three dx shifts.

    `up2` = 1 reads the *un*-upsampled image: every output row and column maps to
    its source at `>> 1`, so a 2x nearest upsample is reproduced inside the packer
    and the host never materialises the (2h, 2wd, c) buffer.

    Tile i * kt + dx * cb_n + cb holds the c channels of pixels 32*i .. 32*i+31 shifted by dx - 1, zero outside
    the image; a row outside [0, h) is all zeros (Conv2d's zero padding). `x` is the strip the host sent, whose
    row 0 is image row `x_first`.
    """
    var cb_n = c // HMX_TILE
    var kt = KPASS * cb_n
    var zero = SIMD[DType.float32, 32](0)
    var last_col = wd - 1
    var ok_row = img_row >= 0 and img_row < h
    var sw = wd >> up2
    var sr = min(max(img_row, 0), h - 1) >> up2
    var src = x.unsafe_offset((sr - (x_first >> up2)) * sw * c)
    var row_pairs = wd // 2
    for half in range((row_pairs * tid) // HVX_WORKERS, (row_pairs * (tid + 1)) // HVX_WORKERS):
        var px0 = 2 * half
        var tb0 = (px0 // HMX_TILE) * kt * HMX_TILE_ELEMS + (half % (HMX_TILE // 2)) * 64
        for dx in range(KPASS):
            var col0 = px0 + dx - 1
            var col1 = col0 + 1
            var ok0 = ok_row and col0 >= 0 and col0 < wd
            var ok1 = ok_row and col1 >= 0 and col1 < wd
            var b0 = (min(max(col0, 0), last_col) >> up2) * c
            var b1 = (min(max(col1, 0), last_col) >> up2) * c
            var tb = tb0 + dx * cb_n * HMX_TILE_ELEMS
            if ok0 and ok1:
                var cb = 0
                while cb + 1 < cb_n:
                    var lo = src.unsafe_load[width=64](b0 + cb * HMX_TILE)
                    var hy = src.unsafe_load[width=64](b1 + cb * HMX_TILE)
                    dst.unsafe_offset(tb + cb * HMX_TILE_ELEMS).unsafe_store(
                        hmx_rows_from_f32(lo.slice[32, offset=0](), hy.slice[32, offset=0]())
                    )
                    dst.unsafe_offset(tb + (cb + 1) * HMX_TILE_ELEMS).unsafe_store(
                        hmx_rows_from_f32(lo.slice[32, offset=32](), hy.slice[32, offset=32]())
                    )
                    cb += 2
                if cb < cb_n:
                    dst.unsafe_offset(tb + cb * HMX_TILE_ELEMS).unsafe_store(
                        hmx_rows_from_f32(
                            src.unsafe_load[width=32](b0 + cb * HMX_TILE),
                            src.unsafe_load[width=32](b1 + cb * HMX_TILE),
                        )
                    )
            elif ok0:
                for cb in range(cb_n):
                    dst.unsafe_offset(tb + cb * HMX_TILE_ELEMS).unsafe_store(
                        hmx_rows_from_f32(src.unsafe_load[width=32](b0 + cb * HMX_TILE), zero)
                    )
            elif ok1:
                for cb in range(cb_n):
                    dst.unsafe_offset(tb + cb * HMX_TILE_ELEMS).unsafe_store(
                        hmx_rows_from_f32(zero, src.unsafe_load[width=32](b1 + cb * HMX_TILE))
                    )
            else:
                for cb in range(cb_n):
                    dst.unsafe_offset(tb + cb * HMX_TILE_ELEMS).unsafe_store(hmx_rows_from_f32(zero, zero))


@inline(.always)
def _add_tiles(dst: Pointer[Float16, MutUntrackedOrigin], src: Pointer[Float16, ImmUntrackedOrigin], tiles: Int,
               tid: Int):
    """dst += src over fp16 HMX tiles, one worker's slice."""
    for t in range((tiles * tid) // HVX_WORKERS, (tiles * (tid + 1)) // HVX_WORKERS):
        var d = dst.unsafe_offset(t * HMX_TILE_ELEMS)
        var s = src.unsafe_offset(t * HMX_TILE_ELEMS)
        for v in range(0, HMX_TILE_ELEMS, 64):
            d.unsafe_store(v, d.unsafe_load[width=64](v) + s.unsafe_load[width=64](v))


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_hmx_conv3_ring(
    y: Pointer[Float32, MutUntrackedOrigin],
    x: Pointer[Float32, ImmUntrackedOrigin],
    w: Pointer[UInt8, ImmUntrackedOrigin],
    vtcm: Pointer[UInt8, MutUntrackedOrigin],
    vtcm_bytes: Int,
    n: Int,
    c: Int,
    wd: Int,
    h: Int,
    row: Int,
    x_first: Int,
    times: Pointer[UInt64, MutUntrackedOrigin],
) abi("C"):
    """One output row of the fused 3x3 from a three-slot activation ring.

    The ring holds source rows `row - 1`, `row`, `row + 1` in slots `(s mod 3)`, so a call packs exactly one new
    source row (3c per pixel, no band redundancy) and the three dy passes reuse the other two. Each pass writes a
    tile set (`obuf` on the first, `obuf2` after) and HVX adds passes 2 and 3 into `obuf`, so the fp32 output is
    unpacked once per row. The ring lives in VTCM across calls, so the adapter calls this once per output row in
    ascending order and `row == 0` is the only call that packs all three slots.
    """
    comptime if HMX_THREADS == 0:
        return
    var tid = Int(npu_thread_idx())
    var t0 = external_call["maxmo_qtimer", UInt64]()
    var cb_n = c // HMX_TILE
    var kt = KPASS * cb_n
    var mt_row = wd // HMX_TILE
    var nt = n // HMX_TILE
    var slot_t = mt_row * kt
    var out_t = mt_row * nt
    var w_t = nt * kt
    if (KPASS * slot_t + 2 * out_t + w_t + 2) * HMX_TILE_BYTES > vtcm_bytes:
        return
    var ring = vtcm.unsafe_bitcast[Float16]()
    var scales = vtcm.unsafe_offset(KPASS * slot_t * HMX_TILE_BYTES)
    var obuf = scales.unsafe_offset(HMX_TILE_BYTES).unsafe_bitcast[Float16]()
    var obuf2 = obuf.unsafe_offset(out_t * HMX_TILE_ELEMS)
    var wbuf = obuf2.unsafe_offset(out_t * HMX_TILE_ELEMS)
    if tid < HVX_WORKERS:
        if row == 0:
            # slots are (s mod 3): source row -1 -> slot 2, 0 -> 0, 1 -> 1
            _pack_row(ring.unsafe_offset(2 * slot_t * HMX_TILE_ELEMS), x, -1, x_first, wd, h, c, 0, tid)
            _pack_row(ring, x, 0, x_first, wd, h, c, 0, tid)
            _pack_row(ring.unsafe_offset(slot_t * HMX_TILE_ELEMS), x, 1, x_first, wd, h, c, 0, tid)
        else:
            var s = row + 1
            _pack_row(ring.unsafe_offset((s % KPASS) * slot_t * HMX_TILE_ELEMS), x, s, x_first, wd, h, c, 0, tid)
        if tid == 0:
            scales.unsafe_bitcast[UInt32]().unsafe_store(SIMD[DType.uint32, 32](0x3C00))
            scales.unsafe_bitcast[UInt32]().unsafe_offset(32).unsafe_store(SIMD[DType.uint32, 32](0))
    _bar()
    var t1 = external_call["maxmo_qtimer", UInt64]()
    var t_stage = UInt64(0)
    var t_hmx = UInt64(0)
    for dy in range(KPASS):
        var d0 = external_call["maxmo_qtimer", UInt64]()
        if tid < HVX_WORKERS:
            _stage_w16(wbuf, w, dy, nt, c, kt, tid)
        _bar()
        t_stage += external_call["maxmo_qtimer", UInt64]() - d0
        var h0 = external_call["maxmo_qtimer", UInt64]()
        if tid == HMX_TID:
            var slot = (row - 1 + dy) % KPASS
            if slot < 0:
                slot += KPASS
            var dst = obuf
            if dy != 0:
                dst = obuf2
            _gemm_pass(dst, ring.unsafe_offset(slot * slot_t * HMX_TILE_ELEMS), wbuf, scales, mt_row, nt, kt,
                       mt_row, 0)
        _bar()
        t_hmx += external_call["maxmo_qtimer", UInt64]() - h0
        if dy != 0 and tid < HVX_WORKERS:
            _add_tiles(obuf, obuf2, out_t, tid)
        _bar()
    if tid < HVX_WORKERS:
        _unpack_group(y, obuf, 0, nt, mt_row * HMX_TILE, n, 0, tid)
    _bar()
    if tid == 0:
        times[unsafe_offset=0] = t1 - t0
        times[unsafe_offset=1] = external_call["maxmo_qtimer", UInt64]() - t1
        times[unsafe_offset=2] = t_stage
    if tid == HMX_TID:
        times[unsafe_offset=3] = t_hmx


@inline(.always)
def _gemm_3tap(obuf: Pointer[Float16, MutUntrackedOrigin], ring: Pointer[Float16, ImmUntrackedOrigin],
               wbuf: Pointer[Float16, ImmUntrackedOrigin], scales: Pointer[UInt8, MutUntrackedOrigin], mt_row: Int,
               nt: Int, kt: Int, slot_t: Int, s0: Int):
    """obuf[i][j] = sum_dy ring[slot(s0 + dy)][i][kt] x wbuf[dy][j][kt], one store per output tile.

    All three dy weight slices are resident, so the three dot runs for one output tile happen inside the
    accumulator and the tile is stored once: no second tile set, no fp16 partial add, and no barrier between the
    passes. This is the form that keeps the ring's pack (3c per pixel) without paying ten barriers a row.
    """
    hmx_set_bias(UInt32(Int(scales)))
    var r0 = UInt32(Int(ring))
    var w0 = UInt32(Int(wbuf))
    var dst = UInt32(Int(obuf))
    var a0 = (s0 % KPASS) * slot_t * HMX_TILE_BYTES
    var a1 = ((s0 + 1) % KPASS) * slot_t * HMX_TILE_BYTES
    var a2 = ((s0 + 2) % KPASS) * slot_t * HMX_TILE_BYTES
    for i in range(mt_row):
        var ia = UInt32(i * kt * HMX_TILE_BYTES)
        for j in range(nt):
            hmx_clear_acc_hf()
            _dot_run(r0 + UInt32(a0) + ia, w0 + UInt32(j * kt * HMX_TILE_BYTES), kt)
            _dot_run(r0 + UInt32(a1) + ia, w0 + UInt32((nt + j) * kt * HMX_TILE_BYTES), kt)
            _dot_run(r0 + UInt32(a2) + ia, w0 + UInt32((2 * nt + j) * kt * HMX_TILE_BYTES), kt)
            hmx_store_hf(dst + UInt32((i * nt + j) * HMX_TILE_BYTES), UInt32(0))
    hmx_sync()


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_hmx_conv3_ring_strip(
    y: Pointer[Float32, MutUntrackedOrigin],
    x: Pointer[Float32, ImmUntrackedOrigin],
    w: Pointer[UInt8, ImmUntrackedOrigin],
    vtcm: Pointer[UInt8, MutUntrackedOrigin],
    vtcm_bytes: Int,
    n: Int,
    c: Int,
    wd: Int,
    h: Int,
    row: Int,
    rows: Int,
    x_first: Int,
    up2: Int,
    times: Pointer[UInt64, MutUntrackedOrigin],
) abi("C"):
    """A strip of the fused 3x3 from the activation ring with the weights staged once and three barriers a row.

    Same ring as `maxmo_hmx_conv3_ring`, but the three dy weight slices are staged once per strip (they fit
    alongside the ring while 3 * n/32 * 3c/32 tiles do) and `_gemm_3tap` accumulates them per output tile, so a
    row costs pack -> gemm -> unpack and three barriers instead of ten. The caller falls back to the per-row form
    (or the 9c path) when the three slices do not fit.
    """
    comptime if HMX_THREADS == 0:
        return
    var tid = Int(npu_thread_idx())
    var t0 = external_call["maxmo_qtimer", UInt64]()
    var cb_n = c // HMX_TILE
    var kt = KPASS * cb_n
    var mt_row = wd // HMX_TILE
    var nt = n // HMX_TILE
    var slot_t = mt_row * kt
    var out_t = mt_row * nt
    var w_t = KPASS * nt * kt
    if (KPASS * slot_t + out_t + w_t + 2) * HMX_TILE_BYTES > vtcm_bytes:
        return
    var ring = vtcm.unsafe_bitcast[Float16]()
    var scales = vtcm.unsafe_offset(KPASS * slot_t * HMX_TILE_BYTES)
    var obuf = scales.unsafe_offset(HMX_TILE_BYTES).unsafe_bitcast[Float16]()
    var wbuf = obuf.unsafe_offset(out_t * HMX_TILE_ELEMS)
    if tid < HVX_WORKERS:
        if row == 0:
            _pack_row(ring.unsafe_offset(2 * slot_t * HMX_TILE_ELEMS), x, -1, x_first, wd, h, c, up2, tid)
            _pack_row(ring, x, 0, x_first, wd, h, c, up2, tid)
        if tid == 0:
            scales.unsafe_bitcast[UInt32]().unsafe_store(SIMD[DType.uint32, 32](0x3C00))
            scales.unsafe_bitcast[UInt32]().unsafe_offset(32).unsafe_store(SIMD[DType.uint32, 32](0))
        for dy in range(KPASS):
            _stage_w16(wbuf.unsafe_offset(dy * nt * kt * HMX_TILE_ELEMS), w, dy, nt, c, kt, tid)
    _bar()
    var t1 = external_call["maxmo_qtimer", UInt64]()
    var t_pack = UInt64(0)
    var t_hmx = UInt64(0)
    var t_unpack = UInt64(0)
    var t_bar = UInt64(0)
    for r in range(rows):
        var s = row + r + 1
        var p0 = external_call["maxmo_qtimer", UInt64]()
        if tid < HVX_WORKERS:
            _pack_row(ring.unsafe_offset(((s % KPASS) * slot_t) * HMX_TILE_ELEMS), x, s, x_first, wd, h, c, up2, tid)
        var b0 = external_call["maxmo_qtimer", UInt64]()
        _bar()
        var b1 = external_call["maxmo_qtimer", UInt64]()
        t_pack += b0 - p0
        t_bar += b1 - b0
        var h0 = b1
        if tid == HMX_TID:
            _gemm_3tap(obuf, ring, wbuf, scales, mt_row, nt, kt, slot_t, row + r - 1)
        var b2 = external_call["maxmo_qtimer", UInt64]()
        _bar()
        var b3 = external_call["maxmo_qtimer", UInt64]()
        t_hmx += b2 - h0
        t_bar += b3 - b2
        var u0 = b3
        if tid < HVX_WORKERS:
            _unpack_group(y.unsafe_offset(r * wd * n), obuf, 0, nt, mt_row * HMX_TILE, n, 0, tid)
        var b4 = external_call["maxmo_qtimer", UInt64]()
        _bar()
        var b5 = external_call["maxmo_qtimer", UInt64]()
        t_unpack += b4 - u0
        t_bar += b5 - b4
    if tid == 0:
        # [0] pack, [1] strip total, [2] unpack, [3] HMX, [4] barrier waits, [5] the pre-loop setup
        times[unsafe_offset=0] = t_pack
        times[unsafe_offset=1] = external_call["maxmo_qtimer", UInt64]() - t1
        times[unsafe_offset=2] = t_unpack
        times[unsafe_offset=4] = t_bar
        times[unsafe_offset=5] = t1 - t0
    if tid == HMX_TID:
        times[unsafe_offset=3] = t_hmx
