"""fp16 GEMM on HMX: C[M, N] = A[M, K] @ B[N, K]^T, every operand row-major fp16 in DDR.

The HVX workers pack A and B into VTCM tiles, the HMX worker multiplies, the HVX workers unpack C. One tile row
pair (rows 2p and 2p+1 of one 32-column block) is one 128-byte vector, so a pack is two 64-lane loads and an
interleave per pair, and an unpack the inverse.

This is the building block, sized by what fits one VTCM window; the prefill schedule tiles a full projection
around it.
"""

from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from qaic_std.target import npu_thread_idx
from std.ffi import external_call
from model_gen import HMX_THREADS, HVX_WORKERS, THREADS
from prim_hmx import HMX_TILE, HMX_TILE_ELEMS, hmx_gemm_tiles

comptime H16 = SIMD[DType.float16, 64]
comptime HMX_TID = THREADS - 1


@inline(.always)
def _bar():
    external_call["npu_barrier", NoneType]()


@inline(.always)
def _pack_rows(
    dst: Pointer[Float16, MutUntrackedOrigin],
    src: Pointer[Float16, ImmUntrackedOrigin],
    rows: Int,
    k: Int,
    tid: Int,
):
    """src[rows][k] row-major -> tiles [rows/32][k/32] in tile order; tiles are split over the HVX workers."""
    var kt = k // HMX_TILE
    var pairs = (rows // 2) * kt   # one (row pair, k block) per 128-byte store
    for p in range(tid, pairs, HVX_WORKERS):
        var rp = p // kt
        var kb = p - rp * kt
        var r = 2 * rp
        var lo = src.unsafe_offset(r * k + kb * HMX_TILE).unsafe_load[width=32]()
        var hi = src.unsafe_offset((r + 1) * k + kb * HMX_TILE).unsafe_load[width=32]()
        var tile = (r // HMX_TILE) * kt + kb
        var slot = (rp % (HMX_TILE // 2)) * 64
        dst.unsafe_offset(tile * HMX_TILE_ELEMS + slot).unsafe_store(lo.interleave(hi))


@inline(.always)
def _pack_weight(
    dst: Pointer[Float16, MutUntrackedOrigin],
    src: Pointer[Float16, ImmUntrackedOrigin],
    n: Int,
    k: Int,
    tid: Int,
):
    """B[n][k] row-major -> weight tiles [n/32][k/32]. A weight tile holds K down and N across, so vector w of
    a tile is the fp16 pair (k = 2w, 2w + 1) of each of its 32 rows of B: one 32-bit word per row. This is the
    correctness path (a scalar word transpose); prefill dequantizes straight into this order instead."""
    var kt = k // HMX_TILE
    var words = src.unsafe_bitcast[UInt32]()
    var words_out = dst.unsafe_bitcast[UInt32]()
    for t in range(tid, (n // HMX_TILE) * kt, HVX_WORKERS):
        var nb = t // kt
        var kb = t - nb * kt
        var tile = words_out.unsafe_offset(t * (HMX_TILE_ELEMS // 2))
        for w in range(HMX_TILE // 2):
            for c in range(HMX_TILE):
                tile[unsafe_offset=w * HMX_TILE + c] = words[unsafe_offset=((nb * HMX_TILE + c) * k + kb * HMX_TILE) // 2 + w]


@inline(.always)
def _unpack_rows(
    dst: Pointer[Float16, MutUntrackedOrigin],
    src: Pointer[Float16, ImmUntrackedOrigin],
    rows: Int,
    n: Int,
    tid: Int,
):
    """Tiles [rows/32][n/32] -> dst[rows][n] row-major."""
    var nt = n // HMX_TILE
    var pairs = (rows // 2) * nt
    for p in range(tid, pairs, HVX_WORKERS):
        var rp = p // nt
        var nb = p - rp * nt
        var r = 2 * rp
        var tile = (r // HMX_TILE) * nt + nb
        var v = src.unsafe_offset(tile * HMX_TILE_ELEMS + (rp % (HMX_TILE // 2)) * 64).unsafe_load[width=64]()
        var halves = v.deinterleave()
        dst.unsafe_offset(r * n + nb * HMX_TILE).unsafe_store(halves[0])
        dst.unsafe_offset((r + 1) * n + nb * HMX_TILE).unsafe_store(halves[1])


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_hmx_gemm_f16(
    c: Pointer[Float16, MutUntrackedOrigin],
    a: Pointer[Float16, ImmUntrackedOrigin],
    b: Pointer[Float16, ImmUntrackedOrigin],
    vtcm: Pointer[Float16, MutUntrackedOrigin],
    m: Int,
    n: Int,
    k: Int,
    reps: Int,
    times: Pointer[UInt64, MutUntrackedOrigin],
) abi("C"):
    """C = A @ B^T for M, N, K multiples of 32 whose tiles fit `vtcm`: A, B and C tiles, then 256 bytes of
    column scales, laid out in that order. Every worker of the team calls this; the HMX worker fires `reps`
    times over the same tiles (identical result) and writes qtimer ticks to `times`: [pack, fire, unpack]."""
    comptime if HMX_THREADS == 0:   # decode-only skel: no HMX worker, the runtime never routes here
        return
    var tid = Int(npu_thread_idx())
    var t0 = external_call["maxmo_qtimer", UInt64]()
    var at = vtcm
    var bt = at.unsafe_offset(m * k)
    var ct = bt.unsafe_offset(n * k)
    var sc = ct.unsafe_offset(m * n)
    if tid < HVX_WORKERS:
        _pack_rows(at, a, m, k, tid)
        _pack_weight(bt, b, n, k, tid)
        if tid == 0:
            # Column scale 1.0 in the even halfwords of the first 128 bytes, bias 0 in the next 128.
            var one_zero = SIMD[DType.uint32, 32](0x3C00)
            sc.unsafe_bitcast[UInt32]().unsafe_store(one_zero)
            sc.unsafe_bitcast[UInt32]().unsafe_offset(32).unsafe_store(SIMD[DType.uint32, 32](0))
    _bar()
    var t1 = external_call["maxmo_qtimer", UInt64]()
    if tid == HMX_TID:
        for _ in range(reps):
            hmx_gemm_tiles(UInt32(Int(ct)), UInt32(Int(at)), UInt32(Int(bt)), UInt32(Int(sc)),
                           m // HMX_TILE, n // HMX_TILE, k // HMX_TILE)
    _bar()
    var t2 = external_call["maxmo_qtimer", UInt64]()
    if tid < HVX_WORKERS:
        _unpack_rows(c, ct, m, n, tid)
    _bar()
    if tid == 0:
        times[unsafe_offset=0] = t1 - t0
        times[unsafe_offset=1] = t2 - t1
        times[unsafe_offset=2] = external_call["maxmo_qtimer", UInt64]() - t2
