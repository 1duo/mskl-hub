"""Prefill projections on HMX: Y[M, N] = X[M, K] @ W[N, K]^T, W in the decode tile layout (q4_0, q4_1, q8_0, q5_k).

No second weight copy: the decode layout (maxmo/scripts/pack_i8.py) already groups 32 output rows x 32 K, and
each of its four nibble vectors converts to four HMX weight-tile vectors. For q4_0 vector P_i, lane r byte j holds
w(r, 4i + j) in the low nibble and w(r, 16 + 4i + j) in the high nibble. HMX weight vector v holds K rows 2v and
2v + 1 across the 32 output columns: fp16 lane 2c + p = W(c, 2v + p). So the low nibbles of P_i give HMX vectors
2i (bytes j = 0, 1 of each word) and 2i + 1 (bytes 2, 3), the high nibbles 8 + 2i and 9 + 2i, each scaled by the
row's scale d(c) on lanes 2c and 2c + 1. (Mapping checked in numpy against `tiles_to_matrix_q4_0` first.)

The code -> fp16 conversion is a 16-entry `vlut16` table (exact; an integer convert is emulated on this target and
the 0x6400 bit trick is not exact under qfloat arithmetic). vlut16 returns even and odd input bytes as separate
vectors, so the input bytes are first permuted (0, 2, 1, 3 per word) to make that split the HMX lane order. Fixing
the order on the fp16 side instead (interleave + word deinterleave) measured 17% slower (hmx12 vs hmx11).
"""

from std.ffi import external_call
from std.memory import bitcast
from std.sys.defines import get_defined_string
from std.sys.intrinsics import llvm_intrinsic
from std.utils import IndexList
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from qaic_std.target import npu_thread_idx
from model_gen import (FMT_Q4_0_BYTES, FMT_Q4_0_ELEMS, FMT_Q4_1_BYTES, FMT_Q4_1_ELEMS, FMT_Q5_K_BYTES, FMT_Q5_K_ELEMS,
                       FMT_Q8_0_BYTES, FMT_Q8_0_ELEMS, FMT_T2_BYTES, FMT_T2_ELEMS, HMX_THREADS, HVX_WORKERS,
                       KIND_F16, KIND_F32, KIND_Q4_0, KIND_Q4_1, KIND_Q5_K, KIND_Q6C, KIND_Q6_K, KIND_Q8_0,
                       KIND_T2, THREADS)
from prim_hmx import (HMX_TILE, HMX_TILE_BYTES, HMX_TILE_ELEMS, hmx_gemm_tiles, hmx_gemm_tiles_t, hmx_rows_from_f32,
                      hmx_rows_to_f32, hmx_transpose32)
from prim_assert import device_assert
from prim_dma import DMA_SLOT, _dma_wait
from prim_hvx import _l2fetch_range, _l2fetch_rows, _silu_fast
from tune import PF_ALIGNED, PF_DEQ_LOADS, PF_DEQ_UNROLL, PF_FINE_DEQ, PF_N_TILES, PF_PROJ_PF, PF_SWIGLU_PF, PF_SWIGLU_WIDE, PF_T2_NIBBLE, PF_T2_STAGE_K, PF_T2_UNROLL, PF_UNPACK_NATIVE, PF_W_DMA

comptime Q4_VEC = 128            # bytes per nibble vector
comptime Q4_DATA = 4 * Q4_VEC    # nibble bytes per 32 x 32 block
comptime Q4_SCALES = 64          # fp16 scale bytes per block
# A raw fp16 weight in the arena's HMX tile order. The packer writes the tile
# written directly, so the projection copies it instead of dequantizing. KIND_F16 is a
# generated consumer fact (maxmo 8, hexmo 7); never infer one kind id from
# another, or a future format table silently changes the projection.

comptime ABI_REQUESTED = get_defined_string["MSKL_KERNEL_ABI", "4"]()


def _swap_middle() -> IndexList[128]:
    """Byte permutation 0, 2, 1, 3 within every 4-byte word."""
    var m = IndexList[128]()
    for i in range(32):
        m[4 * i] = 4 * i
        m[4 * i + 1] = 4 * i + 2
        m[4 * i + 2] = 4 * i + 1
        m[4 * i + 3] = 4 * i + 3
    return m


comptime _SWAP_MIDDLE = _swap_middle()


@inline(.always)
def _lsr4_u8(v: SIMD[DType.uint8, 128]) -> SIMD[DType.uint8, 128]:
    """v >> 4 per byte with `vlsr.ub` (one op)."""
    return bitcast[DType.uint8, 128](llvm_intrinsic["llvm.hexagon.V6.vlsrb.128B", SIMD[DType.int32, 32],
                                                    has_side_effect=False](bitcast[DType.int32, 32](v), Int32(4)))


@inline(.always)
def _code_table() -> SIMD[DType.int32, 32]:
    """vlut16 table: word c, low halfword = fp16(c - 8) for the 16 q4_0 codes."""
    var h = SIMD[DType.float16, 64](0)
    comptime for c in range(16):
        h[2 * c] = Float16(c - 8)
    return bitcast[DType.int32, 32](h)


@inline(.always)
def _vlut16(idx: SIMD[DType.uint8, 128], table: SIMD[DType.int32, 32]) -> SIMD[DType.float16, 128]:
    """`vlut16` with match value 0: each byte (a code 0..15) -> its table halfword. The result pair is
    de-interleaved: the first 64 lanes are the even input bytes, the last 64 the odd ones."""
    var r = llvm_intrinsic["llvm.hexagon.V6.vlutvwh.128B", SIMD[DType.int32, 64], has_side_effect=False](
        bitcast[DType.int32, 32](idx), table, Int32(0))
    return bitcast[DType.float16, 128](r)


@inline(.always)
def _lsr_u8(v: SIMD[DType.uint8, 128], n: Int32) -> SIMD[DType.uint8, 128]:
    """v >> n per byte with `vlsr.ub` (one op; a uint8 `>>` widens to halfwords on this target)."""
    return bitcast[DType.uint8, 128](llvm_intrinsic["llvm.hexagon.V6.vlsrb.128B", SIMD[DType.int32, 32],
                                                    has_side_effect=False](bitcast[DType.int32, 32](v), n))


@inline(.always)
def _t2_table() -> SIMD[DType.int32, 32]:
    """vlut16 table for the 2-bit ternary codes: code c -> fp16(c - 1), the decode kernel's arithmetic."""
    var h = SIMD[DType.float16, 64](0)
    comptime for c in range(4):
        h[2 * c] = Float16(c - 1)
    return bitcast[DType.int32, 32](h)


@inline(.always)
def _t2_nibble_tables() -> Tuple[SIMD[DType.int32, 32], SIMD[DType.int32, 32]]:
    """16-entry word tables for a nibble index (two adjacent 2-bit codes): the low-code and high-code planes.

    A byte's low nibble is s and s+1 of the same element group, so one lookup per table per half covers both
    planes; the high nibble does the same for s+2 and s+3.  Entry n holds the field's value in the low halfword,
    the layout `vlut16` reads (as `_t2_table` does)."""
    var lo = SIMD[DType.float16, 64](0)
    var hi = SIMD[DType.float16, 64](0)
    comptime for n in range(16):
        lo[2 * n] = Float16((n & 3) - 1)
        hi[2 * n] = Float16(((n >> 2) & 3) - 1)
    return bitcast[DType.int32, 32](lo), bitcast[DType.int32, 32](hi)


@inline(.always)
def _t2_half(dst: Pointer[Float16, MutUntrackedOrigin], v: SIMD[DType.uint8, 128], vt0: Int,
             table: SIMD[DType.int32, 32], table_lo: SIMD[DType.int32, 32],
             table_hi: SIMD[DType.int32, 32], dd: SIMD[DType.float16, 64]):
    """One 32x128 t2 slot vector -> 8 HMX weight-tile vectors at vt0.

    Byte lane*4+j of the slot vector holds the four 2-bit codes of elements 16v + 4j + s.  `vlut16` maps a
    whole 128-byte code vector to fp16 and returns even/odd input bytes as two 64-lane halves, i.e. j in
    {0, 2} and {1, 3}; deinterleaving a half separates the two j values, and interleaving the s and s+1
    halves gives the HMX lane order (2c + p).  Every operation is a whole-vector HVX op: the first version
    sliced 32-lane pieces, which lowered to per-lane extract/insert and cost ~6x.  PF_T2_NIBBLE replaces the
    three shift/mask pairs with one mask and one shift plus 16-entry nibble tables."""
    var h0 = SIMD[DType.float16, 128](0)
    var h1 = SIMD[DType.float16, 128](0)
    var h2 = SIMD[DType.float16, 128](0)
    var h3 = SIMD[DType.float16, 128](0)
    comptime if PF_T2_NIBBLE:
        var low = v & SIMD[DType.uint8, 128](0x0F)
        var high = _lsr_u8(v, Int32(4))
        h0 = _vlut16(low, table_lo)
        h1 = _vlut16(low, table_hi)
        h2 = _vlut16(high, table_lo)
        h3 = _vlut16(high, table_hi)
    else:
        var three = SIMD[DType.uint8, 128](3)
        h0 = _vlut16(v & three, table)
        h1 = _vlut16(_lsr_u8(v, Int32(2)) & three, table)
        h2 = _vlut16(_lsr_u8(v, Int32(4)) & three, table)
        h3 = _vlut16(_lsr_u8(v, Int32(6)) & three, table)
    # halves: [0] = j 0 / 2, [1] = j 1 / 3; deinterleave splits the pair
    var p0 = h0.slice[64, offset=0]().deinterleave()
    var p1 = h1.slice[64, offset=0]().deinterleave()
    var p2 = h2.slice[64, offset=0]().deinterleave()
    var p3 = h3.slice[64, offset=0]().deinterleave()
    var q0 = h0.slice[64, offset=64]().deinterleave()
    var q1 = h1.slice[64, offset=64]().deinterleave()
    var q2 = h2.slice[64, offset=64]().deinterleave()
    var q3 = h3.slice[64, offset=64]().deinterleave()
    comptime for j in range(4):
        comptime z = j // 2
        var e0 = p0[z] if j % 2 == 0 else q0[z]
        var e1 = p1[z] if j % 2 == 0 else q1[z]
        var e2 = p2[z] if j % 2 == 0 else q2[z]
        var e3 = p3[z] if j % 2 == 0 else q3[z]
        dst.unsafe_offset((vt0 + 2 * j) * 64).unsafe_store[alignment=128](e0.interleave(e1) * dd)
        dst.unsafe_offset((vt0 + 2 * j + 1) * 64).unsafe_store[alignment=128](e2.interleave(e3) * dd)


@inline(.always)
def _t2_item_block(dst: Pointer[Float16, MutUntrackedOrigin], base: Pointer[UInt8, ImmUntrackedOrigin],
                   kb: Int, nb: Int):
    """Block kb of a t2 output-row tile at `base` (the 2 x 128-byte slot vectors of its group half, then the
    scales plane) -> one fp16 HMX weight tile. Mapping checked in maxmo/tests/test_t2_hmx.py against the arena's
    tiles_to_matrix.

    One place for the item and whole-tile paths' addressing, so the two-block unroll does not duplicate the raw
    pointer arithmetic."""
    var group = kb // 4
    var data = base.unsafe_offset(group * 1024 + (kb % 4) * 256)
    var scale = base.unsafe_offset(nb * 1024 + group * 64).unsafe_bitcast[Float16]()
    var table = _t2_table()
    var t_lo, t_hi = _t2_nibble_tables()
    var d = scale.unsafe_load[width=32]()
    var dd = d.interleave(d)
    # Both slot vectors are loaded before the first store: the compiler cannot prove the tile stores do not alias
    # the weight loads, so with load -> compute -> store per half it runs the second half's load after the first
    # half's eight stores (the same serialization PF_DEQ_LOADS removes in the q4_0 path).
    var v0 = data.unsafe_load[width=128, alignment=128](0)
    var v1 = data.unsafe_load[width=128, alignment=128](128)
    _t2_half(dst, v0, 0, table, t_lo, t_hi, dd)
    _t2_half(dst, v1, 8, table, t_lo, t_hi, dd)


@inline(.always)
def f32_block_to_hmx(dst: Pointer[Float16, MutUntrackedOrigin], base: Pointer[UInt8, ImmUntrackedOrigin],
                     kb: Int, lds: Int, scratch: Pointer[Float32, MutUntrackedOrigin]):
    """One 32 x 32 block of a plain fp32 [N, K] matrix, rows at `base + n * lds`, K columns from 32 kb -> one
    fp16 HMX weight tile. Transposes the block so a K row pair is one HMX vector (lane 2n + p = W(n, 2k + p)).
    `scratch` is 1024 fp32 per worker: a stack allocation per inlined block overran the thread stack at K >= 1536."""
    hmx_transpose32(scratch, HMX_TILE, base.unsafe_offset(kb * HMX_TILE * 4).unsafe_bitcast[Float32](), lds)
    comptime for kk in range(16):
        dst.unsafe_offset(kk * 64).unsafe_store[alignment=128](
            hmx_rows_from_f32(scratch.unsafe_load[width=32](2 * kk * HMX_TILE),
                              scratch.unsafe_load[width=32]((2 * kk + 1) * HMX_TILE)))


@inline(.always)
def q4_0_block_to_hmx(dst: Pointer[Float16, MutUntrackedOrigin], data: Pointer[UInt8, ImmUntrackedOrigin],
                      scale: Pointer[Float16, ImmUntrackedOrigin]):
    """One 32 x 32 q4_0 block (4 nibble vectors at `data`, 32 fp16 row scales at `scale`) -> one fp16 HMX weight
    tile (16 vectors of 64 fp16) at `dst`."""
    comptime assert FMT_Q4_0_ELEMS == HMX_TILE, "a q4_0 block is one HMX tile of K"
    comptime assert HMX_TILE_ELEMS == 16 * 64, "an HMX tile is 16 vectors"
    var d = scale.unsafe_load[width=32]()
    var dd = d.interleave(d)                      # lane 2c + p -> d(c)
    var table = _code_table()
    comptime A = 128 if PF_ALIGNED else 1         # tiles and the staged blocks are 128-byte aligned
    comptime if PF_DEQ_LOADS:
        # All four input vectors are loaded before the first store: the compiler cannot prove the tile stores do not
        # alias the weight loads, so with load -> compute -> store per vector it ran the four independent
        # permute / lookup / multiply chains one after another (one instruction per packet).
        var vs = Array[SIMD[DType.uint8, 128], 4](fill=SIMD[DType.uint8, 128](0))
        comptime for i in range(4):
            vs[i] = data.unsafe_load[width=128, alignment=A](i * Q4_VEC).shuffle[_SWAP_MIDDLE]()
        var hfs = Array[SIMD[DType.float16, 128], 8](fill=SIMD[DType.float16, 128](0))
        comptime for i in range(4):
            comptime for half in range(2):
                hfs[2 * i + half] = _vlut16((vs[i] & 0xF) if half == 0 else _lsr4_u8(vs[i]), table)
        comptime for i in range(4):
            comptime for half in range(2):
                var hf = hfs[2 * i + half]
                dst.unsafe_offset((8 * half + 2 * i) * 64).unsafe_store[alignment=A](hf.slice[64, offset=0]() * dd)
                dst.unsafe_offset((8 * half + 2 * i + 1) * 64).unsafe_store[alignment=A](hf.slice[64, offset=64]() * dd)
        return
    comptime for i in range(4):
        # Bytes (4c, 4c+2, 4c+1, 4c+3) per word, so vlut16's even/odd split yields vector 2i (bytes 4c, 4c+1)
        # then 2i + 1 (bytes 4c+2, 4c+3) in lane order. The permute commutes with the nibble split, so it runs once
        # on the packed bytes; the high nibble is the native byte shift (a uint8 `>>` widens to halfwords here).
        var v = data.unsafe_load[width=128, alignment=A](i * Q4_VEC).shuffle[_SWAP_MIDDLE]()
        comptime for half in range(2):
            var x = (v & 0xF) if half == 0 else _lsr4_u8(v)
            var hf = _vlut16(x, table)
            dst.unsafe_offset((8 * half + 2 * i) * 64).unsafe_store[alignment=A](hf.slice[64, offset=0]() * dd)
            dst.unsafe_offset((8 * half + 2 * i + 1) * 64).unsafe_store[alignment=A](hf.slice[64, offset=64]() * dd)


@inline(.always)
def _codes_affine(dst: Pointer[Float16, MutUntrackedOrigin], codes: SIMD[DType.uint8, 128], v: Int,
                  s: SIMD[DType.float16, 64], o: SIMD[DType.float16, 64]):
    """128 code bytes (lane c byte j = code(c, 4i + j)) -> HMX weight vectors v and v + 1 as s * code + o, s and o
    per row repeated on lanes 2c, 2c + 1. The same byte permute as q4_0, then an even/odd byte split; the byte to
    fp16 convert is the stdlib cast (codes reach 31, past vlut16's 16 entries), on the 3 q4_1 and 18 q5_k tensors.
    (Mapping checked in numpy against tiles_to_matrix_q4_1 and the q5_k packer.)"""
    var halves = codes.shuffle[_SWAP_MIDDLE]().deinterleave()
    dst.unsafe_offset(v * 64).unsafe_store(halves[0].cast[DType.float16]() * s + o)
    dst.unsafe_offset((v + 1) * 64).unsafe_store(halves[1].cast[DType.float16]() * s + o)


@inline(.always)
def _rows_f32_to_hf2(p: Pointer[UInt8, ImmUntrackedOrigin]) -> SIMD[DType.float16, 64]:
    """32 fp32 per-row values (one 128-byte vector) -> fp16, each repeated on lanes 2c, 2c + 1."""
    var f = p.unsafe_bitcast[Float32]().unsafe_load[width=32]().cast[DType.float16]()
    return f.interleave(f)


@inline(.always)
def q4_1_block_to_hmx(dst: Pointer[Float16, MutUntrackedOrigin], blk: Pointer[UInt8, ImmUntrackedOrigin]):
    """q4_1 block: 4 nibble vectors as q4_0 | d f32[32] | m f32[32]; value = d * nib + m."""
    comptime assert FMT_Q4_1_ELEMS == HMX_TILE and FMT_Q4_1_BYTES == Q4_DATA + 2 * 128, "q4_1: nibbles, d, m"
    var d = _rows_f32_to_hf2(blk.unsafe_offset(Q4_DATA))
    var m = _rows_f32_to_hf2(blk.unsafe_offset(Q4_DATA + 128))
    comptime for i in range(4):
        var v = blk.unsafe_load[width=128](i * Q4_VEC)
        _codes_affine(dst, v & 0xF, 2 * i, d, m)
        _codes_affine(dst, v >> 4, 8 + 2 * i, d, m)


@inline(.always)
def q8_0_block_to_hmx(dst: Pointer[Float16, MutUntrackedOrigin], blk: Pointer[UInt8, ImmUntrackedOrigin]):
    """q8_0 block: 8 code vectors (u = q + 128, padded rows u = 128) | d f32[32]; value = d * (u - 128)."""
    comptime Q8_DATA = 8 * 128
    comptime assert FMT_Q8_0_ELEMS == HMX_TILE and FMT_Q8_0_BYTES == Q8_DATA + 128, "q8_0: codes, d"
    var d = _rows_f32_to_hf2(blk.unsafe_offset(Q8_DATA))
    var o = d * -128.0
    comptime for i in range(8):
        _codes_affine(dst, blk.unsafe_load[width=128](i * 128), 2 * i, d, o)


@inline(.always)
def q5_k_block_to_hmx(dst: Pointer[Float16, MutUntrackedOrigin], blk: Pointer[UInt8, ImmUntrackedOrigin]):
    """q5_k block: 8 code vectors (vector i: lane c byte j = q(c, 4i + j), q in 0..31) | S f32[32] |
    M f32[32]; value = S * q - M."""
    comptime Q5_DATA = 8 * 128   # one code byte per element
    comptime assert FMT_Q5_K_ELEMS == HMX_TILE and FMT_Q5_K_BYTES == Q5_DATA + 2 * 128, "q5_k: codes, S, M"
    var s = _rows_f32_to_hf2(blk.unsafe_offset(Q5_DATA))
    var m = _rows_f32_to_hf2(blk.unsafe_offset(Q5_DATA + 128))
    comptime for i in range(8):
        _codes_affine(dst, blk.unsafe_load[width=128](i * 128), 2 * i, s, -m)


# ---- the projection ------------------------------------------------------------------------------------------


comptime HMX_TID = THREADS - 1


@inline(.always)
def _bar():
    external_call["npu_barrier", NoneType]()


@inline(.always)
def _pack_act_f32(dst: Pointer[Float16, MutUntrackedOrigin], x: Pointer[Float32, ImmUntrackedOrigin],
                  m: Int, k: Int, ldx: Int, tid: Int):
    """fp32 rows x[m][k] (row stride ldx) -> fp16 HMX activation tiles [m/32][k/32]."""
    var kt = k // HMX_TILE
    comptime if PF_PROJ_PF:     # whole row pairs per worker, each behind an L2 hint of the next pair
        var npairs = m // 2
        var rp0 = (npairs * tid) // HVX_WORKERS
        var rp1 = (npairs * (tid + 1)) // HVX_WORKERS
        for rp in range(rp0, rp1):
            var r = 2 * rp
            if rp + 1 < rp1:
                _l2fetch_rows(x.unsafe_offset((r + 2) * ldx).unsafe_bitcast[UInt8](), k * 4, ldx * 4, 2)
            for kb in range(kt):
                var lo = x.unsafe_offset(r * ldx + kb * HMX_TILE).unsafe_load[width=32]()
                var hi = x.unsafe_offset((r + 1) * ldx + kb * HMX_TILE).unsafe_load[width=32]()
                var tile = (r // HMX_TILE) * kt + kb
                dst.unsafe_offset(tile * HMX_TILE_ELEMS + (rp % (HMX_TILE // 2)) * 64).unsafe_store(
                    hmx_rows_from_f32(lo, hi))
        return
    for p in range(tid, (m // 2) * kt, HVX_WORKERS):
        var rp = p // kt
        var kb = p - rp * kt
        var r = 2 * rp
        var lo = x.unsafe_offset(r * ldx + kb * HMX_TILE).unsafe_load[width=32]()
        var hi = x.unsafe_offset((r + 1) * ldx + kb * HMX_TILE).unsafe_load[width=32]()
        var tile = (r // HMX_TILE) * kt + kb
        dst.unsafe_offset(tile * HMX_TILE_ELEMS + (rp % (HMX_TILE // 2)) * 64).unsafe_store(hmx_rows_from_f32(lo, hi))


def maxmo_hmx_pack_swiglu(vtcm: Pointer[UInt8, MutUntrackedOrigin], gate: Pointer[Float32, ImmUntrackedOrigin],
                          up: Pointer[Float32, ImmUntrackedOrigin], m: Int, k: Int, ld: Int):
    """The down projection's activation tiles straight from the FFN halves: x = silu(gate) * up, packed to fp16
    where maxmo_hmx_proj keeps its activation, for a following call with `accumulate` bit 1. Saves the fp32
    M x INTER write of x and its read back. Every HVX worker calls it; the caller adds the barrier."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var dst = vtcm.unsafe_bitcast[Float16]()
    var kt = k // HMX_TILE
    # worker tid owns row pairs [rp0, rp1), whole rows, so the L2 hints of its next two rows run ahead of the pack
    var npairs = m // 2
    var rp0 = (npairs * tid) // HVX_WORKERS
    var rp1 = (npairs * (tid + 1)) // HVX_WORKERS
    for rp in range(rp0, rp1):
        var r = 2 * rp
        comptime if PF_SWIGLU_PF:
            if rp + 1 < rp1:
                _l2fetch_range(gate.unsafe_offset((r + 2) * ld).unsafe_bitcast[UInt8](), 2 * ld * 4)
                _l2fetch_range(up.unsafe_offset((r + 2) * ld).unsafe_bitcast[UInt8](), 2 * ld * 4)
        comptime if PF_SWIGLU_WIDE:
            var kb = 0
            while kb + 1 < kt:
                _pack_swiglu_pair2(dst, gate, up, r, kb, kt, ld)
                kb += 2
            if kb < kt:
                _pack_swiglu_pair(dst, gate, up, r, kb, kt, ld)
        else:
            for kb in range(kt):
                _pack_swiglu_pair(dst, gate, up, r, kb, kt, ld)


@inline(.always)
def _pack_swiglu_pair(dst: Pointer[Float16, MutUntrackedOrigin], gate: Pointer[Float32, ImmUntrackedOrigin],
                      up: Pointer[Float32, ImmUntrackedOrigin], r: Int, kb: Int, kt: Int, ld: Int):
    """Rows r, r + 1, K block kb of the SwiGLU activation -> one fp16 tile row pair."""
    var rp = r // 2
    var o = r * ld + kb * HMX_TILE
    var g = gate.unsafe_offset(o).unsafe_load[width=32]().join(gate.unsafe_offset(o + ld).unsafe_load[width=32]())
    var u = up.unsafe_offset(o).unsafe_load[width=32]().join(up.unsafe_offset(o + ld).unsafe_load[width=32]())
    var s = _silu_fast[64](g) * u
    var tile = (r // HMX_TILE) * kt + kb
    dst.unsafe_offset(tile * HMX_TILE_ELEMS + (rp % (HMX_TILE // 2)) * 64).unsafe_store(
        hmx_rows_from_f32(s.slice[32, offset=0](), s.slice[32, offset=32]()))


@inline(.always)
def _pack_swiglu_pair2(dst: Pointer[Float16, MutUntrackedOrigin], gate: Pointer[Float32, ImmUntrackedOrigin],
                       up: Pointer[Float32, ImmUntrackedOrigin], r: Int, kb: Int, kt: Int, ld: Int):
    """Two adjacent K blocks for rows r, r + 1 -> two fp16 tiles, with one 128-lane silu."""
    var rp = r // 2
    var o = r * ld + kb * HMX_TILE
    var g0 = gate.unsafe_offset(o).unsafe_load[width=32]().join(
        gate.unsafe_offset(o + ld).unsafe_load[width=32]())
    var g1 = gate.unsafe_offset(o + HMX_TILE).unsafe_load[width=32]().join(
        gate.unsafe_offset(o + ld + HMX_TILE).unsafe_load[width=32]())
    var u0 = up.unsafe_offset(o).unsafe_load[width=32]().join(
        up.unsafe_offset(o + ld).unsafe_load[width=32]())
    var u1 = up.unsafe_offset(o + HMX_TILE).unsafe_load[width=32]().join(
        up.unsafe_offset(o + ld + HMX_TILE).unsafe_load[width=32]())
    var s = _silu_fast[128](g0.join(g1)) * u0.join(u1)
    var tile = (r // HMX_TILE) * kt + kb
    var base = tile * HMX_TILE_ELEMS + (rp % (HMX_TILE // 2)) * 64
    dst.unsafe_offset(base).unsafe_store(hmx_rows_from_f32(s.slice[32, offset=0](), s.slice[32, offset=32]()))
    dst.unsafe_offset(base + HMX_TILE_ELEMS).unsafe_store(
        hmx_rows_from_f32(s.slice[32, offset=64](), s.slice[32, offset=96]()))


@inline(.always)
def _block_bytes(kind: Int) -> Int:
    """Bytes of one 32 x 32 block of a weight kind whose blocks are contiguous inside a row tile."""
    return FMT_Q4_0_BYTES if kind == KIND_Q4_0 else (FMT_Q4_1_BYTES if kind == KIND_Q4_1 else (
        FMT_Q8_0_BYTES if kind == KIND_Q8_0 else FMT_Q5_K_BYTES))


@inline(.always)
def _tile_bytes(kind: Int, k: Int) -> Int:
    """Bytes of one 32-output-row weight tile with K columns: q4_0/q4_1/q8_0/q5_k tile their 32 x 32 blocks
    contiguously; t2 keeps a 128-value group's slots and its scales in two planes; f32 is plain rows."""
    if kind == KIND_T2:
        return (k // FMT_T2_ELEMS) * FMT_T2_BYTES
    if kind == KIND_F32:
        return k * HMX_TILE * 4
    if kind == KIND_F16:
        # The packer's fp16 tile is already in HMX order: kt contiguous 2048-byte
        # tiles, K down and N across.
        return (k // HMX_TILE) * HMX_TILE_BYTES
    return (k // HMX_TILE) * _block_bytes(kind)


@inline(.always)
def _dequant_group(dst: Pointer[Float16, MutUntrackedOrigin], w: Pointer[UInt8, ImmUntrackedOrigin],
                   t0: Int, nt: Int, k: Int, kind: Int, tid: Int, fine: Bool, staged: Bool,
                   f32_scratch: Pointer[Float32, MutUntrackedOrigin], aligned: Int):
    """Output-row tiles [t0, t0 + nt) of a weight matrix -> HMX weight tiles, (j, kb) at (j * kt + kb) tiles.
    q4_0 and t2 keep their data and scales in separate planes of a row tile; q4_1/q5_k/f32 keep each block
    whole (`w` is the staged copy under PF_W_DMA, the DDR weights otherwise)."""
    var kt = k // HMX_TILE
    if aligned != 0:
        # PF_T2_STAGE_K: this worker's contiguous K quarter of a one-tile t2 group, staged as one linked chain.
        # Its data and scales are adjacent in the slice, so no tile is shared with another worker and the fine
        # path's publish barrier is unnecessary.  The tile's global slot is `tid * per * 4 + kb`.
        var per = k // FMT_T2_ELEMS // HVX_WORKERS
        var base = w.unsafe_offset(tid * per * FMT_T2_BYTES)
        for g in range(per):
            comptime for sub in range(4):
                _t2_item_block(dst.unsafe_offset((tid * per * 4 + g * 4 + sub) * HMX_TILE_ELEMS), base,
                               g * 4 + sub, per)
        return
    var tb = _tile_bytes(kind, k)
    var lo_item = tid
    var hi_item = nt * kt
    var step = HVX_WORKERS
    comptime if PF_W_DMA:     # the same whole-tile ranges _stage copied for this worker
        if staged and not fine:
            lo_item = ((nt * tid) // HVX_WORKERS) * kt
            hi_item = ((nt * (tid + 1)) // HVX_WORKERS) * kt
            step = 1
    # `fine` (a group of fewer tiles than workers, after a barrier that published every worker's staged copy):
    # the (tile, block) items strided over all workers, so none idles
    comptime if PF_W_DMA and PF_ALIGNED:     # whole output-row tiles per worker: no per-item divide
        if staged and not fine:
            for j in range(lo_item // kt, hi_item // kt):
                var base = w.unsafe_offset((t0 + j) * tb)
                var out = dst.unsafe_offset(j * kt * HMX_TILE_ELEMS)
                if kind == KIND_Q4_0:
                    var sc = base.unsafe_offset(kt * Q4_DATA).unsafe_bitcast[Float16]()
                    comptime U = PF_DEQ_UNROLL    # independent blocks per iteration: their dependency chains overlap
                    var kb = 0
                    while kb + U <= kt:
                        comptime for u in range(U):
                            q4_0_block_to_hmx(out.unsafe_offset((kb + u) * HMX_TILE_ELEMS),
                                              base.unsafe_offset((kb + u) * Q4_DATA),
                                              sc.unsafe_offset((kb + u) * (Q4_SCALES // 2)))
                        kb += U
                    while kb < kt:
                        q4_0_block_to_hmx(out.unsafe_offset(kb * HMX_TILE_ELEMS), base.unsafe_offset(kb * Q4_DATA),
                                          sc.unsafe_offset(kb * (Q4_SCALES // 2)))
                        kb += 1
                elif kind == KIND_T2:
                    var nb = k // FMT_T2_ELEMS
                    var group = 0
                    while group < nb:
                        comptime for sub in range(4):
                            _t2_item_block(out.unsafe_offset((4 * group + sub) * HMX_TILE_ELEMS), base,
                                           4 * group + sub, nb)
                        group += 1
                else:
                    for kb in range(kt):
                        _dequant_other(out.unsafe_offset(kb * HMX_TILE_ELEMS), base, kb, kind)
            return
    comptime if PF_T2_UNROLL >= 2:
        if kind == KIND_T2:
            # PF_T2_UNROLL independent blocks per iteration.  The loop's blocks are already independent; doing
            # several in one iteration lets their vlut / deinterleave / store chains overlap instead of
            # alternating with the loop's bookkeeping.  item + b * step stays on the same output-row tile while
            # kb + b * step < kt; the guards are monotone in b, so the count is the last block that ran.
            var nb = k // FMT_T2_ELEMS
            var item = lo_item
            while item < hi_item:
                var j = item // kt
                var kb = item - j * kt
                var base = w.unsafe_offset((t0 + j) * tb)
                var out = dst.unsafe_offset(item * HMX_TILE_ELEMS)
                _t2_item_block(out, base, kb, nb)
                var count = 1
                comptime for b in range(1, PF_T2_UNROLL):
                    if item + b * step < hi_item and kb + b * step < kt:
                        _t2_item_block(out.unsafe_offset(b * step * HMX_TILE_ELEMS), base, kb + b * step, nb)
                        count = b + 1
                item += count * step
            return
    for item in range(lo_item, hi_item, step):
        var j = item // kt
        var kb = item - j * kt
        var base = w.unsafe_offset((t0 + j) * tb)
        var out = dst.unsafe_offset(item * HMX_TILE_ELEMS)
        if kind == KIND_Q4_0:
            q4_0_block_to_hmx(out, base.unsafe_offset(kb * Q4_DATA),
                              base.unsafe_offset(kt * Q4_DATA + kb * Q4_SCALES).unsafe_bitcast[Float16]())
        elif kind == KIND_T2:
            _t2_item_block(out, base, kb, k // FMT_T2_ELEMS)
        elif kind == KIND_F32:
            f32_block_to_hmx(out, base, kb, k, f32_scratch)
        elif kind == KIND_Q4_1:
            q4_1_block_to_hmx(out, base.unsafe_offset(kb * FMT_Q4_1_BYTES))
        elif kind == KIND_Q8_0:
            q8_0_block_to_hmx(out, base.unsafe_offset(kb * FMT_Q8_0_BYTES))
        elif kind == KIND_F16:
            f16_block_copy(out, base, kb)
        else:
            q5_k_block_to_hmx(out, base.unsafe_offset(kb * FMT_Q5_K_BYTES))


@inline(.always)
def f16_block_copy(dst: Pointer[Float16, MutUntrackedOrigin], base: Pointer[UInt8, ImmUntrackedOrigin],
                   kb: Int):
    """One 32 x 32 fp16 block already in HMX order -> the projection's weight tile."""
    var src = base.unsafe_offset(kb * HMX_TILE_BYTES).unsafe_bitcast[Float16]()
    for v in range(HMX_TILE_ELEMS // 64):
        dst.unsafe_offset(v * 64).unsafe_store(src.unsafe_load[width=64](v * 64))


@inline(.always)
def _dequant_other(dst: Pointer[Float16, MutUntrackedOrigin], base: Pointer[UInt8, ImmUntrackedOrigin], kb: Int,
                   kind: Int):
    """Block kb of a q4_1 / q8_0 / q5_k output-row tile at `base` (each block kept whole) -> one HMX weight tile."""
    if kind == KIND_Q4_1:
        q4_1_block_to_hmx(dst, base.unsafe_offset(kb * FMT_Q4_1_BYTES))
    elif kind == KIND_Q8_0:
        q8_0_block_to_hmx(dst, base.unsafe_offset(kb * FMT_Q8_0_BYTES))
    elif kind == KIND_F16:
        f16_block_copy(dst, base, kb)
    else:
        q5_k_block_to_hmx(dst, base.unsafe_offset(kb * FMT_Q5_K_BYTES))


@inline(.always)
def _prefetch_group(w: Pointer[UInt8, ImmUntrackedOrigin], t0: Int, nt: Int, k: Int, kind: Int, tid: Int):
    """L2 hint for output-row tiles [t0, t0 + nt) of a q4_0 matrix, the bytes split over the HVX workers. The
    dequant reads DDR directly; without the hint each 128-byte load waits on DDR latency (~1.8 GB/s measured)."""
    var tb = _tile_bytes(kind, k)
    var total = nt * tb
    var per = (total + HVX_WORKERS - 1) // HVX_WORKERS
    var lo = tid * per
    if lo < total:
        _l2fetch_range(w.unsafe_offset(t0 * tb + lo), min(per, total - lo))


@inline(.always)
def _stage(dst: UInt32, w: UInt32, t0: Int, nt: Int, tbytes: Int, tid: Int):
    """DMA output-row tiles [t0, t0 + nt) of a weight matrix to dst, split by whole tiles over the HVX workers in
    the contiguous ranges _dequant_group reads under PF_W_DMA, so a worker only waits for its own copy.  The
    tile split itself lives in device/dma.c, where the pointer arithmetic is not part of the kernel budget."""
    external_call["maxmo_stage_tiles", NoneType](Int32(tid), w, dst, Int32(t0), Int32(nt), Int32(tbytes),
                                                 Int32(HVX_WORKERS))


@inline(.always)
def _unpack_group(y: Pointer[Float32, MutUntrackedOrigin], src: Pointer[Float16, ImmUntrackedOrigin],
                  t0: Int, nt: Int, m: Int, ldy: Int, mode: Int, tid: Int):
    """Output tiles [m/32][nt] (fp16) -> fp32 rows y[r][32 * (t0 + j) ...], added to y when mode is 1. Modes 2
    and 3 write VTCM-resident fp16 activation tiles instead (y is their base, ldy their tiles per row block):
    2 stores the output tile, 3 replaces the resident tile g by silu(g) * output (the SwiGLU of a resident gate)."""
    comptime if PF_PROJ_PF:     # whole row pairs per worker: each worker's stores run along its rows
        var npairs = m // 2
        if mode >= 2:
            var res = y.unsafe_bitcast[Float16]()
            for rp in range((npairs * tid) // HVX_WORKERS, (npairs * (tid + 1)) // HVX_WORKERS):
                var r = 2 * rp
                var v = src.unsafe_offset((r // HMX_TILE) * nt * HMX_TILE_ELEMS + (rp % (HMX_TILE // 2)) * 64)
                var rv = res.unsafe_offset(((r // HMX_TILE) * ldy + t0) * HMX_TILE_ELEMS + (rp % (HMX_TILE // 2)) * 64)
                var j = 0
                while j + 2 <= nt:
                    # Two output tiles share one 128-lane silu: _sigmoid_fast's four independent HVX chains
                    # interleave better than the 64-lane form, and the loop overhead halves.
                    var o0 = v.unsafe_offset(j * HMX_TILE_ELEMS).unsafe_load[width=64]()
                    var o1 = v.unsafe_offset((j + 1) * HMX_TILE_ELEMS).unsafe_load[width=64]()
                    var d0 = rv.unsafe_offset(j * HMX_TILE_ELEMS)
                    var d1 = rv.unsafe_offset((j + 1) * HMX_TILE_ELEMS)
                    if mode == 2:
                        d0.unsafe_store(o0)
                        d1.unsafe_store(o1)
                    else:
                        var g0 = hmx_rows_to_f32(d0.unsafe_load[width=64]())
                        var g1 = hmx_rows_to_f32(d1.unsafe_load[width=64]())
                        var u0 = hmx_rows_to_f32(o0)
                        var u1 = hmx_rows_to_f32(o1)
                        var s = _silu_fast[128](g0[0].join(g0[1]).join(g1[0].join(g1[1]))) * \
                            u0[0].join(u0[1]).join(u1[0].join(u1[1]))
                        d0.unsafe_store(hmx_rows_from_f32(s.slice[32, offset=0](), s.slice[32, offset=32]()))
                        d1.unsafe_store(hmx_rows_from_f32(s.slice[32, offset=64](), s.slice[32, offset=96]()))
                    j += 2
                if j < nt:
                    var o = v.unsafe_offset(j * HMX_TILE_ELEMS).unsafe_load[width=64]()
                    var dstv = rv.unsafe_offset(j * HMX_TILE_ELEMS)
                    if mode == 2:
                        dstv.unsafe_store(o)
                    else:
                        var g = hmx_rows_to_f32(dstv.unsafe_load[width=64]())
                        var u = hmx_rows_to_f32(o)
                        var s = _silu_fast[64](g[0].join(g[1])) * u[0].join(u[1])
                        dstv.unsafe_store(hmx_rows_from_f32(s.slice[32, offset=0](), s.slice[32, offset=32]()))
            return
        for rp in range((npairs * tid) // HVX_WORKERS, (npairs * (tid + 1)) // HVX_WORKERS):
            var r = 2 * rp
            var y0 = y.unsafe_offset(r * ldy + t0 * HMX_TILE)
            var y1 = y0.unsafe_offset(ldy)
            var v = src.unsafe_offset((r // HMX_TILE) * nt * HMX_TILE_ELEMS + (rp % (HMX_TILE // 2)) * 64)
            var j = 0
            while j < nt:
                var ab = hmx_rows_to_f32(v.unsafe_offset(j * HMX_TILE_ELEMS).unsafe_load[width=64]())
                var a = ab[0]
                var b = ab[1]
                if mode == 1:
                    a += y0.unsafe_offset(j * HMX_TILE).unsafe_load[width=32]()
                    b += y1.unsafe_offset(j * HMX_TILE).unsafe_load[width=32]()
                y0.unsafe_offset(j * HMX_TILE).unsafe_store(a)
                y1.unsafe_offset(j * HMX_TILE).unsafe_store(b)
                j += 1
        return
    for p in range(tid, (m // 2) * nt, HVX_WORKERS):
        var rp = p // nt
        var j = p - rp * nt
        var r = 2 * rp
        var v = src.unsafe_offset(((r // HMX_TILE) * nt + j) * HMX_TILE_ELEMS + (rp % (HMX_TILE // 2)) * 64)
        var y0 = y.unsafe_offset(r * ldy + (t0 + j) * HMX_TILE)
        var y1 = y0.unsafe_offset(ldy)
        var a: SIMD[DType.float32, 32]
        var b: SIMD[DType.float32, 32]
        comptime if PF_UNPACK_NATIVE:
            var ab = hmx_rows_to_f32(v.unsafe_load[width=64]())
            a = ab[0]
            b = ab[1]
        else:
            var rows = v.unsafe_load[width=64]().deinterleave()
            a = rows[0].cast[DType.float32]()
            b = rows[1].cast[DType.float32]()
        if mode == 1:
            a += y0.unsafe_load[width=32]()
            b += y1.unsafe_load[width=32]()
        y0.unsafe_store(a)
        y1.unsafe_store(b)


@inline(.always)
def _stage_t2_k(raw: UInt32, w: UInt32, tile: Int, slot: Int, rstride: Int, tbytes: Int, k: Int, tid: Int):
    """This worker's contiguous K quarter of one t2 output-row tile: its data and scales planes as one linked DMA
    chain.  The raw buffer keeps the tile's size and each worker owns `per * FMT_T2_BYTES` bytes of it (data, then
    scales), so the dequant reads only its own bytes and the fine publish barrier is unnecessary.  A single chain
    (the zero-length dummy tail is the ring head) is what `_dma_wait` settles; two independent copies clobber it.
    The offsets live in device/dma.c so the kernel stays at the reviewed pointer-op budget."""
    var nb = k // FMT_T2_ELEMS
    external_call["maxmo_stage_t2_k", NoneType](Int32(tid), w, raw, Int32(tile), Int32(slot), Int32(rstride),
                                               Int32(tbytes), Int32(nb), Int32(nb // HVX_WORKERS))


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_hmx_proj(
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
    times: Pointer[UInt64, MutUntrackedOrigin],
) abi("C"):
    """y[m][n] (+)= x[m][k] @ W^T for W[n][k] (KIND_Q4_0 / Q4_1 / Q8_0 / Q5_K) in the decode tile layout; m, k
    multiples of 32, n a multiple of 32 (a narrower matrix is padded to 32 rows by the packer: pass n rounded up
    and an output row stride that holds it). `accumulate` bit 0: add to y; bit 1: the VTCM already holds x's
    activation tiles from the previous call (same x, m, k; nothing wrote the VTCM's first tiles since), or
    from maxmo_hmx_pack_swiglu; bit 3: the output goes as fp16 activation tiles [m/32][n/32] to the VTCM at y
    (outside this call's region); bit 4: those resident tiles g become silu(g) * (x @ W^T) (PF_PROJ_PF only);
    bit 6: force direct weight loads instead of the DMA stage (a device-written weight buffer is not coherent
    with the DMA engine). KIND_F16 is the consumer's generated fp16-tile id; it must remain distinct from
    every block format and from KIND_F32.

    Pipeline over groups of `g` output-row tiles, one barrier per step: HVX dequantizes group s and unpacks
    group s - 2 while HMX multiplies group s - 1, so the three never touch the same buffer. `g` is the largest
    group (<= PF_N_TILES) whose double-buffered weight and output tiles fit the VTCM after the activation.
    `times` gets qtimer ticks: [0] activation pack, [1] pipeline (worker 0), [2] worker 0's dequant + unpack
    work inside the pipeline, [3] the HMX worker's fire time inside it, [4] / [5] worker 0's DMA wait / dequant."""
    comptime assert KIND_F16 != KIND_F32, "KIND_F16 and KIND_F32 must not alias in the generated model_gen"
    comptime assert KIND_F16 != KIND_Q4_0 and KIND_F16 != KIND_Q4_1 and KIND_F16 != KIND_Q8_0 and KIND_F16 != KIND_Q5_K and KIND_F16 != KIND_Q6_K and KIND_F16 != KIND_Q6C and KIND_F16 != KIND_T2, "KIND_F16 must not alias a block format"
    comptime assert KIND_F32 != KIND_Q4_0 and KIND_F32 != KIND_Q4_1 and KIND_F32 != KIND_Q8_0 and KIND_F32 != KIND_Q5_K and KIND_F32 != KIND_Q6_K and KIND_F32 != KIND_Q6C and KIND_F32 != KIND_T2, "KIND_F32 must not alias a block format"
    comptime assert 0 <= KIND_F16 < 16, "KIND_F16 must be a format id"
    comptime assert ABI_REQUESTED == "4", "MSKL_KERNEL_ABI mismatch: this kernel tree implements ABI 4"
    comptime if HMX_THREADS == 0:
        return
    device_assert(kind == KIND_Q4_0 or kind == KIND_Q4_1 or kind == KIND_Q8_0 or kind == KIND_Q5_K
                  or kind == KIND_T2 or kind == KIND_F32 or kind == KIND_F16,
                  "maxmo_hmx_proj: unknown weight kind")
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
            _pack_act_f32(act, x, m, k, ldx, tid)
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