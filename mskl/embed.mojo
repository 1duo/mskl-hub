"""Embedding row gather: q6c int8 tiles for the int8 family, 2-bit ternary tiles for the t2 family."""

from qaic_std.target import npu_thread_idx
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from model_gen import EMBED_BLOCKS, EMBED_KIND, EMBED_PAIRS, EMBED_TILE_BYTES, HIDDEN, HVX_WORKERS
from formats import T2_BLOCK_BYTES as BLOCK_BYTES, T2_BLOCK_ELEMS as BLOCK_ELEMS, T2_SCALE_BYTES as SCALE_BYTES, T2_SLOT_BYTES as SLOT_BYTES, T2_VECS as VECS
from prim_hvx import F


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_embed_f32(
    x: Pointer[Float32, MutUntrackedOrigin],
    emb: Pointer[UInt8, ImmUntrackedOrigin],
    token: Int,
) abi("C"):
    """x[0:1024] = dequantized embedding row `token`. Compact q6_k tiles: 32 rows per tile, 16-element blocks of
    384 B data (low0 | low1 | high) + an int8 sc plane + a per-256 fp32 d plane; element 4j+g of a block is byte j
    of lane `row` in the low/high vectors, and S = sc*d."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var lane = token % 32
    var tp = emb.unsafe_offset((token // 32) * EMBED_TILE_BYTES)
    comptime if EMBED_KIND == 5:
        # Compact Q6: 16-element blocks, 384 B data + int8 scales + per-256 d plane.
        # Each thread owns whole 128-byte lines of x (32 floats = 2 blocks of 16).
        for pair in range(tid, EMBED_PAIRS, HVX_WORKERS):
            var line = SIMD[F, 32](0)
            for half in range(2):
                var b = pair * 2 + half
                var bp = tp.unsafe_offset(b * 384)
                var S = tp.unsafe_offset(EMBED_BLOCKS * 384 + b * 64).unsafe_bitcast[Float16]()[unsafe_offset=lane].cast[DType.float32]()
                for j in range(4):
                    var lo0 = Int(bp[unsafe_offset=lane * 4 + j])
                    var lo1 = Int(bp[unsafe_offset=128 + lane * 4 + j])
                    var hi = Int(bp[unsafe_offset=256 + lane * 4 + j])
                    line[half * 16 + 4 * j + 0] = S * Float32(((lo0 & 15) | ((hi & 3) << 4)) - 32)
                    line[half * 16 + 4 * j + 1] = S * Float32((((lo0 >> 4) & 15) | (((hi >> 2) & 3) << 4)) - 32)
                    line[half * 16 + 4 * j + 2] = S * Float32(((lo1 & 15) | (((hi >> 4) & 3) << 4)) - 32)
                    line[half * 16 + 4 * j + 3] = S * Float32((((lo1 >> 4) & 15) | (((hi >> 6) & 3) << 4)) - 32)
            x.unsafe_store(pair * 32, line)
    elif EMBED_KIND == 0:
        # Q4_0: 32-element blocks, 512 B nibble data + 64 B fp16 row scales.
        # One thread per 32-float block; lane `token % 32` is this row's byte.
        for b in range(tid, EMBED_BLOCKS, HVX_WORKERS):
            var S = tp.unsafe_offset(EMBED_BLOCKS * 512 + b * 64).unsafe_bitcast[Float16]()[unsafe_offset=lane].cast[DType.float32]()
            var line = SIMD[F, 32](0)
            for i in range(4):
                var bp = tp.unsafe_offset(b * 512 + i * 128)
                for j in range(4):
                    var q = Int(bp[unsafe_offset=lane * 4 + j])
                    line[4 * i + j] = S * Float32((q & 15) - 8)
                    line[16 + 4 * i + j] = S * Float32((q >> 4) - 8)
            x.unsafe_store(b * 32, line)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_embed_t2(
    x: Pointer[Float32, MutUntrackedOrigin],
    emb: Pointer[UInt8, ImmUntrackedOrigin],
    token: Int,
) abi("C"):
    """x[0:HIDDEN] = dequantized embedding row `token` (the Hadamard-latent z; the caller applies s * (H z)).
    Lane `token % 32` of tile `token // 32`; same slot layout as maxmo_gemv_t2."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    comptime nb = HIDDEN // BLOCK_ELEMS
    var lane = token % 32
    var tp = emb.unsafe_offset((token // 32) * nb * BLOCK_BYTES)
    var sp = tp.unsafe_offset(nb * SLOT_BYTES)
    for b in range(tid, nb, HVX_WORKERS):
        var d = sp.unsafe_offset(b * SCALE_BYTES).unsafe_bitcast[Float16]()[unsafe_offset=lane].cast[DType.float32]()
        for v in range(VECS):
            for j in range(4):
                var byte = Int(tp[unsafe_offset=b * SLOT_BYTES + v * 128 + lane * 4 + j])
                for s in range(4):
                    x[unsafe_offset=b * BLOCK_ELEMS + 16 * v + 4 * j + s] = Float32(((byte >> (2 * s)) & 3) - 1) * d
