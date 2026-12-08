"""HMX building blocks with no model shapes: tile geometry and the fp16 fire loop.

An HMX operand is a 32x32 fp16 tile (2048 bytes) in VTCM, rows packed in pairs and interleaved at 16 bits:
element (r, c) of a tile sits at fp16 index (r // 2) * 64 + 2 * c + (r & 1). The activation load, the weight
load and the `:after` store all use that order (hexinfer kernels/hmx_matmul_poc.h, checked there against
ggml-hexagon's packer). For C = A @ B^T the activation tile holds A rows down and K across; the weight tile
holds K down and N across.

HMX instructions may only be issued by the HMX thread, which holds the HMX lock and no HVX context
(device/rt_common.h). Addresses are plain 32-bit VTCM addresses: HMX takes nothing else.
"""

from std.memory import bitcast
from std.origin import MutUntrackedOrigin
from std.sys.intrinsics import llvm_intrinsic
from std.sys import inlined_assembly
from qaic_std.hmx_isa_v73 import hmx_clear_acc_hf, hmx_load_hf_deep, hmx_set_bias, hmx_store_hf, hmx_sync

comptime HMX_TILE = 32
comptime HMX_TILE_ELEMS = HMX_TILE * HMX_TILE
comptime HMX_TILE_BYTES = HMX_TILE_ELEMS * 2
# A deep load streams up to 32 consecutive tiles of each operand; its range word is the byte span minus one
# (ggml-hexagon htp/hmx-mm-kernels-tiled.h core_dot_chunk_fp16).
comptime HMX_DEEP_MAX = 32
# Column scale/bias table read by `hmx_set_bias`: 32 fp16 scales in the even halfwords of 128 bytes, then 128
# bytes of bias. Operand tiles must be 2048-byte aligned, so a layout that puts tiles after it pads it to a tile.
comptime HMX_SCALES_BYTES = 256


@inline(.always)
def _dot_run(act: UInt32, wgt: UInt32, kt: Int):
    """Accumulate kt consecutive (activation, weight) tile pairs, HMX_DEEP_MAX per packet."""
    var a = act
    var w = wgt
    var left = kt
    while left > 0:
        var n = min(left, HMX_DEEP_MAX)
        var span = UInt32(n * HMX_TILE_BYTES - 1)
        hmx_load_hf_deep(a, w, span, span)
        a += UInt32(n * HMX_TILE_BYTES)
        w += UInt32(n * HMX_TILE_BYTES)
        left -= n


@inline(.always)
def hmx_load_hf_b(act: UInt32, wgt: UInt32, act_range: UInt32, wgt_range: UInt32):
    """int16 activation in the fp16 container (offset binary, value = int16 ^ 0x8000) x one int8 weight tile.

    Encoding from the SDK assembler, the same recipe `patches/modular-mirror/hmx/gen_hmx_isa.py` uses:

        { activation.hf = mxmem(r10,r12)
          weight.b = mxmem(r11,r13) }

    The A16 operand pair postdates the generated ISA module, so the words are emitted here:
    `hexagon-llvm-mc -triple=hexagon -mcpu=hexagonv73 -mattr=+hmx` emits them and the SDK disassembler reads the
    packet back (checked 2026-11-17). Issue from the HMX thread only, with no HVX context held.
    """
    inlined_assembly[".word 0x920a4ce4\n.word 0x920bede0\n", NoneType,
                     constraints="{r10},{r11},{r12},{r13},~{memory}", has_side_effect=True](
        act, wgt, act_range, wgt_range)


@inline(.always)
def hmx_load_hf_b_deep(act: UInt32, wgt: UInt32, act_range: UInt32, wgt_range: UInt32):
    """Deep form of `hmx_load_hf_b`: one packet streams a run of K tiles into the accumulator."""
    inlined_assembly[".word 0x920a4ce2\n.word 0x920bede0\n", NoneType,
                     constraints="{r10},{r11},{r12},{r13},~{memory}", has_side_effect=True](
        act, wgt, act_range, wgt_range)


def hmx_gemm_tiles(dst: UInt32, act: UInt32, wgt: UInt32, scales: UInt32, mt: Int, nt: Int, kt: Int):
    """dst[mt][nt] tiles = act[mt][kt] tiles x wgt[nt][kt] tiles, every operand in VTCM.

    act tile (i, k) is at act + (i * kt + k) * HMX_TILE_BYTES, wgt tile (j, k) at wgt + (j * kt + k) * HMX_TILE_BYTES,
    dst tile (i, j) at dst + (i * nt + j) * HMX_TILE_BYTES.
    """
    hmx_gemm_tiles_t(dst, act, wgt, scales, mt, nt, kt, nt, 1)


@inline(.always)
def hmx_gemm_tiles_t(dst: UInt32, act: UInt32, wgt: UInt32, scales: UInt32, mt: Int, nt: Int, kt: Int, dsi: Int,
                     dsj: Int):
    """hmx_gemm_tiles with dst tile (i, j) at dst + (i * dsi + j * dsj) * HMX_TILE_BYTES. An output tile has the
    activation layout of its block, so dsi = 1, dsj = mt stores C directly as the weight tiles of B = C^T."""
    hmx_set_bias(scales)
    for i in range(mt):
        var a = act + UInt32(i * kt * HMX_TILE_BYTES)
        for j in range(nt):
            hmx_clear_acc_hf()
            _dot_run(a, wgt + UInt32(j * kt * HMX_TILE_BYTES), kt)
            hmx_store_hf(dst + UInt32((i * dsi + j * dsj) * HMX_TILE_BYTES), UInt32(0))
    hmx_sync()


@inline(.always)
def hmx_rows_to_f32(v: SIMD[DType.float16, 64]) -> Tuple[SIMD[DType.float32, 32], SIMD[DType.float32, 32]]:
    """An HMX output row-pair vector (lane 2c + p = row p, column c) -> (row 0, row 1) as fp32. The widening fp16
    multiply writes even lanes to the low vector and odd lanes to the high one, so x * 1.0 is the split and the
    widen; `.cast[float32]()` lowers to an integer emulation on this target."""
    var one = SIMD[DType.float16, 64](1.0)
    var q = llvm_intrinsic["llvm.hexagon.V6.vmpy.qf32.hf.128B", SIMD[DType.int32, 64], has_side_effect=False](
        bitcast[DType.int32, 32](v), bitcast[DType.int32, 32](one))
    var lo = llvm_intrinsic["llvm.hexagon.V6.vconv.sf.qf32.128B", SIMD[DType.int32, 32], has_side_effect=False](
        q.slice[32, offset=0]())
    var hi = llvm_intrinsic["llvm.hexagon.V6.vconv.sf.qf32.128B", SIMD[DType.int32, 32], has_side_effect=False](
        q.slice[32, offset=32]())
    return (bitcast[DType.float32, 32](lo), bitcast[DType.float32, 32](hi))


@inline(.always)
def hmx_rows_from_f32(r0: SIMD[DType.float32, 32], r1: SIMD[DType.float32, 32]) -> SIMD[DType.float16, 64]:
    """Two fp32 rows -> the HMX row-pair vector (lane 2c + p = row p, column c), the inverse of hmx_rows_to_f32.
    `vconv.hf.qf32` narrows a (qf32 lo, qf32 hi) pair into interleaved fp16 lanes, lo first: that order (checked
    on hexagon-sim v73: rows 0..31 and 100..131 -> 0, 100, 1, 101, ...). `.cast[float16]()` plus an interleave
    is an integer emulation (llama.cpp hvx_vec_f32_to_f16_shuff, v73)."""
    var z = SIMD[DType.int32, 32](0)
    var q0 = llvm_intrinsic["llvm.hexagon.V6.vadd.sf.128B", SIMD[DType.int32, 32], has_side_effect=False](
        bitcast[DType.int32, 32](r0), z)
    var q1 = llvm_intrinsic["llvm.hexagon.V6.vadd.sf.128B", SIMD[DType.int32, 32], has_side_effect=False](
        bitcast[DType.int32, 32](r1), z)
    var h = llvm_intrinsic["llvm.hexagon.V6.vconv.hf.qf32.128B", SIMD[DType.int32, 32], has_side_effect=False](
        q0.join(q1))
    return bitcast[DType.float16, 64](h)


@inline(.always)
def hmx_transpose32[o: Origin](dst: Pointer[Float32, MutUntrackedOrigin], ldd: Int, src: Pointer[Float32, o],
                       lds: Int):
    """One 32 x 32 fp32 block, dst[c][r] = src[r][c]: five rounds of pairwise interleave (maxmo/scripts/
    gdn_chunk_model.py checks the network). Builds the K^T operands of the HMX prefill kernels in vector registers."""
    var v = Array[SIMD[DType.float32, 32], 32](fill=SIMD[DType.float32, 32](0))
    comptime for r in range(32):
        v[r] = src.unsafe_load[width=32](r * lds)
    var nv = Array[SIMD[DType.float32, 32], 32](fill=SIMD[DType.float32, 32](0))
    comptime for rnd in range(5):
        comptime for i in range(16):
            var w = v[i].interleave(v[i + 16])
            nv[2 * i] = w.slice[32, offset=0]()
            nv[2 * i + 1] = w.slice[32, offset=32]()
        comptime for i in range(32):
            v[i] = nv[i]
    comptime for c in range(32):
        dst.unsafe_store(c * ldd, v[c])
