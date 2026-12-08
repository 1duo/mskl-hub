"""Activation quantization: fp32 vector -> int8 packet with one scale per 32-element block, the input every
int8 GEMV reads. Numpy twin: maxmo/scripts/pack_i8.py."""

from qaic_std.target import npu_thread_idx
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from model_gen import ACT_STRIDE, HVX_WORKERS
from prim_hvx import F, _sf_to_w, _w_to_f32


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_quant_act(
    act: Pointer[UInt8, MutUntrackedOrigin],
    x: Pointer[Float32, ImmUntrackedOrigin],
    k: Int,
    two: Int,
    perm: Int,
) abi("C"):
    """Quantize x[k] (k % 128 == 0) into act: per 32-element block scale = amax/127, code = round-half-away(x*127/amax).
    One thread does it (K <= 3584 -> <= 112 blocks, a few microseconds); the caller's barrier publishes the result."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var nb = k // 32
    var codes = act.unsafe_bitcast[Int8]()
    var asc = act.unsafe_offset(k).unsafe_bitcast[Float32]()
    var s16 = act.unsafe_offset(k + 4 * nb).unsafe_bitcast[Int32]()
    for b in range(tid, nb, HVX_WORKERS):   # blocks are independent; the caller's barrier publishes all of them
        var v = x.unsafe_load[width=32](b * 32)
        var amax = abs(v).reduce_max()
        var inv = Float32(0)
        if amax > 0:
            inv = 127.0 / amax
        var r = v * SIMD[F, 32](inv)
        var ci = _sf_to_w(r + r.lt(SIMD[F, 32](0)).select(SIMD[F, 32](-0.5), SIMD[F, 32](0.5)))
        if perm != 0:
            # compact-q6_k order: word g (4 bytes) holds the 16-block's values 4j+g
            for s in range(2):
                for g in range(4):
                    for j in range(4):
                        codes[unsafe_offset=b * 32 + s * 16 + 4 * g + j] = Int8(ci[s * 16 + 4 * j + g])
        else:
            codes.unsafe_store(b * 32, ci.cast[DType.int8]())
        asc[unsafe_offset=b] = amax / 127.0
        s16[unsafe_offset=2 * b] = ci.slice[16, offset=0]().reduce_add()
        s16[unsafe_offset=2 * b + 1] = ci.slice[16, offset=16]().reduce_add()
        if two != 0:   # stage 2: the same rule applied to the residual x - code*scale, into the block ACT_STRIDE further on
            var res = v - _w_to_f32(ci) * SIMD[F, 32](amax / 127.0)
            var a2 = abs(res).reduce_max()
            var inv2 = Float32(0)
            if a2 > 0:
                inv2 = 127.0 / a2
            var r2 = res * SIMD[F, 32](inv2)
            var c2 = _sf_to_w(r2 + r2.lt(SIMD[F, 32](0)).select(SIMD[F, 32](-0.5), SIMD[F, 32](0.5)))
            var base2 = act.unsafe_offset(ACT_STRIDE)
            if perm != 0:
                var c2b = base2.unsafe_bitcast[Int8]()
                for s in range(2):
                    for g in range(4):
                        for j in range(4):
                            c2b[unsafe_offset=b * 32 + s * 16 + 4 * g + j] = Int8(c2[s * 16 + 4 * j + g])
            else:
                base2.unsafe_bitcast[Int8]().unsafe_store(b * 32, c2.cast[DType.int8]())
            base2.unsafe_offset(k).unsafe_bitcast[Float32]()[unsafe_offset=b] = a2 / 127.0
            var t16 = base2.unsafe_offset(k + 4 * nb).unsafe_bitcast[Int32]()
            t16[unsafe_offset=2 * b] = c2.slice[16, offset=0]().reduce_add()
            t16[unsafe_offset=2 * b + 1] = c2.slice[16, offset=16]().reduce_add()
