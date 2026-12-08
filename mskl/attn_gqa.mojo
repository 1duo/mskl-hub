"""Grouped-query attention for one decode token, plain schedule, and the K/V cache append (fp32 and fp16)."""

from qaic_std.target import npu_thread_idx
from std.ffi import external_call
from std.math import exp, sqrt
from std.memory import bitcast
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from model_gen import (ATTN_GATE_MODE, ATTN_GROUP, ATTN_KV_ELEMS, ATTN_QSTRIDE, ATTN_SCALE, CTX, HD, HVX_WORKERS,
                       KV_HEAD_PLANE, KV_LAYER_HALF, LAYERS, N_KV, N_Q, ROPE_HALF, SCHED_ATTN, T_LAYER0,
                       TABLE_PER_LAYER)
from tune import ATTN_K8, ATTN_K8_DMA, ATTN_V8
from prim_hvx import F, _sf_to_w, _vec_sigmoid


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_attn_f32(
    aout: Pointer[Float32, MutUntrackedOrigin],
    qbuf: Pointer[Float32, ImmUntrackedOrigin],
    kc: Pointer[Float32, ImmUntrackedOrigin],
    vc: Pointer[Float32, ImmUntrackedOrigin],
    scratch: Pointer[Float32, MutUntrackedOrigin],
    gate: Pointer[Float32, ImmUntrackedOrigin],
    kv_len: Int,
    window: Int,
) abi("C"):
    """GQA decode attention: N_Q query heads over N_KV kv heads (group N_Q/N_KV), head_dim HD,
    scale 1/sqrt(HD), softmax in fp32. `window` > 0 limits the read to the most recent
    `window` keys; 0 means full context. Gate mode 1 reads the per-element gate from
    the second half of each qbuf head (Qwen); mode 2 reads one scalar per head from
    `gate` (LFM3); mode 0 has no gate. kc/vc are [N_KV][CTX][HD]; scratch [N_Q][CTX];
    aout [N_Q][HD]."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var start = 0
    if window > 0 and kv_len > window:
        start = kv_len - window
    comptime NV = HD // 64
    for h in range(tid, N_Q, HVX_WORKERS):
        var kvh = h // ATTN_GROUP
        var kb = kc.unsafe_offset(kvh * KV_HEAD_PLANE)
        var vb = vc.unsafe_offset(kvh * KV_HEAD_PLANE)
        var sc = scratch.unsafe_offset(h * CTX)
        var qp = qbuf.unsafe_offset(h * ATTN_QSTRIDE)
        var q = Array[SIMD[F, 64], NV](fill=SIMD[F, 64](0))
        comptime for i in range(NV):
            q[i] = qp.unsafe_load[width=64](i * 64)
        var m = Float32(-3.0e38)
        for t in range(start, kv_len):
            var kr = kb.unsafe_offset(t * HD)
            var acc = q[0] * kr.unsafe_load[width=64](0)
            comptime if NV > 1:
                # Pair the products exactly like the original HD=256 kernel: the
                # summation tree, not just the math, is part of the reproducibility
                # contract for the production model's logits.
                acc = q[0] * kr.unsafe_load[width=64](0) + q[1] * kr.unsafe_load[width=64](64)
                comptime for i in range(2, NV, 2):
                    comptime if i + 1 < NV:
                        acc += q[i] * kr.unsafe_load[width=64](i * 64) + q[i + 1] * kr.unsafe_load[width=64]((i + 1) * 64)
                    else:
                        acc += q[i] * kr.unsafe_load[width=64](i * 64)
            var s = acc.reduce_add() * ATTN_SCALE
            sc[unsafe_offset=t] = s
            if s > m:
                m = s
        var denom = Float32(0)
        for t in range(start, kv_len):
            var e = exp(sc[unsafe_offset=t] - m)
            sc[unsafe_offset=t] = e
            denom += e
        var o = Array[SIMD[F, 64], NV](fill=SIMD[F, 64](0))
        for t in range(start, kv_len):
            var p = SIMD[F, 64](sc[unsafe_offset=t])
            var vr = vb.unsafe_offset(t * HD)
            comptime for i in range(NV):
                o[i] += p * vr.unsafe_load[width=64](i * 64)
        var inv = SIMD[F, 64](1.0 / denom)
        var ob = aout.unsafe_offset(h * HD)
        comptime for i in range(NV):
            var v = o[i] * inv
            comptime if ATTN_GATE_MODE == 1:
                v *= _vec_sigmoid(qp.unsafe_load[width=64](HD + i * 64))
            elif ATTN_GATE_MODE == 2:
                v *= _vec_sigmoid(SIMD[F, 64](gate[unsafe_offset=h]))
            ob.unsafe_store(i * 64, v)


@inline(.always)
def _kv8_store_v(vc: Pointer[Float32, MutUntrackedOrigin], vrow: Pointer[Float32, ImmUntrackedOrigin],
                 kvh: Int, pos: Int):
    """One V row -> the int8 V tile (per-key scale, 4-key words)."""
    var vt = vc.unsafe_bitcast[UInt8]().unsafe_offset(kvh * KV_HEAD_PLANE + (pos // 32) * 32 * HD)
    var vs = vc.unsafe_offset(KV_LAYER_HALF // 4 + kvh * CTX + pos)
    var amax = Float32(0)
    comptime for blk in range(HD // 32):
        amax = max(amax, abs(vrow.unsafe_load[width=32](blk * 32)).reduce_max())
    var inv = Float32(0) if amax == 0 else 127.0 / amax
    vs[unsafe_offset=0] = amax / 127.0
    comptime for blk in range(HD // 32):
        var xr = vrow.unsafe_load[width=32](blk * 32)
        var x = xr * SIMD[F, 32](inv)
        var c = (_sf_to_w(x + x.lt(0).select(SIMD[F, 32](-0.5), SIMD[F, 32](0.5))) + 128).cast[DType.uint8]()
        var vbase = vt.unsafe_offset(blk * 1024 + ((pos % 32) // 4) * 128 + pos % 4)
        comptime for d in range(32):
            vbase[unsafe_offset=d * 4] = c[d]
    comptime if ATTN_K8_DMA > 0:
        external_call["maxmo_dc_clean", NoneType](UInt32(Int(vt)), Int32(32 * HD))


@inline(.always)
def _kv8_store_k(kc: Pointer[Float32, MutUntrackedOrigin], krow: Pointer[Float32, ImmUntrackedOrigin],
                 kvh: Int, pos: Int):
    """One K row -> the int8 K tile (one per-32-dim-block scale, 4-dim words)."""
    var kb8 = kc.unsafe_bitcast[UInt8]()
    var tile = kb8.unsafe_offset(kvh * KV_HEAD_PLANE + (pos // 32) * 32 * HD)
    var ks = kc.unsafe_offset(KV_LAYER_HALF // 4 + kvh * CTX * (HD // 32) + (pos // 32) * HD + pos % 32)
    comptime for blk in range(HD // 32):
        var xr = krow.unsafe_load[width=32](blk * 32)
        var amax = abs(xr).reduce_max()
        var inv = Float32(0) if amax == 0 else 127.0 / amax
        var x = xr * SIMD[F, 32](inv)
        var c = _sf_to_w(x + x.lt(0).select(SIMD[F, 32](-0.5), SIMD[F, 32](0.5))) + 128
        var words = bitcast[DType.int32, 8](c.cast[DType.uint8]())
        var tw = tile.unsafe_bitcast[Int32]()
        comptime for gi in range(8):
            tw[unsafe_offset=(blk * 8 + gi) * 32 + pos % 32] = words[gi]
        ks[unsafe_offset=blk * 32] = amax / 127.0
    comptime if ATTN_K8_DMA > 0:
        external_call["maxmo_dc_clean", NoneType](UInt32(Int(tile)), Int32(32 * HD))


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_kv_append_f32(
    kc: Pointer[Float32, MutUntrackedOrigin],
    vc: Pointer[Float32, MutUntrackedOrigin],
    k: Pointer[Float32, ImmUntrackedOrigin],
    v: Pointer[Float32, ImmUntrackedOrigin],
    pos: Int,
) abi("C"):
    """Write this position's K,V ([2][256] each) into the [2][CTX][256] caches."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for kvh in range(tid, N_KV, HVX_WORKERS):
        comptime if ATTN_V8:
            # int8 V, per 32-key tile: [HD/32 dim blocks][8 key groups][32 dims][4 keys] uint8 (code + 128), so
            # one vector is 32 dims x 4 keys for vrmpybus against 4 weights. Scales as for ATTN_K8 K.
            _kv8_store_v(vc, v.unsafe_offset(kvh * HD), kvh, pos)
        else:
            var dv = vc.unsafe_offset((kvh * CTX + pos) * HD)
            for j in range(0, HD, 64):
                dv.unsafe_store(j, v.unsafe_load[width=64](kvh * HD + j))
        comptime if ATTN_K8:
            _kv8_store_k(kc, k.unsafe_offset(kvh * HD), kvh, pos)
        else:
            var dk = kc.unsafe_offset((kvh * CTX + pos) * HD)
            for j in range(0, HD, 64):
                dk.unsafe_store(j, k.unsafe_load[width=64](kvh * HD + j))


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_kv8_convert(
    table: Pointer[UInt32, ImmUntrackedOrigin],
    kv: Pointer[Float32, MutUntrackedOrigin],
    scratch: Pointer[Float32, MutUntrackedOrigin],
    pos_end: Int,
) abi("C"):
    """Rewrite the fp32 K/V rows [0, pos_end) in the int8 layouts the decode attention reads.

    Prefill attention needs fp32 rows, and the decode path with ATTN_K8/ATTN_V8 reads int8 tiles in the same
    slot.  The host calls this once after the last prefill chunk.  Rows are copied to scratch first: the int8
    destination aliases the fp32 cache in place, so quantizing directly would clobber rows not yet read.
    """
    comptime if not (ATTN_K8 or ATTN_V8):
        return
    var tid = Int(npu_thread_idx())
    if pos_end <= 0 or pos_end > CTX:
        return
    comptime half = KV_LAYER_HALF
    for l in range(LAYERS):
        var sched = table[unsafe_offset=T_LAYER0 + l * TABLE_PER_LAYER + 15]
        if (sched & 0xFF) != SCHED_ATTN:
            continue
        var kc = kv.unsafe_offset(Int(sched >> 8) * ATTN_KV_ELEMS)
        var vc = kc.unsafe_offset(half)
        if tid < HVX_WORKERS:
            for item in range(tid, N_KV * pos_end, HVX_WORKERS):
                var kvh = item // pos_end
                var pos = item - kvh * pos_end
                var row = (kvh * CTX + pos) * HD
                var dst = (kvh * pos_end + pos) * HD
                for j in range(0, HD, 64):
                    scratch.unsafe_store(dst + j, kc.unsafe_load[width=64](row + j))
                    scratch.unsafe_store(half + dst + j, vc.unsafe_load[width=64](row + j))
        external_call["npu_barrier", NoneType]()
        if tid < HVX_WORKERS:
            for item in range(tid, N_KV * pos_end, HVX_WORKERS):
                var kvh = item // pos_end
                var pos = item - kvh * pos_end
                var src = (kvh * pos_end + pos) * HD
                comptime if ATTN_K8:
                    _kv8_store_k(kc, scratch.unsafe_offset(src), kvh, pos)
                comptime if ATTN_V8:
                    _kv8_store_v(vc, scratch.unsafe_offset(half + src), kvh, pos)
        external_call["npu_barrier", NoneType]()


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_attn_f16(
    aout: Pointer[Float32, MutUntrackedOrigin],
    qbuf: Pointer[Float32, ImmUntrackedOrigin],
    kc: Pointer[Float16, ImmUntrackedOrigin],
    vc: Pointer[Float16, ImmUntrackedOrigin],
    scratch: Pointer[Float32, MutUntrackedOrigin],
    gate: Pointer[Float32, ImmUntrackedOrigin],
    kv_len: Int,
    window: Int,
) abi("C"):
    """Same GQA decode attention as maxmo_attn_f32, but K/V are stored fp16 and
    widened to fp32 for the dot product and the softmax. The summation tree and
    the softmax stay identical to the fp32 path; only the cache precision
    changes, which is the llama.cpp f16-KV default."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var start = 0
    if window > 0 and kv_len > window:
        start = kv_len - window
    comptime NV = HD // 64
    for h in range(tid, N_Q, HVX_WORKERS):
        var kvh = h // ATTN_GROUP
        var kb = kc.unsafe_offset(kvh * KV_HEAD_PLANE)
        var vb = vc.unsafe_offset(kvh * KV_HEAD_PLANE)
        var sc = scratch.unsafe_offset(h * CTX)
        var qp = qbuf.unsafe_offset(h * ATTN_QSTRIDE)
        var q = Array[SIMD[F, 64], NV](fill=SIMD[F, 64](0))
        comptime for i in range(NV):
            q[i] = qp.unsafe_load[width=64](i * 64)
        var m = Float32(-3.0e38)
        for t in range(start, kv_len):
            var kr = kb.unsafe_offset(t * HD)
            var acc = q[0] * kr.unsafe_load[width=64](0).cast[DType.float32]()
            comptime if NV > 1:
                # Keep the exact qk summation tree of the fp32 kernel so the
                # only numerical change is the fp16 cache itself.
                acc = (q[0] * kr.unsafe_load[width=64](0).cast[DType.float32]() +
                       q[1] * kr.unsafe_load[width=64](64).cast[DType.float32]())
                comptime for i in range(2, NV, 2):
                    comptime if i + 1 < NV:
                        acc += (q[i] * kr.unsafe_load[width=64](i * 64).cast[DType.float32]() +
                                q[i + 1] * kr.unsafe_load[width=64]((i + 1) * 64).cast[DType.float32]())
                    else:
                        acc += q[i] * kr.unsafe_load[width=64](i * 64).cast[DType.float32]()
            var s = acc.reduce_add() * ATTN_SCALE
            sc[unsafe_offset=t] = s
            if s > m:
                m = s
        var denom = Float32(0)
        for t in range(start, kv_len):
            var e = exp(sc[unsafe_offset=t] - m)
            sc[unsafe_offset=t] = e
            denom += e
        var o = Array[SIMD[F, 64], NV](fill=SIMD[F, 64](0))
        for t in range(start, kv_len):
            var p = SIMD[F, 64](sc[unsafe_offset=t])
            var vr = vb.unsafe_offset(t * HD)
            comptime for i in range(NV):
                o[i] += p * vr.unsafe_load[width=64](i * 64).cast[DType.float32]()
        var inv = SIMD[F, 64](1.0 / denom)
        var ob = aout.unsafe_offset(h * HD)
        comptime for i in range(NV):
            var v = o[i] * inv
            comptime if ATTN_GATE_MODE == 1:
                v *= _vec_sigmoid(qp.unsafe_load[width=64](HD + i * 64))
            elif ATTN_GATE_MODE == 2:
                v *= _vec_sigmoid(SIMD[F, 64](gate[unsafe_offset=h]))
            ob.unsafe_store(i * 64, v)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_kv_append_f16(
    kc: Pointer[Float16, MutUntrackedOrigin],
    vc: Pointer[Float16, MutUntrackedOrigin],
    k: Pointer[Float32, ImmUntrackedOrigin],
    v: Pointer[Float32, ImmUntrackedOrigin],
    pos: Int,
) abi("C"):
    """Write this position's K,V into the fp16 caches. The arena slot is still
    fp32-sized; K occupies the first N_KV*CTX*HD fp16 elements and V the next,
    so the second half of the old fp32 slot is simply unused."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for kvh in range(tid, N_KV, HVX_WORKERS):
        var dk = kc.unsafe_offset((kvh * CTX + pos) * HD)
        var dv = vc.unsafe_offset((kvh * CTX + pos) * HD)
        for j in range(0, HD, 64):
            dk.unsafe_store(j, k.unsafe_load[width=64](kvh * HD + j).cast[DType.float16]())
            dv.unsafe_store(j, v.unsafe_load[width=64](kvh * HD + j).cast[DType.float16]())


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_qk_rope_rows_f32(
    q: Pointer[Float32, MutUntrackedOrigin],
    ldq: Int,
    k: Pointer[Float32, MutUntrackedOrigin],
    ldk: Int,
    qn: Pointer[Float32, ImmUntrackedOrigin],
    kn: Pointer[Float32, ImmUntrackedOrigin],
    rope: Pointer[Float32, ImmUntrackedOrigin],
    pos0: Int,
    m: Int,
    eps: Float32,
) abi("C"):
    """Prefill q/k RMSNorm then RoPE, in place, for m rows at positions pos0 + r (q heads at stride ATTN_QSTRIDE
    inside a row, k heads at HD). Items (row, head) are split over the workers; per head the arithmetic is
    maxmo_rmsnorm_f32 then maxmo_rope_f32. `rope` is this layer's cos table ([CTX][ROPE_HALF], sin after it).
    One head's HD values stay in registers across the norm, the scale and the RoPE, so the row is read once and
    written once instead of once per pass."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    comptime NR = ROPE_HALF // 32
    comptime NV = HD // 32
    comptime assert NV >= 2 * NR and ROPE_HALF % 32 == 0, "RoPE rotates whole 32-lane vectors of the head"
    comptime HEADS = N_Q + N_KV
    for item in range(tid, m * HEADS, HVX_WORKERS):
        var r = item // HEADS
        var h = item - r * HEADS
        var is_q = h < N_Q
        var hp = q.unsafe_offset(r * ldq + h * ATTN_QSTRIDE) if is_q else k.unsafe_offset(r * ldk + (h - N_Q) * HD)
        var g = qn if is_q else kn
        var x = Array[SIMD[F, 32], NV](fill=SIMD[F, 32](0))
        var ss = SIMD[F, 32](0)
        comptime for i in range(NV):
            x[i] = hp.unsafe_load[width=32](i * 32)
            ss += x[i] * x[i]
        var inv = SIMD[F, 32](1.0 / sqrt(ss.reduce_add() / Float32(HD) + eps))
        comptime for i in range(NV):
            x[i] *= inv * g.unsafe_load[width=32](i * 32)
        var cs = rope.unsafe_offset((pos0 + r) * ROPE_HALF)
        var sn = cs.unsafe_offset(CTX * ROPE_HALF)
        comptime for j in range(NR):
            var c = cs.unsafe_load[width=32](j * 32)
            var s = sn.unsafe_load[width=32](j * 32)
            var x1 = x[j]
            var x2 = x[NR + j]
            x[j] = x1 * c - x2 * s
            x[NR + j] = x2 * c + x1 * s
        comptime for i in range(NV):
            hp.unsafe_store(i * 32, x[i])


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_kv_append_rows_f32(
    kc: Pointer[Float32, MutUntrackedOrigin],
    vc: Pointer[Float32, MutUntrackedOrigin],
    k: Pointer[Float32, ImmUntrackedOrigin],
    ldk: Int,
    v: Pointer[Float32, ImmUntrackedOrigin],
    ldv: Int,
    pos0: Int,
    m: Int,
) abi("C"):
    """Prefill K/V append (fp32 cache) for m rows at positions pos0 + r; items (row, kv head) split over workers."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for item in range(tid, m * N_KV, HVX_WORKERS):
        var r = item // N_KV
        var kvh = item - r * N_KV
        var dk = kc.unsafe_offset((kvh * CTX + pos0 + r) * HD)
        var dv = vc.unsafe_offset((kvh * CTX + pos0 + r) * HD)
        for j in range(0, HD, 64):
            dk.unsafe_store(j, k.unsafe_load[width=64](r * ldk + kvh * HD + j))
            dv.unsafe_store(j, v.unsafe_load[width=64](r * ldv + kvh * HD + j))
