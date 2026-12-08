"""Grouped-query attention for one decode token, the fast schedule: one K/V load per kv head shared by its
query-head subgroup, scores and values staged through VTCM by DMA, optional int8 K/V with per-block scales,
and an fp16-KV variant. Tuned by the ATTN_* knobs."""

from compat_math import mskl_exp32
from qaic_std.target import npu_thread_idx
from std.ffi import external_call
from std.math import exp, iota
from std.memory import bitcast
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from std.sys.intrinsics import llvm_intrinsic
from model_gen import (ATTN_GATE_MODE, ATTN_GROUP, ATTN_QSTRIDE, ATTN_SCALE, CTX, HD, HVX_WORKERS, KV_LAYER_HALF,
                       N_KV, N_Q)
from tune import (
    ATTN_DMA, ATTN_K8, ATTN_K8_CHAINS, ATTN_K8_DMA, ATTN_K8_PF, ATTN_K8_TILES, ATTN_PF_BLOCK,
    ATTN_PF_ROWS, ATTN_QF, ATTN_QSPLIT, ATTN_V8, ATTN_VEC,
)
from prim_dma import _dma_buf, _dma_start, _dma_wait
from prim_hvx import (
    F, I32x32, _add_qf, _l2fetch_range, _mul_qf, _qf_to_sf, _sf_to_w, _splat_f, _vec_sigmoid, _vrmpy_acc,
    _w_to_f32,
)


comptime ATTN_TIMING = False   # profiling only: per-pass qtimer deltas after the scratch scores


@inline(.always)
def _mul_qf_hf(a: SIMD[DType.int32, 32], b: SIMD[DType.int32, 32]) -> SIMD[DType.int32, 64]:
    """64 fp16 x fp16 products as a qf32 vector pair (`vmpy.qf32.hf`, v73)."""
    return llvm_intrinsic["llvm.hexagon.V6.vmpy.qf32.hf.128B", SIMD[DType.int32, 64], has_side_effect=False](a, b)


@inline(.always)
def _vec_exp64(x: SIMD[F, 64]) -> SIMD[F, 64]:
    """64-lane vector exp; the qhmath intrinsic is 32-lane, so join two."""
    return mskl_exp32(x.slice[32, offset=0]()).join(
        mskl_exp32(x.slice[32, offset=32]()))


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_attn_f32_fast(
    aout: Pointer[Float32, MutUntrackedOrigin],
    qbuf: Pointer[Float32, ImmUntrackedOrigin],
    kc: Pointer[Float32, ImmUntrackedOrigin],
    vc: Pointer[Float32, ImmUntrackedOrigin],
    scratch: Pointer[Float32, MutUntrackedOrigin],
    gate: Pointer[Float32, ImmUntrackedOrigin],
    kv_len: Int,
    window: Int,
) abi("C"):
    """C entry (runtime test op)."""
    _attn_f32_fast(aout, qbuf, kc, vc, scratch, gate, kv_len, window)


@inline(.always)
def _attn_f32_fast(
    aout: Pointer[Float32, MutUntrackedOrigin],
    qbuf: Pointer[Float32, ImmUntrackedOrigin],
    kc: Pointer[Float32, ImmUntrackedOrigin],
    vc: Pointer[Float32, ImmUntrackedOrigin],
    scratch: Pointer[Float32, MutUntrackedOrigin],
    gate: Pointer[Float32, ImmUntrackedOrigin],
    kv_len: Int,
    window: Int,
):
    """Long-context GQA decode attention, same math as maxmo_attn_f32.

    Two changes make it suitable for 2K context:
      * a group of QGROUP query heads that share one KV head is processed
        together, so each K/V vector is loaded once per subgroup instead of
        once per query head (Qwen 2x, LFM3 4x fewer K/V loads);
      * the softmax exp pass is 64-lane vectorized instead of one scalar exp
        per score.

    The score pass keeps the fp32 summation tree and the max/exp/denom order of
    the original kernel, so the only numerical change is vector exp, which the
    logits/token gates measure.
    """
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var start = 0
    if window > 0 and kv_len > window:
        start = kv_len - window
    comptime NV = HD // 64
    # Qwen: group 4, HD 256 -> two q heads per subgroup (register budget).
    # LFM3: group 4, HD 128 -> all four q heads fit.
    comptime QGROUP = 4 if (HD <= 128 and ATTN_GROUP % 4 == 0) else (2 if ATTN_GROUP % 2 == 0 else 1)
    comptime SUBPER = ATTN_GROUP // QGROUP
    comptime NSUB = N_KV * SUBPER

    for sg in range(tid, NSUB, HVX_WORKERS):
        var kvh = sg // SUBPER
        var q0 = kvh * ATTN_GROUP + (sg % SUBPER) * QGROUP
        # Keep `kvh * CTX` explicit: it is the shared base for both planes and preserves the prior codegen.
        var kbase = kvh * CTX
        var kb = kc.unsafe_offset(kbase * HD)
        var vb = vc.unsafe_offset(kbase * HD)
        var q = Array[SIMD[F, 64], QGROUP * NV](fill=SIMD[F, 64](0))
        comptime for qg in range(QGROUP):
            var qp = qbuf.unsafe_offset((q0 + qg) * ATTN_QSTRIDE)
            comptime for i in range(NV):
                q[qg * NV + i] = qp.unsafe_load[width=64](i * 64)
        var m = Array[Float32, QGROUP](fill=Float32(-3.0e38))
        var denom = Array[Float32, QGROUP](fill=Float32(0))

        var _t0 = external_call["maxmo_qtimer", UInt64]()
        comptime if ATTN_K8:
            var t_k8 = start
            # int8 K score pass (layout in maxmo_kv_append_f32): q quantized per head to int8 (absmax/127), then
            # per 32-key tile HD/4 vrmpybus(K group vector, 4 q bytes) accumulate 32 int32 per-key dots with no
            # fold or tree. The +128 code offset is removed with sum(q) * 128, and the per-key K scale and the
            # per-head q scale are applied once per tile. Tiles are read straight from DDR with l2fetch (4 KiB).
            var kb8 = kc.unsafe_bitcast[UInt8]().unsafe_offset(kbase * HD)
            comptime NB = HD // 32
            var ksc = kc.unsafe_offset(KV_LAYER_HALF // 4 + kbase * NB)
            var qw = Array[Int32, QGROUP * (HD // 4)](fill=Int32(0))
            var qsc = Array[Float32, QGROUP](fill=Float32(0))
            var qsum = Array[Int32, QGROUP * NB](fill=Int32(0))
            comptime for qg in range(QGROUP):
                var qp = qbuf.unsafe_offset((q0 + qg) * ATTN_QSTRIDE)
                var amax = Float32(0)
                comptime for i in range(NV):
                    amax = max(amax, abs(qp.unsafe_load[width=64](i * 64)).reduce_max())
                var inv = Float32(0) if amax == 0 else 127.0 / amax
                qsc[qg] = amax / 127.0
                # Vector quantize: the HD int8 codes bitcast to HD/4 little-endian words are exactly the
                # 4-dims-per-word layout vrmpybus wants. (A scalar per-dim loop cost ~0.7 ms/token at ctx 32.)
                comptime for i in range(HD // 128):
                    var xa = qp.unsafe_load[width=64](i * 128) * SIMD[F, 64](inv)
                    var xb = qp.unsafe_load[width=64](i * 128 + 64) * SIMD[F, 64](inv)
                    var ca = (xa + xa.lt(0).select(SIMD[F, 64](-0.5), SIMD[F, 64](0.5))).cast[DType.int32]()
                    var cb = (xb + xb.lt(0).select(SIMD[F, 64](-0.5), SIMD[F, 64](0.5))).cast[DType.int32]()
                    comptime for b in range(2):
                        qsum[qg * NB + i * 4 + b] = ca.slice[32, offset=32 * b]().reduce_add() * 128
                        qsum[qg * NB + i * 4 + 2 + b] = cb.slice[32, offset=32 * b]().reduce_add() * 128
                    var words = bitcast[DType.int32, 32](ca.cast[DType.int8]().join(cb.cast[DType.int8]()))
                    comptime for g in range(32):
                        qw[qg * (HD // 4) + i * 32 + g] = words[g]
            var mv8 = Array[SIMD[F, 32], QGROUP](fill=SIMD[F, 32](-3.0e38))
            t_k8 = (start // 32) * 32   # tile-aligned; lanes before `start` (sliding window) are masked
            # KT tiles per iteration: every q word loaded from the stack feeds KT vrmpybus (the q words do not
            # fit the scalar register file, so with one tile each vrmpy waited on its own scalar load and the
            # loop issued one vrmpy per packet). Tiles past kv_len read in-arena bytes and are masked/not stored.
            comptime KT = ATTN_K8_TILES
            # ATTN_K8_DMA: stage ATTN_K8_DMA tiles (4 KiB codes each) per DMA into the worker's VTCM slots,
            # double-buffered, like ATTN_DMA does for f32 K. The scales stay in DDR (512 B/tile, L2-hinted).
            comptime KCH = ATTN_K8_DMA * 32   # keys per DMA chunk
            comptime assert ATTN_K8_DMA == 0 or ATTN_K8_DMA % KT == 0, "ATTN_K8_DMA must be a multiple of ATTN_K8_TILES"
            var kbuf8 = 0
            var chunk_end = t_k8
            comptime if ATTN_K8_DMA > 0:
                _dma_start(tid, 0, kb8.unsafe_offset(t_k8 * HD).unsafe_bitcast[UInt8](), min(KCH, kv_len - t_k8 + 31) // 32 * 32 * HD)
            while t_k8 < kv_len:
                var tile = kb8.unsafe_offset((t_k8 // 32) * 32 * HD)
                comptime if ATTN_K8_DMA > 0:
                    if t_k8 == chunk_end:
                        _ = _dma_wait()
                        var nxt = t_k8 + KCH
                        if nxt < kv_len:
                            _dma_start(tid, kbuf8 ^ 1, kb8.unsafe_offset(nxt * HD).unsafe_bitcast[UInt8](), min(KCH, kv_len - nxt + 31) // 32 * 32 * HD)
                        chunk_end = t_k8 + KCH
                        kbuf8 ^= 1
                    tile = _dma_buf(tid, kbuf8 ^ 1).unsafe_offset(((t_k8 - (chunk_end - KCH)) // 32) * 32 * HD)
                    if t_k8 + 32 < kv_len:
                        _l2fetch_range(ksc.unsafe_offset((t_k8 // 32 + 1) * HD).unsafe_bitcast[UInt8](), HD * 4)
                else:
                    # Hint ATTN_K8_PF tiles ahead (4 KiB each).
                    if t_k8 + 32 * (KT + ATTN_K8_PF - 1) < kv_len:
                        _l2fetch_range(tile.unsafe_offset(32 * HD * (KT + ATTN_K8_PF - 1)), 32 * HD * KT)
                var dots = Array[SIMD[F, 32], QGROUP * KT](fill=SIMD[F, 32](0))
                comptime for blk in range(NB):
                    # 8 dim groups (32 dims) share one per-key scale vector.
                    var accs = Array[I32x32, QGROUP * KT](fill=I32x32(0))
                    comptime if ATTN_K8_CHAINS == 2:
                        # Even/odd dim groups into separate accumulators: 8 independent vrmpy chains per block
                        # instead of 4, so the vrmpy accumulate latency overlaps.
                        var acc2 = Array[I32x32, QGROUP * KT](fill=I32x32(0))
                        comptime for gi in range(8):
                            comptime g = blk * 8 + gi
                            var kvv = Array[I32x32, KT](fill=I32x32(0))
                            comptime for u in range(KT):
                                kvv[u] = tile.unsafe_offset(u * 32 * HD + g * 128).unsafe_bitcast[Int32]().unsafe_load[width=32, alignment=128](0)
                            comptime for qg in range(QGROUP):
                                var qword = qw[qg * (HD // 4) + g]
                                comptime for u in range(KT):
                                    comptime if gi % 2 == 0:
                                        accs[qg * KT + u] = _vrmpy_acc(accs[qg * KT + u], kvv[u], qword)
                                    else:
                                        acc2[qg * KT + u] = _vrmpy_acc(acc2[qg * KT + u], kvv[u], qword)
                        comptime for j in range(QGROUP * KT):
                            accs[j] = accs[j] + acc2[j]
                    else:
                        comptime for gi in range(8):
                            comptime g = blk * 8 + gi
                            var kvv = Array[I32x32, KT](fill=I32x32(0))
                            comptime for u in range(KT):
                                kvv[u] = tile.unsafe_offset(u * 32 * HD + g * 128).unsafe_bitcast[Int32]().unsafe_load[width=32, alignment=128](0)
                            comptime for qg in range(QGROUP):
                                var qword = qw[qg * (HD // 4) + g]
                                comptime for u in range(KT):
                                    accs[qg * KT + u] = _vrmpy_acc(accs[qg * KT + u], kvv[u], qword)
                    comptime for u in range(KT):
                        var kscale = ksc.unsafe_offset((t_k8 // 32 + u) * HD + blk * 32).unsafe_load[width=32](0)
                        comptime for qg in range(QGROUP):
                            var d = _w_to_f32(accs[qg * KT + u] - I32x32(qsum[qg * NB + blk]))
                            dots[qg * KT + u] += d * kscale
                comptime for u in range(KT):
                    var tu = t_k8 + 32 * u
                    if tu < kv_len:
                        var lane = iota[DType.int32, 32]() + SIMD[DType.int32, 32](tu)
                        var valid = lane.lt(SIMD[DType.int32, 32](kv_len)) & lane.ge(SIMD[DType.int32, 32](start))
                        comptime for qg in range(QGROUP):
                            var s = dots[qg * KT + u] * SIMD[F, 32](qsc[qg] * ATTN_SCALE)
                            s = valid.select(s, SIMD[F, 32](-3.0e38))
                            scratch.unsafe_offset((q0 + qg) * CTX + tu).unsafe_store[width=32](0, s)
                            mv8[qg] = max(mv8[qg], s)
                t_k8 += 32 * KT
            comptime for qg in range(QGROUP):
                m[qg] = mv8[qg].reduce_max()
        # Pass 1: scores. One K load per t, shared by the subgroup's q heads.
        # Keep a small L2 window ahead of the serial 128-byte loads; without it
        # the K stream runs at direct-load latency (~3-6 GB/s) instead of the
        # ~25 GB/s an L2-resident stream reaches.
        # ATTN_PF_ROWS rows ahead, issued as one ATTN_PF_BLOCK-row hint every ATTN_PF_BLOCK rows
        # (defaults 16/1 are the shipped one-row-per-step stream).
        var t_vec = kv_len if ATTN_K8 else start   # the int8 pass above scored every key
        comptime if ATTN_VEC:
            # 32 keys per block: each key's 64-lane product is folded to 32 lanes and parked, then a
            # deinterleave-add tree turns the 32 partial vectors into one vector of 32 scores. That
            # replaces 32 horizontal reductions, 32 scalar stores and 32 scalar max compares per
            # query head with ~31 shuffles + 31 adds and one vector store/max.
            var mv = Array[SIMD[F, 32], QGROUP](fill=SIMD[F, 32](-3.0e38))
            # ATTN_DMA: K rows are staged into this worker's VTCM DMA slots 32 keys (16 KiB at HD=128) at a
            # time, double-buffered, so the score loads hit VTCM instead of waiting on DDR one 512 B row
            # at a time. Slots 0/1 are reused by the GEMVs only between barriers, never during attention.
            comptime KTILE = 32 * HD * 4
            var kbuf = 0
            comptime if ATTN_DMA:
                if t_vec + 32 <= kv_len:
                    _dma_start(tid, 0, kb.unsafe_offset(t_vec * HD).unsafe_bitcast[UInt8](), KTILE)
            while ATTN_QSPLIT > 1 and t_vec + 32 <= kv_len:
                # Same math as the loop below, but the subgroup's QGROUP heads are processed in ATTN_QSPLIT
                # passes over the VTCM tile, so each pass keeps only QGROUP/ATTN_QSPLIT heads' Q vectors live.
                # With all 4 heads (16 Q vectors) plus the partials, the compiler reloaded Q from the stack on
                # every key (16 of 43 packets per key).
                comptime HPP = QGROUP // ATTN_QSPLIT
                var ktile = kb.unsafe_offset(t_vec * HD)
                comptime if ATTN_DMA:
                    _ = _dma_wait()
                    if t_vec + 64 <= kv_len:
                        _dma_start(tid, kbuf ^ 1, kb.unsafe_offset((t_vec + 32) * HD).unsafe_bitcast[UInt8](), KTILE)
                    ktile = _dma_buf(tid, kbuf).unsafe_bitcast[Float32]()
                comptime for hp in range(ATTN_QSPLIT):
                    var qs = Array[SIMD[F, 64], HPP * NV](fill=SIMD[F, 64](0))
                    comptime for h in range(HPP):
                        var qp = qbuf.unsafe_offset((q0 + hp * HPP + h) * ATTN_QSTRIDE)
                        comptime for i in range(NV):
                            qs[h * NV + i] = qp.unsafe_load[width=64](i * 64)
                    var part = Array[SIMD[F, 32], HPP * 32](fill=SIMD[F, 32](0))
                    for j in range(32):
                        var kr = ktile.unsafe_offset(j * HD)
                        var kvec = Array[SIMD[F, 64], NV](fill=SIMD[F, 64](0))
                        comptime for i in range(NV):
                            kvec[i] = kr.unsafe_load[width=64](i * 64)
                        comptime for h in range(HPP):
                            var accq = I32x32(0)
                            comptime for i in range(NV):
                                var qv = bitcast[DType.int32, 64](qs[h * NV + i])
                                var kv = bitcast[DType.int32, 64](kvec[i])
                                accq = _add_qf(accq, _mul_qf(qv.slice[32, offset=0](), kv.slice[32, offset=0]()))
                                accq = _add_qf(accq, _mul_qf(qv.slice[32, offset=32](), kv.slice[32, offset=32]()))
                            part[h * 32 + j] = bitcast[F, 32](_qf_to_sf(accq))
                    comptime for h in range(HPP):
                        comptime for lvl in range(5):
                            comptime half = 16 >> lvl
                            comptime for i in range(half):
                                var pr = part[h * 32 + 2 * i].join(part[h * 32 + 2 * i + 1]).deinterleave()
                                part[h * 32 + i] = pr[0] + pr[1]
                        var s = part[h * 32] * SIMD[F, 32](ATTN_SCALE)
                        scratch.unsafe_offset((q0 + hp * HPP + h) * CTX + t_vec).unsafe_store[width=32](0, s)
                        mv[hp * HPP + h] = max(mv[hp * HPP + h], s)
                t_vec += 32
                kbuf ^= 1
            while t_vec + 32 <= kv_len:
                var part = Array[SIMD[F, 32], QGROUP * 32](fill=SIMD[F, 32](0))
                var ktile = kb.unsafe_offset(t_vec * HD)
                comptime if ATTN_DMA:
                    _ = _dma_wait()
                    if t_vec + 64 <= kv_len:
                        _dma_start(tid, kbuf ^ 1, kb.unsafe_offset((t_vec + 32) * HD).unsafe_bitcast[UInt8](), KTILE)
                    ktile = _dma_buf(tid, kbuf).unsafe_bitcast[Float32]()
                for j in range(32):
                    var t = t_vec + j
                    comptime if not ATTN_DMA:
                        if t + ATTN_PF_ROWS < kv_len:
                            _l2fetch_range(kb.unsafe_offset((t + ATTN_PF_ROWS) * HD).unsafe_bitcast[UInt8](), HD * 4)
                    var kr = ktile.unsafe_offset(j * HD)
                    var kvec = Array[SIMD[F, 64], NV](fill=SIMD[F, 64](0))
                    comptime for i in range(NV):
                        kvec[i] = kr.unsafe_load[width=64](i * 64)
                    comptime if ATTN_QF:
                        # qf32 products and sums over the head dim; one qf32->sf convert per key.
                        comptime for qg in range(QGROUP):
                            var accq = I32x32(0)
                            comptime for i in range(NV):
                                var qv = bitcast[DType.int32, 64](q[qg * NV + i])
                                var kv = bitcast[DType.int32, 64](kvec[i])
                                accq = _add_qf(accq, _mul_qf(qv.slice[32, offset=0](), kv.slice[32, offset=0]()))
                                accq = _add_qf(accq, _mul_qf(qv.slice[32, offset=32](), kv.slice[32, offset=32]()))
                            part[qg * 32 + j] = bitcast[F, 32](_qf_to_sf(accq))
                    else:
                        comptime for qg in range(QGROUP):
                            var acc = q[qg * NV] * kvec[0]
                            comptime for i in range(1, NV):
                                acc += q[qg * NV + i] * kvec[i]
                            part[qg * 32 + j] = acc.slice[32, offset=0]() + acc.slice[32, offset=32]()
                comptime for qg in range(QGROUP):
                    # Fully unrolled tree (comptime) so the 31 partials stay in registers; the runtime
                    # `while` version spilled them to the stack and reloaded every level.
                    comptime for lvl in range(5):
                        comptime half = 16 >> lvl
                        comptime for i in range(half):
                            var pr = part[qg * 32 + 2 * i].join(part[qg * 32 + 2 * i + 1]).deinterleave()
                            part[qg * 32 + i] = pr[0] + pr[1]
                    var s = part[qg * 32] * SIMD[F, 32](ATTN_SCALE)
                    scratch.unsafe_offset((q0 + qg) * CTX + t_vec).unsafe_store[width=32](0, s)
                    mv[qg] = max(mv[qg], s)
                t_vec += 32
                kbuf ^= 1
            comptime for qg in range(QGROUP):
                m[qg] = max(m[qg], mv[qg].reduce_max())
        for t in range(t_vec, kv_len):
            if (t - start) % ATTN_PF_BLOCK == 0 and t + ATTN_PF_ROWS < kv_len:
                _l2fetch_range(kb.unsafe_offset((t + ATTN_PF_ROWS) * HD).unsafe_bitcast[UInt8](),
                               min(ATTN_PF_BLOCK, kv_len - t - ATTN_PF_ROWS) * HD * 4)
            var kr = kb.unsafe_offset(t * HD)
            var kvec = Array[SIMD[F, 64], NV](fill=SIMD[F, 64](0))
            comptime for i in range(NV):
                kvec[i] = kr.unsafe_load[width=64](i * 64)
            comptime for qg in range(QGROUP):
                var base = qg * NV
                var acc = q[base] * kvec[0]
                comptime if NV > 1:
                    acc = q[base] * kvec[0] + q[base + 1] * kvec[1]
                    comptime for i in range(2, NV, 2):
                        comptime if i + 1 < NV:
                            acc += q[base + i] * kvec[i] + q[base + i + 1] * kvec[i + 1]
                        else:
                            acc += q[base + i] * kvec[i]
                var s = acc.reduce_add() * ATTN_SCALE
                scratch.unsafe_offset((q0 + qg) * CTX)[unsafe_offset=t] = s
                if s > m[qg]:
                    m[qg] = s

        var _t1 = external_call["maxmo_qtimer", UInt64]()
        # Pass 2: vector exp + denominator, 64 scores at a time (ATTN_V8 fuses it into the value pass).
        comptime for qg in range(0 if ATTN_V8 else QGROUP):
            var sc = scratch.unsafe_offset((q0 + qg) * CTX)
            var sumv = SIMD[F, 64](0)
            var t = start
            while t + 64 <= kv_len:
                var sv = sc.unsafe_offset(t).unsafe_load[width=64](0) - SIMD[F, 64](m[qg])
                var ev = _vec_exp64(sv)
                sc.unsafe_offset(t).unsafe_store[width=64](0, ev)
                sumv += ev
                t += 64
            var d = sumv.reduce_add()
            while t < kv_len:
                var e = exp(sc[unsafe_offset=t] - m[qg])
                sc[unsafe_offset=t] = e
                d += e
                t += 1
            denom[qg] = d

        var _t2 = external_call["maxmo_qtimer", UInt64]()
        # Pass 3: value accumulation. One V load per t, shared by the subgroup.
        var o = Array[SIMD[F, 64], QGROUP * NV](fill=SIMD[F, 64](0))
        var t_v = start
        comptime if ATTN_V8:
            # int8 V (layout in maxmo_kv_append_f32): per 32-key tile and 32-dim block the weights
            # w = p * vscale[key] are quantized to int8 (0..127, tile max), packed 4 keys per word, and 8
            # vrmpybus(V group vector = 32 dims x 4 keys, 4 weights) give the block's 32 dim lanes. The +128
            # code offset is removed with 128 * sum(w codes). Lanes outside [start, kv_len) get weight 0.
            comptime NBV = HD // 32
            var vb8 = vc.unsafe_bitcast[UInt8]().unsafe_offset(kbase * HD)
            var vsc = vc.unsafe_offset(KV_LAYER_HALF // 4 + kbase)
            # The exp pass leaves e = exp(s - m) in (0, 1] in scratch, so w = e * vscale <= max vscale: one
            # weight scale per head (max V scale over the window) needs no per-tile max, and the int32
            # accumulators stay exact (|acc| <= 2047 * 127 * 255). The weights are quantized once per tile and
            # reused by all NBV dim blocks; the offset term 128 * sum(w codes) is the same for every block.
            var t0 = (start // 32) * 32
            var smax = SIMD[F, 32](0)
            var tt0 = t0
            while tt0 < kv_len:
                smax = max(smax, vsc.unsafe_offset(tt0).unsafe_load[width=32](0))
                tt0 += 32
            var mx = smax.reduce_max()
            var wmul = 127.0 / max(mx, Float32(1.0e-30))
            var wsc = mx / 127.0
            # Weight codes go through a small stack buffer so the vrmpybus scalar operand is a plain word
            # load (extracting a word from a vector register costs far more than a scalar load).
            var wbuf = Array[Int32, QGROUP * 8](fill=Int32(0))
            var accs = Array[I32x32, QGROUP * NBV](fill=I32x32(0))
            var wsum = Array[I32x32, QGROUP](fill=I32x32(0))
            var dsum = Array[SIMD[F, 32], QGROUP](fill=SIMD[F, 32](0))
            var t = t0
            # Same VTCM DMA staging as the int8 K pass (ATTN_K8_DMA tiles per chunk, double-buffered).
            comptime VCH = ATTN_K8_DMA * 32
            var vbuf8 = 0
            var vchunk_end = t
            comptime if ATTN_K8_DMA > 0:
                _dma_start(tid, 0, vb8.unsafe_offset(t * HD).unsafe_bitcast[UInt8](), min(VCH, kv_len - t + 31) // 32 * 32 * HD)
            while t < kv_len:
                var tile = vb8.unsafe_offset((t // 32) * 32 * HD)
                comptime if ATTN_K8_DMA > 0:
                    if t == vchunk_end:
                        _ = _dma_wait()
                        var nxt = t + VCH
                        if nxt < kv_len:
                            _dma_start(tid, vbuf8 ^ 1, vb8.unsafe_offset(nxt * HD).unsafe_bitcast[UInt8](), min(VCH, kv_len - nxt + 31) // 32 * 32 * HD)
                        vchunk_end = t + VCH
                        vbuf8 ^= 1
                    tile = _dma_buf(tid, vbuf8 ^ 1).unsafe_offset(((t - (vchunk_end - VCH)) // 32) * 32 * HD)
                else:
                    if t + 32 * ATTN_K8_PF < kv_len:
                        _l2fetch_range(tile.unsafe_offset(32 * HD * ATTN_K8_PF), 32 * HD)
                var vs = vsc.unsafe_offset(t).unsafe_load[width=32](0) * SIMD[F, 32](wmul)
                var edge = t < start or t + 32 > kv_len
                var lane = iota[DType.int32, 32]() + SIMD[DType.int32, 32](t)
                var valid = lane.lt(SIMD[DType.int32, 32](kv_len)) & lane.ge(SIMD[DType.int32, 32](start))
                comptime for qg in range(QGROUP):
                    # Fused exp pass: e = exp(s - m) straight from the scores (one scratch read, no write-back).
                    var p = mskl_exp32(
                        scratch.unsafe_offset((q0 + qg) * CTX + t).unsafe_load[width=32](0) - SIMD[F, 32](m[qg]))
                    if edge:
                        p = valid.select(p, SIMD[F, 32](0))
                    dsum[qg] += p
                    # Not the x + 2^23 bit trick: the HVX float add is lowered through qf32 and the result was
                    # not the IEEE-rounded value (gates failed, layer-1 cosine 0.937).
                    var wq = _sf_to_w(p * vs + SIMD[F, 32](0.5))
                    wsum[qg] += wq
                    var words = bitcast[DType.int32, 8](wq.cast[DType.int8]())
                    comptime for kg in range(8):
                        wbuf[qg * 8 + kg] = words[kg]
                comptime for blk in range(NBV):
                    comptime for kg in range(8):
                        var vv = tile.unsafe_offset(blk * 1024 + kg * 128).unsafe_bitcast[Int32]().unsafe_load[width=32, alignment=128](0)
                        comptime for qg in range(QGROUP):
                            accs[qg * NBV + blk] = _vrmpy_acc(accs[qg * NBV + blk], vv, wbuf[qg * 8 + kg])
                t += 32
            comptime for qg in range(QGROUP):
                denom[qg] = dsum[qg].reduce_add()
                var off = I32x32(wsum[qg].reduce_add() * 128)
                comptime for i in range(NV):
                    var lo = _w_to_f32(accs[qg * NBV + 2 * i] - off) * SIMD[F, 32](wsc)
                    var hi = _w_to_f32(accs[qg * NBV + 2 * i + 1] - off) * SIMD[F, 32](wsc)
                    o[qg * NV + i] = lo.join(hi)
            t_v = kv_len
        elif ATTN_QF:
            # qf32 accumulators (as in the GEMV): p * v and the running sum stay in qf32, converting
            # to IEEE once per head instead of after every multiply and add.
            comptime NV32 = HD // 32
            var oq = Array[I32x32, QGROUP * NV32](fill=I32x32(0))
            comptime VTILE = 32 * HD * 4
            var vbuf = 0
            var t = start
            comptime if ATTN_DMA:
                # Same double-buffered VTCM staging as the score pass, for whole 32-key V tiles.
                if t + 32 <= kv_len:
                    _dma_start(tid, 0, vb.unsafe_offset(t * HD).unsafe_bitcast[UInt8](), VTILE)
                while t + 32 <= kv_len:
                    _ = _dma_wait()
                    if t + 64 <= kv_len:
                        _dma_start(tid, vbuf ^ 1, vb.unsafe_offset((t + 32) * HD).unsafe_bitcast[UInt8](), VTILE)
                    var vt = _dma_buf(tid, vbuf).unsafe_bitcast[Int32]()
                    for j in range(32):
                        var vr = vt.unsafe_offset(j * HD)
                        var vv = Array[I32x32, NV32](fill=I32x32(0))
                        comptime for i in range(NV32):
                            vv[i] = vr.unsafe_load[width=32, alignment=128](i * 32)
                        comptime for qg in range(QGROUP):
                            var p = _splat_f(scratch.unsafe_offset((q0 + qg) * CTX)[unsafe_offset=t + j])
                            comptime for i in range(NV32):
                                oq[qg * NV32 + i] = _add_qf(oq[qg * NV32 + i], _mul_qf(p, vv[i]))
                    t += 32
                    vbuf ^= 1
            for tt in range(t, kv_len):
                if tt + ATTN_PF_ROWS < kv_len:
                    _l2fetch_range(vb.unsafe_offset((tt + ATTN_PF_ROWS) * HD).unsafe_bitcast[UInt8](), HD * 4)
                var vr = vb.unsafe_offset(tt * HD).unsafe_bitcast[Int32]()
                var vv = Array[I32x32, NV32](fill=I32x32(0))
                comptime for i in range(NV32):
                    vv[i] = vr.unsafe_load[width=32, alignment=128](i * 32)
                comptime for qg in range(QGROUP):
                    var p = _splat_f(scratch.unsafe_offset((q0 + qg) * CTX)[unsafe_offset=tt])
                    comptime for i in range(NV32):
                        oq[qg * NV32 + i] = _add_qf(oq[qg * NV32 + i], _mul_qf(p, vv[i]))
            comptime for qg in range(QGROUP):
                comptime for i in range(NV):
                    var lo = bitcast[F, 32](_qf_to_sf(oq[qg * NV32 + 2 * i]))
                    var hi = bitcast[F, 32](_qf_to_sf(oq[qg * NV32 + 2 * i + 1]))
                    o[qg * NV + i] = lo.join(hi)
            t_v = kv_len
        for t in range(t_v, kv_len):
            if (t - start) % ATTN_PF_BLOCK == 0 and t + ATTN_PF_ROWS < kv_len:
                _l2fetch_range(vb.unsafe_offset((t + ATTN_PF_ROWS) * HD).unsafe_bitcast[UInt8](),
                               min(ATTN_PF_BLOCK, kv_len - t - ATTN_PF_ROWS) * HD * 4)
            var vr = vb.unsafe_offset(t * HD)
            var vvec = Array[SIMD[F, 64], NV](fill=SIMD[F, 64](0))
            comptime for i in range(NV):
                vvec[i] = vr.unsafe_load[width=64](i * 64)
            comptime for qg in range(QGROUP):
                var p = SIMD[F, 64](scratch.unsafe_offset((q0 + qg) * CTX)[unsafe_offset=t])
                comptime for i in range(NV):
                    o[qg * NV + i] += p * vvec[i]

        comptime if ATTN_TIMING:
            var _t3 = external_call["maxmo_qtimer", UInt64]()
            var tm = scratch.unsafe_offset(N_Q * CTX).unsafe_bitcast[UInt64]()
            tm[unsafe_offset=sg * 3 + 0] += _t1 - _t0
            tm[unsafe_offset=sg * 3 + 1] += _t2 - _t1
            tm[unsafe_offset=sg * 3 + 2] += _t3 - _t2
        comptime for qg in range(QGROUP):
            var inv = SIMD[F, 64](1.0 / denom[qg])
            var ob = aout.unsafe_offset((q0 + qg) * HD)
            var qp = qbuf.unsafe_offset((q0 + qg) * ATTN_QSTRIDE)
            comptime for i in range(NV):
                var v = o[qg * NV + i] * inv
                comptime if ATTN_GATE_MODE == 1:
                    v *= _vec_sigmoid(qp.unsafe_load[width=64](HD + i * 64))
                elif ATTN_GATE_MODE == 2:
                    v *= _vec_sigmoid(SIMD[F, 64](gate[unsafe_offset=q0 + qg]))
                ob.unsafe_store(i * 64, v)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_attn_f16_fast(
    aout: Pointer[Float32, MutUntrackedOrigin],
    qbuf: Pointer[Float32, ImmUntrackedOrigin],
    kc: Pointer[Float16, ImmUntrackedOrigin],
    vc: Pointer[Float16, ImmUntrackedOrigin],
    scratch: Pointer[Float32, MutUntrackedOrigin],
    gate: Pointer[Float32, ImmUntrackedOrigin],
    kv_len: Int,
    window: Int,
) abi("C"):
    """Long-context GQA attention over an fp16 K/V cache (KV_F16).

    Same structure as maxmo_attn_f32_fast with ATTN_VEC/ATTN_QF/ATTN_DMA: 32-key tiles staged into VTCM by
    DMA (8 KiB each at HD=128, half the fp32 bytes), scores folded with the unrolled deinterleave tree, exp in
    fp32 and the value pass accumulated in qf32. Score products use the native fp16 x fp16 -> qf32
    `vmpy.qf32.hf` (64 products per instruction; the pair's lane order is irrelevant to the sum) instead of
    widening K to fp32 first, which is why the old widen-first fp16 kernel measured neutral. Q is rounded to
    fp16 once per head; the arena slot stays fp32-sized (maxmo_kv_append_f16)."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var start = 0
    if window > 0 and kv_len > window:
        start = kv_len - window
    comptime NH = HD // 64
    comptime NV32 = HD // 32
    comptime QGROUP = 4 if (HD <= 128 and ATTN_GROUP % 4 == 0) else (2 if ATTN_GROUP % 2 == 0 else 1)
    comptime SUBPER = ATTN_GROUP // QGROUP
    comptime NSUB = N_KV * SUBPER
    comptime TILE = 32 * HD * 2

    for sg in range(tid, NSUB, HVX_WORKERS):
        var kvh = sg // SUBPER
        var q0 = kvh * ATTN_GROUP + (sg % SUBPER) * QGROUP
        # Keep `kvh * CTX` explicit: it is the shared base for both planes and preserves the prior codegen.
        var kbase = kvh * CTX
        var kb = kc.unsafe_offset(kbase * HD)
        var vb = vc.unsafe_offset(kbase * HD)
        var qh = Array[SIMD[DType.int32, 32], QGROUP * NH](fill=SIMD[DType.int32, 32](0))
        comptime for qg in range(QGROUP):
            var qp = qbuf.unsafe_offset((q0 + qg) * ATTN_QSTRIDE)
            comptime for i in range(NH):
                qh[qg * NH + i] = bitcast[DType.int32, 32](qp.unsafe_load[width=64](i * 64).cast[DType.float16]())
        var m = Array[Float32, QGROUP](fill=Float32(-3.0e38))
        var denom = Array[Float32, QGROUP](fill=Float32(0))

        # Pass 1: scores, 32 keys per DMA tile.
        var mv = Array[SIMD[F, 32], QGROUP](fill=SIMD[F, 32](-3.0e38))
        var t_vec = start
        var kbuf = 0
        if t_vec + 32 <= kv_len:
            _dma_start(tid, 0, kb.unsafe_offset(t_vec * HD).unsafe_bitcast[UInt8](), TILE)
        while t_vec + 32 <= kv_len:
            _ = _dma_wait()
            if t_vec + 64 <= kv_len:
                _dma_start(tid, kbuf ^ 1, kb.unsafe_offset((t_vec + 32) * HD).unsafe_bitcast[UInt8](), TILE)
            var kt = _dma_buf(tid, kbuf).unsafe_bitcast[Int32]()
            var part = Array[SIMD[F, 32], QGROUP * 32](fill=SIMD[F, 32](0))
            for j in range(32):
                var kr = kt.unsafe_offset(j * (HD // 2))
                var kv = Array[SIMD[DType.int32, 32], NH](fill=SIMD[DType.int32, 32](0))
                comptime for i in range(NH):
                    kv[i] = kr.unsafe_load[width=32, alignment=128](i * 32)
                comptime for qg in range(QGROUP):
                    var acc = I32x32(0)
                    comptime for i in range(NH):
                        var pr = _mul_qf_hf(qh[qg * NH + i], kv[i])
                        acc = _add_qf(acc, _add_qf(pr.slice[32, offset=0](), pr.slice[32, offset=32]()))
                    part[qg * 32 + j] = bitcast[F, 32](_qf_to_sf(acc))
            comptime for qg in range(QGROUP):
                comptime for lvl in range(5):
                    comptime half = 16 >> lvl
                    comptime for i in range(half):
                        var pr = part[qg * 32 + 2 * i].join(part[qg * 32 + 2 * i + 1]).deinterleave()
                        part[qg * 32 + i] = pr[0] + pr[1]
                var s = part[qg * 32] * SIMD[F, 32](ATTN_SCALE)
                scratch.unsafe_offset((q0 + qg) * CTX + t_vec).unsafe_store[width=32](0, s)
                mv[qg] = max(mv[qg], s)
            t_vec += 32
            kbuf ^= 1
        comptime for qg in range(QGROUP):
            m[qg] = max(m[qg], mv[qg].reduce_max())
        for t in range(t_vec, kv_len):
            var kr = kb.unsafe_offset(t * HD)
            comptime for qg in range(QGROUP):
                var qp = qbuf.unsafe_offset((q0 + qg) * ATTN_QSTRIDE)
                var acc = SIMD[F, 64](0)
                comptime for i in range(NH):
                    acc += qp.unsafe_load[width=64](i * 64) * kr.unsafe_load[width=64](i * 64).cast[DType.float32]()
                var s = acc.reduce_add() * ATTN_SCALE
                scratch.unsafe_offset((q0 + qg) * CTX)[unsafe_offset=t] = s
                if s > m[qg]:
                    m[qg] = s

        # Pass 2: vector exp + denominator.
        comptime for qg in range(QGROUP):
            var sc = scratch.unsafe_offset((q0 + qg) * CTX)
            var sumv = SIMD[F, 64](0)
            var t = start
            while t + 64 <= kv_len:
                var sv = sc.unsafe_offset(t).unsafe_load[width=64](0) - SIMD[F, 64](m[qg])
                var ev = _vec_exp64(sv)
                sc.unsafe_offset(t).unsafe_store[width=64](0, ev)
                sumv += ev
                t += 64
            var d = sumv.reduce_add()
            while t < kv_len:
                var e = exp(sc[unsafe_offset=t] - m[qg])
                sc[unsafe_offset=t] = e
                d += e
                t += 1
            denom[qg] = d

        # Pass 3: value accumulation in qf32; V widened to fp32 once per row so p keeps fp32 precision.
        var oq = Array[I32x32, QGROUP * NV32](fill=I32x32(0))
        var tv = start
        var vbuf = 0
        if tv + 32 <= kv_len:
            _dma_start(tid, 0, vb.unsafe_offset(tv * HD).unsafe_bitcast[UInt8](), TILE)
        while tv + 32 <= kv_len:
            _ = _dma_wait()
            if tv + 64 <= kv_len:
                _dma_start(tid, vbuf ^ 1, vb.unsafe_offset((tv + 32) * HD).unsafe_bitcast[UInt8](), TILE)
            var vt = _dma_buf(tid, vbuf).unsafe_bitcast[Float16]()
            for j in range(32):
                var vr = vt.unsafe_offset(j * HD)
                var vv = Array[I32x32, NV32](fill=I32x32(0))
                comptime for i in range(NH):
                    var w = vr.unsafe_load[width=64, alignment=128](i * 64).cast[DType.float32]()
                    vv[2 * i] = bitcast[DType.int32, 32](w.slice[32, offset=0]())
                    vv[2 * i + 1] = bitcast[DType.int32, 32](w.slice[32, offset=32]())
                comptime for qg in range(QGROUP):
                    var p = _splat_f(scratch.unsafe_offset((q0 + qg) * CTX)[unsafe_offset=tv + j])
                    comptime for i in range(NV32):
                        oq[qg * NV32 + i] = _add_qf(oq[qg * NV32 + i], _mul_qf(p, vv[i]))
            tv += 32
            vbuf ^= 1
        for tt in range(tv, kv_len):
            var vr = vb.unsafe_offset(tt * HD)
            comptime for qg in range(QGROUP):
                var p = _splat_f(scratch.unsafe_offset((q0 + qg) * CTX)[unsafe_offset=tt])
                comptime for i in range(NH):
                    var w = vr.unsafe_load[width=64](i * 64).cast[DType.float32]()
                    oq[qg * NV32 + 2 * i] = _add_qf(oq[qg * NV32 + 2 * i], _mul_qf(p, bitcast[DType.int32, 32](w.slice[32, offset=0]())))
                    oq[qg * NV32 + 2 * i + 1] = _add_qf(oq[qg * NV32 + 2 * i + 1], _mul_qf(p, bitcast[DType.int32, 32](w.slice[32, offset=32]())))

        comptime for qg in range(QGROUP):
            var inv = SIMD[F, 64](1.0 / denom[qg])
            var ob = aout.unsafe_offset((q0 + qg) * HD)
            var qp = qbuf.unsafe_offset((q0 + qg) * ATTN_QSTRIDE)
            comptime for i in range(NH):
                var lo = bitcast[F, 32](_qf_to_sf(oq[qg * NV32 + 2 * i]))
                var hi = bitcast[F, 32](_qf_to_sf(oq[qg * NV32 + 2 * i + 1]))
                var v = lo.join(hi) * inv
                comptime if ATTN_GATE_MODE == 1:
                    v *= _vec_sigmoid(qp.unsafe_load[width=64](HD + i * 64))
                elif ATTN_GATE_MODE == 2:
                    v *= _vec_sigmoid(SIMD[F, 64](gate[unsafe_offset=q0 + qg]))
                ob.unsafe_store(i * 64, v)
