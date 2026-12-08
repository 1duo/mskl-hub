"""Causal GQA attention for prefill on HMX: m query rows at positions pos0 .. pos0 + m - 1 against the KV cache.

Two phases per call:
  1. Pack. All HVX workers convert the keys and values of every KV head into fp16 HMX weight tiles once: K as
     B = K (B^T = K^T, built with 32 x 32 vector transposes), V as B = V^T (B^T = V). The previous version packed
     the K / V block inside every (KV head, query block) item, up to m / PPOS times per key.
  2. Attend. Each HVX worker owns (KV head, 32-row query block) items, the ATTN_GROUP q heads of a KV head stacked
     as rows. For each 64-key block: S = Q K^T on HMX, an fp32 online softmax on HVX (running max and sum,
     rescaled output), O += P V on HMX. Mask: key j is visible to row i iff j <= pos0 + i (and inside `window`).
     Output rows get the per-element sigmoid gate of the q buffer (ATTN_GATE_MODE 1), as the decode kernel does.

Shared tile area, after the per-worker regions: for KV head h and key block b, the K tiles at
(h * nkb + b) * 2 * KBLK bytes and the V tiles KBLK bytes after them.

Numerics: fp16 operands for Q K^T and P V (as llama.cpp), fp32 softmax and accumulation; the 1 / sqrt(HD) scale is
folded into Q before its fp16 rounding. maxmo/scripts/attn_prefill_model.py checks tiles, mask and softmax.
"""

from std.ffi import external_call
from std.memory import stack_allocation
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from compat_math import mskl_exp64
from qaic_std.target import npu_thread_idx
from tune import PF_ATTN_QT, PF_ATTN_STACK, PF_ATTN_KB, PF_EXP_DEG3, PF_EXP_FAST, PF_SILU_FAST
from model_gen import (ATTN_GATE_MODE, ATTN_GROUP, ATTN_QSTRIDE, ATTN_SCALE, HD, HMX_THREADS, HVX_WORKERS,
                       KV_HEAD_PLANE, N_KV, THREADS)
from prim_hmx import HMX_TILE_BYTES, HMX_TILE_ELEMS, hmx_gemm_tiles, hmx_rows_from_f32, hmx_rows_to_f32, hmx_transpose32
from prim_hvx import F, _exp_fast, _exp_fast3, _exp_fast_f32, _sigmoid_fast, _vec_sigmoid

comptime HMX_TID = THREADS - 1
comptime QT = PF_ATTN_QT             # 32-row query tiles per item (more rows per HMX job and per barrier)
comptime QB = 32 * QT                # query rows per item: ATTN_GROUP heads x (QB / ATTN_GROUP) positions
comptime KB = PF_ATTN_KB             # keys per block (64 or 128)
comptime PPOS = QB // ATTN_GROUP     # query positions per item
comptime NT_D = HD // 32
comptime KTB = KB // 32              # key tiles per block
comptime KBLK = KTB * NT_D * HMX_TILE_BYTES   # bytes of one block's K tiles (and of its V tiles)
# per-worker VTCM region (bytes, 2048-aligned pieces). S and the HMX output are double-buffered so the HMX thread
# runs one key block ahead of the workers' softmax / one behind their accumulate; P crosses a barrier within a block.
comptime O_QA = 0                                     # Q act tiles [QT][NT_D]
comptime O_SO = O_QA + QT * NT_D * HMX_TILE_BYTES     # S out tiles [QT][KTB], one block per parity
comptime O_PA = O_SO + 2 * QT * KTB * HMX_TILE_BYTES  # P act tiles [QT][KTB]
comptime O_OO = O_PA + QT * KTB * HMX_TILE_BYTES      # P V out tiles [QT][NT_D], one block per parity
comptime O_ACC = O_OO + 2 * QT * NT_D * HMX_TILE_BYTES   # fp32 O accumulator [QB][HD]
comptime O_ST = O_ACC + QB * HD * 4                   # fp32 m | l per row
comptime O_KT = O_ST + 2048                           # fp32 K^T staging [HD][32] for phase 1
comptime PER = O_KT + HD * 32 * 4
comptime SCALES = 2048


@inline(.always)
def _bar():
    external_call["npu_barrier", NoneType]()


@inline(.always)
def _p16(addr: Int) -> Pointer[Float16, MutUntrackedOrigin]:
    return Pointer[Float16, MutUntrackedOrigin](unsafe_from_address=addr)


@inline(.always)
def _p32(addr: Int) -> Pointer[Float32, MutUntrackedOrigin]:
    return Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr)


@inline(.always)
def _pack_pair(dst: Pointer[Float16, MutUntrackedOrigin], r: Int, lo: SIMD[F, 32], hi: SIMD[F, 32]):
    """Rows r, r + 1 (r even, taken inside its 32-row tile) of a tile from two fp32 32-lane rows."""
    dst.unsafe_offset(((r % 32) // 2) * 64).unsafe_store(hmx_rows_from_f32(lo, hi))


@inline(.always)
def _exp64(x: SIMD[F, 64]) -> SIMD[F, 64]:
    return mskl_exp64(x)


@inline(.always)
def _qrow(q: Pointer[Float32, ImmUntrackedOrigin], ldq: Int, kvh: Int, p0: Int, r: Int) -> Pointer[Float32, ImmUntrackedOrigin]:
    """Query row r of an item: head kvh * ATTN_GROUP + r % ATTN_GROUP at position p0 + r // ATTN_GROUP."""
    return q.unsafe_offset((p0 + r // ATTN_GROUP) * ldq + (kvh * ATTN_GROUP + r % ATTN_GROUP) * ATTN_QSTRIDE)


@inline(.always)
def _pack_kv_block(kw: Pointer[Float16, MutUntrackedOrigin], vw: Pointer[Float16, MutUntrackedOrigin],
                   kt: Pointer[Float32, MutUntrackedOrigin], kb: Pointer[Float32, ImmUntrackedOrigin],
                   vb: Pointer[Float32, ImmUntrackedOrigin], k0: Int, kend: Int):
    """One 64-key block of one KV head -> its K and V weight tiles. Keys at or past kend (unwritten cache rows)
    become zero in both, so a 0 x NaN can never reach a score or an output."""
    var nvalid = min(KB, kend - k0)
    var lane = SIMD[DType.int32, 32](0)
    comptime for j in range(32):
        lane[j] = Int32(j)
    # One 32-key tile of transposed K at a time ([HD][32], 32 KiB) instead of the whole block: the staging only
    # ever feeds that tile's K weight tile, and the smaller region is what keeps the 1664-key prompt frontier
    # when the key block doubles.
    for jb in range(KTB):
        for db in range(NT_D):
            hmx_transpose32(kt.unsafe_offset(db * 32 * 32), 32,
                            kb.unsafe_offset((k0 + jb * 32) * HD + db * 32), HD)
        var live_n = nvalid - jb * 32
        if live_n < 32:
            var live = lane.lt(SIMD[DType.int32, 32](Int32(max(live_n, 0))))
            for d in range(HD):
                kt.unsafe_store(d * 32, live.select(kt.unsafe_load[width=32](d * 32), SIMD[F, 32](0)))
        for db in range(NT_D):
            var tile = kw.unsafe_offset((jb * NT_D + db) * HMX_TILE_ELEMS)
            for rp in range(16):
                var d = db * 32 + 2 * rp
                _pack_pair(tile, 2 * rp, kt.unsafe_load[width=32](d * 32),
                           kt.unsafe_load[width=32]((d + 1) * 32))
    for db in range(NT_D):
        for jb in range(KTB):
            var tile = vw.unsafe_offset((db * KTB + jb) * HMX_TILE_ELEMS)
            for rp in range(16):
                var t = jb * 32 + 2 * rp
                var v0 = SIMD[F, 32](0)
                var v1 = SIMD[F, 32](0)
                if k0 + t < kend:
                    v0 = vb.unsafe_offset((k0 + t) * HD + db * 32).unsafe_load[width=32]()
                if k0 + t + 1 < kend:
                    v1 = vb.unsafe_offset((k0 + t + 1) * HD + db * 32).unsafe_load[width=32]()
                _pack_pair(tile, 2 * rp, v0, v1)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_attn_prefill_f32(
    aout: Pointer[Float32, MutUntrackedOrigin],
    ldo: Int,
    q: Pointer[Float32, ImmUntrackedOrigin],
    ldq: Int,
    kc: Pointer[Float32, ImmUntrackedOrigin],
    vc: Pointer[Float32, ImmUntrackedOrigin],
    pos0: Int,
    m: Int,
    window: Int,
    vtcm: Pointer[UInt8, MutUntrackedOrigin],
    vtcm_bytes: Int,
    times: Pointer[UInt64, MutUntrackedOrigin],
    gate: Pointer[Float32, ImmUntrackedOrigin],
    ldg: Int,
) abi("C"):
    """`times` (worker 0 adds qtimer ticks): [0] K / V pack, [1] HMX waits, [2] softmax, [3] P V accumulate. `gate`
    (row stride ldg) holds the per-head gate pre-activations for ATTN_GATE_MODE 2 (unused otherwise).

    aout[r][h * HD ...] = gated attention output of query row r (position pos0 + r), head h; m % PPOS == 0.
    kc / vc are the fp32 [N_KV][CTX][HD] caches with the m new keys already appended."""
    comptime if HMX_THREADS == 0:
        return
    comptime assert QB % ATTN_GROUP == 0 and HD % 64 == 0, "query block layout"
    comptime assert KB == 64 or KB == 128, "prefill attention KB must be 64 or 128"
    var kend_all = pos0 + m
    var nkb = (kend_all + KB - 1) // KB
    var kv_base = SCALES + HVX_WORKERS * PER
    if kv_base + 2 * N_KV * nkb * KBLK > vtcm_bytes:
        return          # identical on every thread; the runtime bounds pos0 + m so this does not happen
    var tid = Int(npu_thread_idx())
    var base = Int(vtcm)
    if tid == 0:
        var sp = vtcm.unsafe_bitcast[UInt32]()
        sp.unsafe_store(SIMD[DType.uint32, 32](0x3C00))
        sp.unsafe_offset(32).unsafe_store(SIMD[DType.uint32, 32](0))
    var rb = base + SCALES + tid * PER
    var tc0 = external_call["maxmo_qtimer", UInt64]()
    # ---- phase 1: K / V tiles of every KV head and key block, once ----
    if tid < HVX_WORKERS:
        for blk in range(tid, N_KV * nkb, HVX_WORKERS):
            var kvh = blk // nkb
            var kbi = blk - kvh * nkb
            var kw = _p16(base + kv_base + blk * 2 * KBLK)
            _pack_kv_block(kw, kw.unsafe_offset(KBLK // 2), _p32(rb + O_KT), kc.unsafe_offset(kvh * KV_HEAD_PLANE),
                           vc.unsafe_offset(kvh * KV_HEAD_PLANE), kbi * KB, kend_all)
    _bar()
    var t_hmx = UInt64(0)
    var t_sm = UInt64(0)
    var t_acc = UInt64(0)
    if tid == 0:
        times[unsafe_offset=0] += external_call["maxmo_qtimer", UInt64]() - tc0
    # ---- phase 2: items ----
    var nqb = m // PPOS
    var items = N_KV * nqb
    var scale = Float32(ATTN_SCALE)
    var ml_stack = stack_allocation[2 * QB, DType.float32, alignment=128]()
    # per-row deferred online-softmax state: the rescale factor and log-sum of the current block, applied in the
    # next phase after that block's predecessor has been added to the running output
    var cl_stack = stack_allocation[2 * QB, DType.float32, alignment=128]()
    for round0 in range(0, items, HVX_WORKERS):
        var item = round0 + tid
        var mine = tid < HVX_WORKERS and item < items
        # Item order (query block major, KV head minor): every item of a round has the same position extent, so no
        # worker sits out a key block that only the round's last item needs.
        var kvh = item % N_KV if mine else 0
        var p0 = (item // N_KV) * PPOS if mine else 0
        var kend = pos0 + p0 + PPOS          # keys [kstart, kend) are visible to some row of the item
        var kstart = 0
        if window > 0 and pos0 + p0 + 1 > window:
            kstart = pos0 + p0 + 1 - window
        kstart = (kstart // KB) * KB
        # the round's largest key extent; workers whose item ends earlier stop adding at their last active block
        # (that block is drained after the loop, so no item loses its final PV contribution)
        var round_kend = 0
        for it in range(round0, min(round0 + HVX_WORKERS, items)):
            round_kend = max(round_kend, pos0 + (it // N_KV) * PPOS + PPOS)
        var nblocks = (round_kend + KB - 1) // KB
        var acc = _p32(rb + O_ACC)
        var mrow = _p32(rb + O_ST)
        comptime if PF_ATTN_STACK:     # m / l are read and written one scalar at a time: keep them cached
            mrow = ml_stack
        var lrow = mrow.unsafe_offset(QB)
        var ccorr = cl_stack
        var clsum = cl_stack.unsafe_offset(QB)
        if mine:
            for r in range(QB):
                mrow[unsafe_offset=r] = Float32(-3.0e38)
                lrow[unsafe_offset=r] = 0
                for j in range(0, HD, 64):
                    acc.unsafe_store(r * HD + j, SIMD[F, 64](0))
            var qa = _p16(rb + O_QA)
            var qsc = SIMD[F, 32](scale)          # fold 1 / sqrt(HD) into Q before the fp16 rounding
            for rp in range(QB // 2):
                var r = 2 * rp
                var q0 = _qrow(q, ldq, kvh, p0, r)
                var q1 = _qrow(q, ldq, kvh, p0, r + 1)
                for db in range(NT_D):
                    _pack_pair(qa.unsafe_offset(((r // 32) * NT_D + db) * HMX_TILE_ELEMS), r,
                               q0.unsafe_load[width=32](db * 32) * qsc,
                               q1.unsafe_load[width=32](db * 32) * qsc)
        _bar()
        # ---- phase 2: pipelined key blocks, two barriers per block instead of four ----
        # Phase A: the HMX thread computes block b + 1's S while the workers run block b's softmax into P.
        # Phase B: the HMX thread computes block b's P V while the workers add block b - 1's output into acc.
        # S and the HMX output alternate by block parity; each barrier publishes one and retires the buffer the
        # other side read a phase earlier. P is written and read within one block, so one buffer suffices.
        var last_blk = -1
        var ta0 = external_call["maxmo_qtimer", UInt64]()
        if tid == HMX_TID:                    # prologue: block 0's S
            for w in range(HVX_WORKERS):
                var it = round0 + w
                if it < items:
                    var wkvh = it % N_KV
                    var wp0 = (it // N_KV) * PPOS
                    var r = base + SCALES + w * PER
                    var kw = base + kv_base + (wkvh * nkb) * 2 * KBLK
                    hmx_gemm_tiles(UInt32(r + O_SO), UInt32(r + O_QA), UInt32(kw), UInt32(base), QT, KTB, NT_D)
        _bar()
        var tb0 = external_call["maxmo_qtimer", UInt64]()
        t_hmx += tb0 - ta0
        for blk in range(nblocks):
            var k0 = blk * KB
            var active = mine and k0 < kend and k0 + KB > kstart
            var pb = blk % 2
            var nb = (blk + 1) % 2
            var so = _p16(rb + O_SO + pb * QT * KTB * HMX_TILE_BYTES)
            var pa = _p16(rb + O_PA)
            var ta = external_call["maxmo_qtimer", UInt64]()
            if tid == HMX_TID and blk + 1 < nblocks:
                var k0n = (blk + 1) * KB
                for w in range(HVX_WORKERS):
                    var it = round0 + w
                    if it < items:
                        var wkvh = it % N_KV
                        var wp0 = (it // N_KV) * PPOS
                        if k0n < pos0 + wp0 + PPOS:
                            var r = base + SCALES + w * PER
                            var kw = base + kv_base + (wkvh * nkb + blk + 1) * 2 * KBLK
                            hmx_gemm_tiles(UInt32(r + O_SO + nb * QT * KTB * HMX_TILE_BYTES), UInt32(r + O_QA),
                                           UInt32(kw), UInt32(base), QT, KTB, NT_D)
            var tsm0 = external_call["maxmo_qtimer", UInt64]()
            if active:
                var lane = SIMD[DType.int32, 64](0)
                comptime for j in range(64):
                    lane[j] = Int32(j)
                for rp in range(QB // 2):
                    # Load every 64-key half's S first, then one joint max / rescale / exp per row: a per-half
                    # online update would leave the earlier half's P tiles relative to a stale max.
                    var sv = Array[SIMD[F, 64], 2 * (KB // 64)](fill=SIMD[F, 64](0))
                    comptime for hb in range(KB // 64):
                        comptime for j in range(2):
                            var jb = 2 * hb + j
                            var v = hmx_rows_to_f32(so.unsafe_offset(((rp // 16) * KTB + jb) * HMX_TILE_ELEMS +
                                                                     (rp % 16) * 64).unsafe_load[width=64]())
                            comptime for half in range(2):
                                comptime if j == 0:
                                    sv[2 * hb + half] = v[half].join(SIMD[F, 32](0))
                                else:
                                    sv[2 * hb + half] = sv[2 * hb + half].slice[32, offset=0]().join(v[half])
                    var pv = Array[SIMD[F, 64], 2 * (KB // 64)](fill=SIMD[F, 64](0))
                    comptime for half in range(2):
                        var r = 2 * rp + half
                        var pos = pos0 + p0 + r // ATTN_GROUP
                        comptime for hb in range(KB // 64):
                            var kbase = k0 + hb * 64
                            var key = lane + Int32(kbase)
                            var full = kbase + 63 <= pos and (window == 0 or kbase + window >= pos + 1)
                            if not full:                   # only the diagonal and window-edge halves are masked
                                var lo_key = 0
                                if window > 0 and pos + 1 > window:
                                    lo_key = pos + 1 - window
                                var ok = key.le(SIMD[DType.int32, 64](Int32(pos))) & \
                                    key.ge(SIMD[DType.int32, 64](Int32(lo_key)))
                                sv[2 * hb + half] = ok.select(sv[2 * hb + half], SIMD[F, 64](-3.0e38))
                        var mold = mrow[unsafe_offset=r]
                        # One vector max across the key halves, then a single horizontal reduce.
                        var mx = sv[half]
                        comptime for hb in range(1, KB // 64):
                            mx = max(mx, sv[2 * hb + half])
                        var mnew = max(mold, mx.reduce_max())
                        # The running output and log-sum are rescaled in phase B, after this block's predecessor
                        # has been added to them (that add still carries the older, larger max). Keep the factor.
                        var corr = Float32(1)
                        if mnew > mold:
                            if mold <= Float32(-3.0e38):   # first visible block: lrow and acc are still zero
                                corr = Float32(0)
                            else:
                                corr = _exp_fast_f32(mold - mnew)
                            mrow[unsafe_offset=r] = mnew
                        ccorr[unsafe_offset=r] = corr
                        comptime for hb in range(KB // 64):
                            var p: SIMD[F, 64]
                            comptime if PF_EXP_DEG3:
                                # The polynomial clamps to 2^-126 (~1e-38), which underflows to zero in the fp16
                                # P tile, so a masked lane needs no second select.
                                p = _exp_fast3[64](sv[2 * hb + half] - mnew)
                            else:
                                comptime if PF_EXP_FAST:
                                    p = _exp_fast[64](sv[2 * hb + half] - mnew)
                                else:
                                    p = _exp64(sv[2 * hb + half] - mnew)
                                var kbase = k0 + hb * 64
                                var key = lane + Int32(kbase)
                                var full = kbase + 63 <= pos and (window == 0 or kbase + window >= pos + 1)
                                if not full:               # the DSP vector exp does not flush exp(-3e38 - m) to 0
                                    var lo_key = 0
                                    if window > 0 and pos + 1 > window:
                                        lo_key = pos + 1 - window
                                    var ok = key.le(SIMD[DType.int32, 64](Int32(pos))) & \
                                        key.ge(SIMD[DType.int32, 64](Int32(lo_key)))
                                    p = ok.select(p, SIMD[F, 64](0))
                            pv[2 * hb + half] = p
                        # Add the key halves as vectors, then one horizontal reduce for this row's log-sum.
                        var psum = pv[half]
                        comptime for hb in range(1, KB // 64):
                            psum += pv[2 * hb + half]
                        clsum[unsafe_offset=r] = psum.reduce_add()
                    comptime for hb in range(KB // 64):
                        comptime for j in range(2):
                            _pack_pair(pa.unsafe_offset(((rp // 16) * KTB + 2 * hb + j) * HMX_TILE_ELEMS), 2 * rp,
                                       pv[2 * hb + 0].slice[32, offset=j * 32](),
                                       pv[2 * hb + 1].slice[32, offset=j * 32]())
            var tc_ = external_call["maxmo_qtimer", UInt64]()
            t_sm += tc_ - tsm0
            _bar()
            var tb_ = external_call["maxmo_qtimer", UInt64]()
            t_hmx += tb_ - ta
            if tid == HMX_TID:
                for w in range(HVX_WORKERS):
                    var it = round0 + w
                    if it < items:
                        var wkvh = it % N_KV
                        var wp0 = (it // N_KV) * PPOS
                        if k0 < pos0 + wp0 + PPOS:
                            var r = base + SCALES + w * PER
                            var vw = base + kv_base + (wkvh * nkb + blk) * 2 * KBLK + KBLK
                            hmx_gemm_tiles(UInt32(r + O_OO + pb * QT * NT_D * HMX_TILE_BYTES), UInt32(r + O_PA),
                                           UInt32(vw), UInt32(base), QT, NT_D, KTB)
            var tac0 = external_call["maxmo_qtimer", UInt64]()
            if active:
                for rp in range(QB // 2):
                    var r0 = 2 * rp
                    var r1 = r0 + 1
                    var c0 = SIMD[F, 32](ccorr[unsafe_offset=r0])
                    var c1 = SIMD[F, 32](ccorr[unsafe_offset=r1])
                    for db in range(NT_D):
                        var v0 = SIMD[F, 32](0)
                        var v1 = SIMD[F, 32](0)
                        if last_blk >= 0:      # add the predecessor's PV, after its own barrier published it
                            var oo = _p16(rb + O_OO + (last_blk % 2) * QT * NT_D * HMX_TILE_BYTES)
                            var v = hmx_rows_to_f32(oo.unsafe_offset(((rp // 16) * NT_D + db) * HMX_TILE_ELEMS +
                                                                     (rp % 16) * 64).unsafe_load[width=64]())
                            v0 = v[0]
                            v1 = v[1]
                        var a0 = acc.unsafe_offset(r0 * HD + db * 32)
                        var a1 = acc.unsafe_offset(r1 * HD + db * 32)
                        a0.unsafe_store((a0.unsafe_load[width=32]() + v0) * c0)
                        a1.unsafe_store((a1.unsafe_load[width=32]() + v1) * c1)
                    lrow[unsafe_offset=r0] = lrow[unsafe_offset=r0] * ccorr[unsafe_offset=r0] + clsum[unsafe_offset=r0]
                    lrow[unsafe_offset=r1] = lrow[unsafe_offset=r1] * ccorr[unsafe_offset=r1] + clsum[unsafe_offset=r1]
            t_acc += external_call["maxmo_qtimer", UInt64]() - tac0
            if active:
                last_blk = blk
            _bar()
            t_hmx += external_call["maxmo_qtimer", UInt64]() - tb_
        if last_blk >= 0:                     # drain: the worker's last active block
            var oo = _p16(rb + O_OO + (last_blk % 2) * QT * NT_D * HMX_TILE_BYTES)
            for rp in range(QB // 2):
                for db in range(NT_D):
                    var v = hmx_rows_to_f32(oo.unsafe_offset(((rp // 16) * NT_D + db) * HMX_TILE_ELEMS +
                                                             (rp % 16) * 64).unsafe_load[width=64]())
                    comptime for half in range(2):
                        var r = 2 * rp + half
                        var a = acc.unsafe_offset(r * HD + db * 32)
                        a.unsafe_store(a.unsafe_load[width=32]() + v[half])
        if mine:
            for r in range(QB):
                var h = kvh * ATTN_GROUP + r % ATTN_GROUP
                var t = p0 + r // ATTN_GROUP
                var inv = SIMD[F, 64](1.0 / lrow[unsafe_offset=r])
                var qp = q.unsafe_offset(t * ldq + h * ATTN_QSTRIDE)
                var ob = aout.unsafe_offset(t * ldo + h * HD)
                for j in range(0, HD, 64):
                    var v = acc.unsafe_load[width=64](r * HD + j) * inv
                    comptime if ATTN_GATE_MODE == 1:
                        comptime if PF_SILU_FAST:     # the fp32 divide of _vec_sigmoid is scalar reciprocals
                            v *= _sigmoid_fast[64](qp.unsafe_load[width=64](HD + j))
                        else:
                            v *= _vec_sigmoid(qp.unsafe_load[width=64](HD + j))
                    elif ATTN_GATE_MODE == 2:      # one gate per head and row: gate[t][h] (the attn_gate projection)
                        v *= _sigmoid_fast[64](SIMD[F, 64](gate[unsafe_offset=t * ldg + h]))
                    ob.unsafe_store(j, v)
        _bar()
    if tid == 0:
        times[unsafe_offset=1] += t_hmx
        times[unsafe_offset=2] += t_sm
        times[unsafe_offset=3] += t_acc
