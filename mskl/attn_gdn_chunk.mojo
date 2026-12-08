"""Chunked GatedDeltaNet for prefill: 64-token chunks in the WY form with every product on HMX.

The per-token recurrence walks the 128 x 128 fp32 state twice per token per head. Over a chunk of C tokens with
cumulative log-decay gam (gam_i = sum of g up to i), the same result is (numpy: maxmo/scripts/gdn_chunk_model.py):

  W[i][j] = exp(gam_i - gam_j) for j <= i, else 0;   L = tril(beta * (K K^T) * W, -1);   lam = exp(gam)
  u       = solve (I + L) u = beta * (V - lam * K S0)          (forward substitution on HVX, fp32)
  O       = lam * Q S0 + ((Q K^T) * W) u                         (then the decode kernel's gated RMSNorm)
  S       = lam_last * S0 + (K * exp(gam_last - gam))^T u

Six products per head and chunk run on HMX (fp16 operands, fp32 accumulate, as llama.cpp's hmx-chunked kernel):
K K^T, Q K^T, K S0, Q S0, A u and Kd^T u. The state, the solve and the elementwise math stay fp32 on HVX.

HMX computes A @ B^T from activation tiles of A and weight tiles of B. A weight tile of B equals the activation
packing of B^T with the tile order transposed, so S0^T and u^T come for free from row packing; K^T is built once
per chunk by an fp32 32 x 32 transpose (five interleave rounds). Worker w owns head g * HVX_WORKERS + w of group g;
the HMX worker runs the products of all of a group's heads; four barriers per chunk. Tokens past the prompt in the
last chunk are zero with beta = 0 and g = 0, which leaves the state and the valid rows exact.
"""

from std.ffi import external_call
from std.memory import stack_allocation
from std.math import sqrt
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from compat_math import mskl_exp64
from qaic_std.target import npu_thread_idx
from model_gen import GDN_AB_PAD, GDN_D, GDN_H, GDN_KH, GDN_SCALE, HMX_THREADS, HVX_WORKERS, THREADS
from prim_hmx import HMX_TILE_BYTES, HMX_TILE_ELEMS, hmx_gemm_tiles, hmx_gemm_tiles_t, hmx_rows_from_f32, hmx_rows_to_f32, hmx_transpose32
from prim_hvx import F, _l2fetch_rows, _rsqrt_fast, _silu_fast, _vec_sigmoid
from prim_math import _silu_tanh
from tune import PF_GATE_TANH, PF_GDN_IO, PF_GDN_LSTACK, PF_GDN_BLOCKT, PF_GDN_DMA, PF_GDN_PF, PF_GDN_TSOLVE, PF_GDN_VNORM
from prim_dma import _dma_wait

comptime CH = 64
comptime DD = GDN_D
comptime HMX_TID = THREADS - 1

# Per-worker VTCM region, bytes (every piece a multiple of 2048 so the tiles stay HMX-aligned).
comptime O_S = 0                        # fp32 state [DD][DD]
comptime O_Q = O_S + DD * DD * 4        # fp32 q rows [CH][DD] (normed, scaled)
comptime O_K = O_Q + CH * DD * 4        # fp32 k rows (normed)
comptime O_V = O_K + CH * DD * 4        # fp32 v rows
comptime O_KT = O_V + CH * DD * 4       # fp32 K^T [DD][CH]
comptime O_KK = O_KT + DD * CH * 4      # fp32 K K^T [CH][CH], then L
comptime O_QK = O_KK + CH * CH * 4      # fp32 Q K^T, then A = (Q K^T) * W
comptime O_W = O_QK + CH * CH * 4       # fp32 W [CH][CH]
comptime O_KS = O_W + CH * CH * 4       # fp32 K S0 [CH][DD], then O_intra; with O_QS: dS [DD][DD]
comptime O_QS = O_KS + CH * DD * 4      # fp32 Q S0 [CH][DD]
comptime O_U = O_QS + CH * DD * 4       # fp32 u [CH][DD]
comptime O_SC = O_U + CH * DD * 4       # fp32 beta | gam | lam | ekd | a | b | q scale | k scale, CH each; timers
comptime O_T = O_SC + 4096              # fp16 tiles
# tile indices inside the tile area
comptime T_QA = 0      # Q   act  [2][4]
comptime T_KA = 8      # K   act  [2][4]
comptime T_KW = 16     # K   wgt  [2][4]   (B = K)
comptime T_SW = 24     # S0^T wgt [4][4]   (B = S0^T)
comptime T_KKO = 40    # K K^T out [2][2]
comptime T_QKO = 44    # Q K^T out [2][2]
comptime T_KSO = 48    # K S0 out [2][4]
comptime T_QSO = 56    # Q S0 out [2][4]
comptime T_AA = 64     # A   act  [2][2]
comptime T_UW = 68     # u^T wgt  [4][2]   (B = u^T)
comptime T_KDA = 76    # Kd^T act [4][2]
comptime T_OIO = 84    # A u out  [2][4]
comptime T_DSO = 92    # Kd^T u out [4][4]
comptime T_TA = 16     # PF_GDN_TSOLVE: T = (I + L)^-1 act [2][2], over the K weight tiles (dead after phase 2)
comptime T_RW = 24     # PF_GDN_TSOLVE: R^T wgt [4][2] (B = R^T), over the S0^T weight tiles (dead after phase 2)
comptime T_L10 = 20    # PF_GDN_BLOCKT: -L10 act [1][1], then (T_C1) -L10 T00, over the dead K weight tiles
comptime T_C1 = 21
comptime N_TILES = 108
comptime O_STG = O_T + N_TILES * HMX_TILE_BYTES   # PF_GDN_DMA: the next item's raw q | k | v rows [3][CH][DD]
# PF_GDN_IO: z rows [2][CH][DD], staged with q k v and double-buffered by item parity (the next item's copy
# starts after this item's prep, while this item's finish still reads its z); then the output rows [CH][DD]
comptime O_ZST = O_STG + 3 * CH * DD * 4
comptime O_OUT = O_ZST + 2 * CH * DD * 4
comptime PER = (O_OUT + CH * DD * 4) if PF_GDN_IO else (O_STG + (3 * CH * DD * 4 if PF_GDN_DMA else 0))
comptime SCALES = 2048                  # shared column-scale table at the region base, then the workers


@inline(.always)
def _bar():
    external_call["npu_barrier", NoneType]()


@inline(.always)
def _f(addr: Int) -> Pointer[Float32, MutUntrackedOrigin]:
    return Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr)


@inline(.always)
def _t(rb: Int, tile: Int) -> Pointer[Float16, MutUntrackedOrigin]:
    return Pointer[Float16, MutUntrackedOrigin](unsafe_from_address=rb + O_T + tile * HMX_TILE_BYTES)


@inline(.always)
def _ta(rb: Int, tile: Int) -> UInt32:
    return UInt32(rb + O_T + tile * HMX_TILE_BYTES)


@inline(.always)
def _exp64(x: SIMD[F, 64]) -> SIMD[F, 64]:
    return mskl_exp64(x)


@inline(.always)
def _cumsum64(x: SIMD[F, 64]) -> SIMD[F, 64]:
    """Inclusive prefix sum over 64 lanes (6 shift-and-add rounds)."""
    var s = x
    comptime for k in range(6):
        comptime sh = 1 << k
        var shifted = s.shift_right[sh]()
        s = s + shifted
    return s


@inline(.always)
def _softplus64(x: SIMD[F, 64]) -> SIMD[F, 64]:
    """log(1 + exp(x)) = max(x, 0) + log1p(e), e = exp(-|x|) in (0, 1]; log1p on [0, 1] by a degree-9 polynomial
    (Chebyshev fit, max abs error 1.3e-7 in fp32), as there is no vector log."""
    var e = _exp64(min(x, -x))
    var p = SIMD[F, 64](0.0036622420884668827)
    p = p * e + SIMD[F, 64](-0.02262800745666027)
    p = p * e + SIMD[F, 64](0.06573552638292313)
    p = p * e + SIMD[F, 64](-0.12447194755077362)
    p = p * e + SIMD[F, 64](0.18421386182308197)
    p = p * e + SIMD[F, 64](-0.246189683675766)
    p = p * e + SIMD[F, 64](0.33278533816337585)
    p = p * e + SIMD[F, 64](-0.49995893239974976)
    p = p * e + SIMD[F, 64](0.9999988079071045)
    return max(x, SIMD[F, 64](0)) + p * e


@inline(.always)
def _stage_item(rb: Int, qkv: Pointer[Float32, ImmUntrackedOrigin], ldq: Int, z: Pointer[Float32, ImmUntrackedOrigin],
                ldz: Int, h: Int, t0: Int, rows: Int, tid: Int, zb: Int):
    """Start the DMA of head h's q / k / v rows [t0, t0 + rows) into this worker's staging block (one 2-D
    descriptor each; the caller waits with _dma_wait before _prep reads them)."""
    var hk = h % GDN_KH
    var r = qkv.unsafe_offset(t0 * ldq)
    external_call["maxmo_dma_rows3", NoneType](
        Int32(tid), UInt32(Int(r.unsafe_offset(hk * DD))), UInt32(Int(r.unsafe_offset(GDN_KH * DD + hk * DD))),
        UInt32(Int(r.unsafe_offset(2 * GDN_KH * DD + h * DD))), UInt32(rb + O_STG), Int32(CH * DD * 4),
        Int32(DD * 4), Int32(rows), Int32(ldq * 4))
    comptime if PF_GDN_IO:
        external_call["maxmo_dma_rows3_more", NoneType](
            Int32(tid), UInt32(Int(z.unsafe_offset(t0 * ldz + h * DD))), UInt32(rb + O_ZST + zb * CH * DD * 4),
            Int32(DD * 4),
            Int32(rows), Int32(ldz * 4))


@inline(.always)
def _row_sumsq(x: Pointer[Float32, MutUntrackedOrigin], tmp: Pointer[Float32, MutUntrackedOrigin]) -> SIMD[F, 64]:
    """Sum of squares of each of the CH rows of x[CH][DD] as one 64-lane vector (lane t = row t), with no
    cross-lane reduce per row: each row folds to 32 partial sums, the [CH][32] partials are transposed
    (hmx_transpose32) and the 32 partial rows added. tmp: 2 * CH * 32 floats."""
    comptime assert CH == 64 and DD == 128, "row sum layout"
    for t in range(CH):
        var r = x.unsafe_load[width=128](t * DD)
        var r2 = r * r
        tmp.unsafe_store(t * 32, (r2.slice[32, offset=0]() + r2.slice[32, offset=32]()) +
                         (r2.slice[32, offset=64]() + r2.slice[32, offset=96]()))
    var tt = tmp.unsafe_offset(CH * 32)        # [32][CH]
    for tb in range(2):
        hmx_transpose32(tt.unsafe_offset(tb * 32), CH, tmp.unsafe_offset(tb * 32 * 32), 32)
    var s0 = tt.unsafe_load[width=64](0)
    var s1 = tt.unsafe_load[width=64](CH)
    for d in range(2, 32, 2):
        s0 += tt.unsafe_load[width=64](d * CH)
        s1 += tt.unsafe_load[width=64]((d + 1) * CH)
    return s0 + s1


@inline(.always)
def _pack(dst: Pointer[Float16, MutUntrackedOrigin], src: Pointer[Float32, MutUntrackedOrigin], ld: Int,
          rows: Int, cols: Int, rbs: Int, cbs: Int):
    """fp32 rows src[rows][cols] (stride ld) -> fp16 HMX operand tiles; tile of (row block rb, col block cb) at
    rb * rbs + cb * cbs. Activation packing for rbs = cols / 32, cbs = 1; the weight packing of src^T for rbs = 1."""
    for rp in range(rows // 2):
        var r = 2 * rp
        for cb in range(cols // 32):
            var lo = src.unsafe_load[width=32](r * ld + cb * 32)
            var hi = src.unsafe_load[width=32]((r + 1) * ld + cb * 32)
            dst.unsafe_offset(((r // 32) * rbs + cb * cbs) * HMX_TILE_ELEMS + (rp % 16) * 64).unsafe_store(
                hmx_rows_from_f32(lo, hi))


@inline(.always)
def _pack_cs(dst: Pointer[Float16, MutUntrackedOrigin], src: Pointer[Float32, MutUntrackedOrigin], ld: Int,
             rows: Int, cols: Int, rbs: Int, cbs: Int, cs: Pointer[Float32, MutUntrackedOrigin]):
    """_pack with every column scaled by cs[col]."""
    for rp in range(rows // 2):
        var r = 2 * rp
        for cb in range(cols // 32):
            var s = cs.unsafe_load[width=32](cb * 32)
            var lo = src.unsafe_load[width=32](r * ld + cb * 32) * s
            var hi = src.unsafe_load[width=32]((r + 1) * ld + cb * 32) * s
            dst.unsafe_offset(((r // 32) * rbs + cb * cbs) * HMX_TILE_ELEMS + (rp % 16) * 64).unsafe_store(
                hmx_rows_from_f32(lo, hi))


@inline(.always)
def _unpack(dst: Pointer[Float32, MutUntrackedOrigin], ld: Int, src: Pointer[Float16, MutUntrackedOrigin],
            mt: Int, nt: Int):
    """HMX output tiles [mt][nt] -> fp32 rows dst[mt * 32][nt * 32] (stride ld)."""
    for rp in range(mt * 16):
        var r = 2 * rp
        for j in range(nt):
            var v = src.unsafe_offset(((r // 32) * nt + j) * HMX_TILE_ELEMS + (rp % 16) * 64).unsafe_load[width=64]()
            var rows = hmx_rows_to_f32(v)
            dst.unsafe_store(r * ld + j * 32, rows[0])
            dst.unsafe_store((r + 1) * ld + j * 32, rows[1])


@inline(.always)
def _prep(rb: Int, sc: Pointer[Float32, MutUntrackedOrigin], S: Pointer[Float32, MutUntrackedOrigin], h: Int,
          first: Bool,
          qkv: Pointer[Float32, ImmUntrackedOrigin], ldq: Int, ab: Pointer[Float32, ImmUntrackedOrigin], ldab: Int,
          ssm_a: Pointer[Float32, ImmUntrackedOrigin], dt_bias: Pointer[Float32, ImmUntrackedOrigin], t0: Int,
          valid: Int, st: Pointer[UInt64, MutUntrackedOrigin]):
    """Phase 1 (one HVX worker, one head): chunk inputs, decays, W, K^T and the operand tiles of K K^T, Q K^T,
    K S0 and Q S0."""
    var s0 = external_call["maxmo_qtimer", UInt64]()
    var sv = _f(rb + O_S)
    var qv = _f(rb + O_Q)
    var kv = _f(rb + O_K)
    var vv = _f(rb + O_V)
    if first:
        var Sh = S.unsafe_offset(h * DD * DD)
        for r in range(DD):
            sv.unsafe_store(r * DD, Sh.unsafe_load[width=128](r * DD))
    var hk = h % GDN_KH
    # per-token gate inputs, gathered through the scratch row (a dynamic SIMD lane index miscompiles here)
    sc.unsafe_store(4 * CH, SIMD[F, 64](0))
    sc.unsafe_store(5 * CH, SIMD[F, 64](0))
    var lane = SIMD[DType.int32, 64](0)
    comptime for j in range(64):
        lane[j] = Int32(j)
    for t in range(valid):
        var abr = ab.unsafe_offset((t0 + t) * ldab)
        sc[unsafe_offset=4 * CH + t] = abr[unsafe_offset=GDN_AB_PAD + h]
        sc[unsafe_offset=5 * CH + t] = abr[unsafe_offset=h]
        var q: SIMD[F, 128]
        var k: SIMD[F, 128]
        var vrow: SIMD[F, 128]
        comptime if PF_GDN_DMA:         # staged by _stage_item: rows t of the q, k, v blocks
            var stg = _f(rb + O_STG)
            q = stg.unsafe_load[width=128](t * DD)
            k = stg.unsafe_load[width=128](CH * DD + t * DD)
            vrow = stg.unsafe_load[width=128](2 * CH * DD + t * DD)
        else:
            var row = qkv.unsafe_offset((t0 + t) * ldq)
            q = row.unsafe_load[width=128](hk * DD)
            k = row.unsafe_load[width=128](GDN_KH * DD + hk * DD)
            vrow = row.unsafe_load[width=128](2 * GDN_KH * DD + h * DD)
        comptime if PF_GDN_VNORM:       # raw rows now; the per-token sums of squares go through _row_sumsq
            qv.unsafe_store(t * DD, q)
            kv.unsafe_store(t * DD, k)
        else:
            var qs = 1.0 / sqrt((q * q).reduce_add() + 1e-6) * GDN_SCALE
            var ks = 1.0 / sqrt((k * k).reduce_add() + 1e-6)
            qv.unsafe_store(t * DD, q * SIMD[F, 128](qs))
            kv.unsafe_store(t * DD, k * SIMD[F, 128](ks))
        vv.unsafe_store(t * DD, vrow)
    for t in range(valid, CH):
        qv.unsafe_store(t * DD, SIMD[F, 128](0))
        kv.unsafe_store(t * DD, SIMD[F, 128](0))
        vv.unsafe_store(t * DD, SIMD[F, 128](0))
    comptime if PF_GDN_VNORM:
        sc.unsafe_store(6 * CH, _rsqrt_fast[64](_row_sumsq(qv, _f(rb + O_KK)) + SIMD[F, 64](1e-6)) *
                        SIMD[F, 64](GDN_SCALE))
        sc.unsafe_store(7 * CH, _rsqrt_fast[64](_row_sumsq(kv, _f(rb + O_QK)) + SIMD[F, 64](1e-6)))
        for t in range(valid):
            qv.unsafe_store(t * DD, qv.unsafe_load[width=128](t * DD) * SIMD[F, 128](sc[unsafe_offset=6 * CH + t]))
            kv.unsafe_store(t * DD, kv.unsafe_load[width=128](t * DD) * SIMD[F, 128](sc[unsafe_offset=7 * CH + t]))
    var s1 = external_call["maxmo_qtimer", UInt64]()
    var live = lane.lt(SIMD[DType.int32, 64](Int32(valid)))
    # g = ssm_a * softplus(a + dt_bias), softplus(x) = max(x, 0) + log1p(exp(-|x|)); beta = sigmoid(b)
    var x = sc.unsafe_load[width=64](4 * CH) + SIMD[F, 64](dt_bias[unsafe_offset=h])
    var sp = _softplus64(x)
    var g = live.select(SIMD[F, 64](ssm_a[unsafe_offset=h]) * sp, SIMD[F, 64](0))
    sc.unsafe_store(0, live.select(_vec_sigmoid(sc.unsafe_load[width=64](5 * CH)), SIMD[F, 64](0)))
    var gam = _cumsum64(g)
    sc.unsafe_store(CH, gam)
    var lam = _exp64(gam)
    sc.unsafe_store(2 * CH, lam)                                                   # lam
    sc.unsafe_store(3 * CH, _exp64(SIMD[F, 64](sc[unsafe_offset=2 * CH - 1]) - gam))                # ekd = exp(gam_last - gam)
    # W[i][j] = exp(gam_i - gam_j) = lam_i / lam_j for j <= i: one vector exp instead of 64, while lam cannot
    # underflow (gam is non-increasing, so gam_last is its minimum); otherwise one exp per row
    var wv = _f(rb + O_W)
    if sc[unsafe_offset=2 * CH - 1] > -80.0:
        var ilam = SIMD[F, 64](1.0) / lam
        for i in range(CH):
            wv.unsafe_store(i * CH, lane.le(SIMD[DType.int32, 64](Int32(i))).select(SIMD[F, 64](sc[unsafe_offset=2 * CH + i]) * ilam,
                                                                                   SIMD[F, 64](0)))
    else:
        for i in range(CH):
            var diff = min(SIMD[F, 64](sc[unsafe_offset=CH + i]) - gam, SIMD[F, 64](0))
            wv.unsafe_store(i * CH, lane.le(SIMD[DType.int32, 64](Int32(i))).select(_exp64(diff), SIMD[F, 64](0)))
    var s2 = external_call["maxmo_qtimer", UInt64]()
    var kt = _f(rb + O_KT)
    for tb in range(CH // 32):
        for db in range(DD // 32):
            hmx_transpose32(kt.unsafe_offset(db * 32 * CH + tb * 32), CH,
                            kv.unsafe_offset(tb * 32 * DD + db * 32), DD)
    var s3 = external_call["maxmo_qtimer", UInt64]()
    _pack(_t(rb, T_QA), qv, DD, CH, DD, DD // 32, 1)
    _pack(_t(rb, T_KA), kv, DD, CH, DD, DD // 32, 1)
    _pack(_t(rb, T_KW), kt, CH, DD, CH, 1, DD // 32)        # weight tiles of B = K: tile (token blk j, d blk k)
    _pack(_t(rb, T_SW), sv, DD, DD, DD, 1, DD // 32)        # weight tiles of B = S0^T: tile (v blk j, k blk k)
    var s4 = external_call["maxmo_qtimer", UInt64]()
    st[unsafe_offset=0] += s1 - s0
    st[unsafe_offset=1] += s2 - s1
    st[unsafe_offset=2] += s3 - s2
    st[unsafe_offset=3] += s4 - s3


@inline(.always)
def _solve(rb: Int, sc: Pointer[Float32, MutUntrackedOrigin], st: Pointer[UInt64, MutUntrackedOrigin]):
    """Phase 3: L and A from K K^T, Q K^T and W; u by forward substitution; operand tiles of A u and Kd^T u."""
    var kk = _f(rb + O_KK)
    var qk = _f(rb + O_QK)
    var wv = _f(rb + O_W)
    var ks = _f(rb + O_KS)
    var qs = _f(rb + O_QS)
    var vv = _f(rb + O_V)
    var u = _f(rb + O_U)
    var s0 = external_call["maxmo_qtimer", UInt64]()
    _unpack(kk, CH, _t(rb, T_KKO), 2, 2)
    _unpack(qk, CH, _t(rb, T_QKO), 2, 2)
    _unpack(ks, DD, _t(rb, T_KSO), 2, DD // 32)
    _unpack(qs, DD, _t(rb, T_QSO), 2, DD // 32)
    var lane = SIMD[DType.int32, 64](0)
    comptime for j in range(64):
        lane[j] = Int32(j)
    for i in range(CH):
        var w = wv.unsafe_load[width=64](i * CH)
        var below = lane.lt(SIMD[DType.int32, 64](i))
        kk.unsafe_store(i * CH, below.select(kk.unsafe_load[width=64](i * CH) * w * SIMD[F, 64](sc[unsafe_offset=i]),
                                             SIMD[F, 64](0)))
        qk.unsafe_store(i * CH, qk.unsafe_load[width=64](i * CH) * w)
    var s1 = external_call["maxmo_qtimer", UInt64]()
    comptime if PF_GDN_BLOCKT:
        # T = (I + L)^-1 by blocks: the diagonal inverses T00 = (I + L00)^-1, T11 = (I + L11)^-1 here (32 x 32,
        # one 32-lane row each, the two independent so their chains interleave), T10 = -T11 L10 T00 by two HMX
        # products in phase 4 (llama.cpp's form); T01 = 0. Then u = T R on HMX as PF_GDN_TSOLVE.
        var ta = _f(rb + O_W)                 # T00 rows [32][32], then T11 rows
        var tb = ta.unsafe_offset(32 * 32)
        var lane32 = lane.slice[32, offset=0]()
        # the L entries the loop reads one scalar at a time: L00 at la[i * 32 + j], L11 at la[1024 + i * 32 + j].
        # A scalar load from VTCM is far slower than from the cached stack, so copy the two blocks there first.
        var la = stack_allocation[2 * 32 * 32, DType.float32, alignment=128]()
        comptime if PF_GDN_LSTACK:
            for i in range(32):
                la.unsafe_store(i * 32, kk.unsafe_load[width=32](i * CH))
                la.unsafe_store(1024 + i * 32, kk.unsafe_load[width=32]((32 + i) * CH + 32))
        else:
            la = kk                               # read in place: la[i * CH + j] form below via the strides
        comptime l0 = 32 if PF_GDN_LSTACK else CH     # row stride of L00 in la
        comptime l1 = 1024 if PF_GDN_LSTACK else 32 * CH + 32   # offset of L11 in la
        for i in range(32):
            var e = lane32.eq(SIMD[DType.int32, 32](Int32(i))).select(SIMD[F, 32](1.0), SIMD[F, 32](0))
            var a0 = e
            var a1 = SIMD[F, 32](0)
            var b0 = e
            var b1 = SIMD[F, 32](0)
            for j in range(0, i - 1, 2):
                a0 -= ta.unsafe_load[width=32](j * 32) * SIMD[F, 32](la[unsafe_offset=i * l0 + j])
                b0 -= tb.unsafe_load[width=32](j * 32) * SIMD[F, 32](la[unsafe_offset=l1 + i * l0 + j])
                a1 -= ta.unsafe_load[width=32]((j + 1) * 32) * SIMD[F, 32](la[unsafe_offset=i * l0 + j + 1])
                b1 -= tb.unsafe_load[width=32]((j + 1) * 32) * SIMD[F, 32](la[unsafe_offset=l1 + i * l0 + j + 1])
            if i % 2 == 1:
                a0 -= ta.unsafe_load[width=32]((i - 1) * 32) * SIMD[F, 32](la[unsafe_offset=i * l0 + i - 1])
                b0 -= tb.unsafe_load[width=32]((i - 1) * 32) * SIMD[F, 32](la[unsafe_offset=l1 + i * l0 + i - 1])
            ta.unsafe_store(i * 32, a0 + a1)
            tb.unsafe_store(i * 32, b0 + b1)
        var s2 = external_call["maxmo_qtimer", UInt64]()
        st[unsafe_offset=5] += s2 - s1
        for i in range(CH):
            u.unsafe_store(i * DD, (vv.unsafe_load[width=128](i * DD) - ks.unsafe_load[width=128](i * DD) *
                                    SIMD[F, 128](sc[unsafe_offset=2 * CH + i])) * SIMD[F, 128](sc[unsafe_offset=i]))
        _pack(_t(rb, T_TA), ta, 32, 32, 32, 1, 1)
        _pack(_t(rb, T_TA + 3), tb, 32, 32, 32, 1, 1)
        var z01 = _t(rb, T_TA + 1)
        for v in range(16):
            z01.unsafe_offset(v * 64).unsafe_store(SIMD[DType.float16, 64](0))
        var l10 = _t(rb, T_L10)
        for rp in range(16):
            var r = 32 + 2 * rp
            l10.unsafe_offset(rp * 64).unsafe_store(hmx_rows_from_f32(-kk.unsafe_load[width=32](r * CH),
                                                                     -kk.unsafe_load[width=32]((r + 1) * CH)))
        _pack(_t(rb, T_RW), u, DD, CH, DD, 1, CH // 32)                   # weight tiles of B = R^T
    elif PF_GDN_TSOLVE:
        # u = T R with T = (I + L)^-1 (unit lower, rows of 64 lanes, built here over the dead W) and
        # R = beta * (V - lam * K S0); HMX forms T R and stores it as the u^T weight tiles. T row i =
        # e_i - sum_{j < i} L[i][j] T[j]; rows j < 32 only have lanes below 32.
        var tv = _f(rb + O_W)
        for i in range(CH):
            var e = lane.eq(SIMD[DType.int32, 64](Int32(i))).select(SIMD[F, 64](1.0), SIMD[F, 64](0))
            var lo0 = e.slice[32, offset=0]()
            var lo1 = SIMD[F, 32](0)
            var hi0 = e.slice[32, offset=32]()
            var hi1 = SIMD[F, 32](0)
            var jl = min(i, 32)
            for j in range(0, jl - 1, 2):
                lo0 -= tv.unsafe_load[width=32](j * CH) * SIMD[F, 32](kk[unsafe_offset=i * CH + j])
                lo1 -= tv.unsafe_load[width=32]((j + 1) * CH) * SIMD[F, 32](kk[unsafe_offset=i * CH + j + 1])
            if jl % 2 == 1:
                lo0 -= tv.unsafe_load[width=32]((jl - 1) * CH) * SIMD[F, 32](kk[unsafe_offset=i * CH + jl - 1])
            for j in range(32, i):
                var l = SIMD[F, 32](kk[unsafe_offset=i * CH + j])
                lo1 -= tv.unsafe_load[width=32](j * CH) * l
                hi1 -= tv.unsafe_load[width=32](j * CH + 32) * l
            tv.unsafe_store(i * CH, lo0 + lo1)
            tv.unsafe_store(i * CH + 32, hi0 + hi1)
        var s2 = external_call["maxmo_qtimer", UInt64]()
        st[unsafe_offset=5] += s2 - s1
        for i in range(CH):
            u.unsafe_store(i * DD, (vv.unsafe_load[width=128](i * DD) - ks.unsafe_load[width=128](i * DD) *
                                    SIMD[F, 128](sc[unsafe_offset=2 * CH + i])) * SIMD[F, 128](sc[unsafe_offset=i]))
        _pack(_t(rb, T_TA), tv, CH, CH, CH, CH // 32, 1)
        _pack(_t(rb, T_RW), u, DD, CH, DD, 1, CH // 32)                   # weight tiles of B = R^T
    else:
        for i in range(CH):
            var acc = (vv.unsafe_load[width=128](i * DD) - ks.unsafe_load[width=128](i * DD) *
                       SIMD[F, 128](sc[unsafe_offset=2 * CH + i])) * SIMD[F, 128](sc[unsafe_offset=i])
            for j in range(i):
                acc -= u.unsafe_load[width=128](j * DD) * SIMD[F, 128](kk[unsafe_offset=i * CH + j])
            u.unsafe_store(i * DD, acc)
        _pack(_t(rb, T_UW), u, DD, CH, DD, 1, CH // 32)                   # weight tiles of B = u^T
    _pack(_t(rb, T_AA), qk, CH, CH, CH, CH // 32, 1)
    var s3 = external_call["maxmo_qtimer", UInt64]()
    st[unsafe_offset=4] += s1 - s0
    st[unsafe_offset=6] += s3 - s1
    _pack_cs(_t(rb, T_KDA), _f(rb + O_KT), CH, DD, CH, CH // 32, 1, sc.unsafe_offset(3 * CH))   # Kd^T act


@inline(.always)
def _finish(rb: Int, sc: Pointer[Float32, MutUntrackedOrigin], S: Pointer[Float32, MutUntrackedOrigin], h: Int,
            last: Bool,
            z: Pointer[Float32, ImmUntrackedOrigin], ldz: Int, norm_w: Pointer[Float32, ImmUntrackedOrigin],
            dst: Pointer[Float32, MutUntrackedOrigin], ldd: Int, t0: Int, valid: Int,
            st: Pointer[UInt64, MutUntrackedOrigin], zb: Int):
    """Phase 5: outputs through the decode kernel's gated RMSNorm, and the state update."""
    var f0 = external_call["maxmo_qtimer", UInt64]()
    var oi = _f(rb + O_KS)
    var qs = _f(rb + O_QS)
    var sv = _f(rb + O_S)
    _unpack(oi, DD, _t(rb, T_OIO), 2, DD // 32)
    var f1 = external_call["maxmo_qtimer", UInt64]()
    var w0 = norm_w.unsafe_load[width=64](0)
    var w1 = norm_w.unsafe_load[width=64](64)
    comptime if PF_GDN_VNORM:
        for t in range(CH):
            var o = SIMD[F, 128](0)
            if t < valid:
                o = qs.unsafe_load[width=128](t * DD) * SIMD[F, 128](sc[unsafe_offset=2 * CH + t]) + \
                    oi.unsafe_load[width=128](t * DD)
            oi.unsafe_store(t * DD, o)
        sc.unsafe_store(6 * CH, _rsqrt_fast[64](_row_sumsq(oi, _f(rb + O_KK)) * SIMD[F, 64](1.0 / Float32(DD)) +
                                                SIMD[F, 64](1e-6)))
        for t in range(valid):
            var o = oi.unsafe_load[width=128](t * DD) * SIMD[F, 128](sc[unsafe_offset=6 * CH + t])
            var zr = z.unsafe_offset((t0 + t) * ldz + h * DD)
            var dr = dst.unsafe_offset((t0 + t) * ldd + h * DD)
            comptime if PF_GDN_IO:
                zr = _f(rb + O_ZST + zb * CH * DD * 4 + t * DD * 4)
                dr = _f(rb + O_OUT + t * DD * 4)
            dr.unsafe_store(0, w0 * o.slice[64, offset=0]() * _silu_fast[64](zr.unsafe_load[width=64](0)))
            dr.unsafe_store(64, w1 * o.slice[64, offset=64]() * _silu_fast[64](zr.unsafe_load[width=64](64)))
    for t in range(0 if PF_GDN_VNORM else valid):
        var o = qs.unsafe_load[width=128](t * DD) * SIMD[F, 128](sc[unsafe_offset=2 * CH + t]) + \
            oi.unsafe_load[width=128](t * DD)
        var oa = o.slice[64, offset=0]()
        var ob = o.slice[64, offset=64]()
        var inv = SIMD[F, 64](1.0 / sqrt((oa * oa + ob * ob).reduce_add() / Float32(DD) + 1e-6))
        var zr = z.unsafe_offset((t0 + t) * ldz + h * DD)
        var z0 = zr.unsafe_load[width=64](0)
        var z1 = zr.unsafe_load[width=64](64)
        var dr = dst.unsafe_offset((t0 + t) * ldd + h * DD)
        comptime if PF_GATE_TANH:
            dr.unsafe_store(0, w0 * (oa * inv) * _silu_tanh(z0))
            dr.unsafe_store(64, w1 * (ob * inv) * _silu_tanh(z1))
        else:
            dr.unsafe_store(0, w0 * (oa * inv) * (z0 * _vec_sigmoid(z0)))
            dr.unsafe_store(64, w1 * (ob * inv) * (z1 * _vec_sigmoid(z1)))
    comptime if PF_GDN_IO:
        _ = _dma_wait()          # the next item's staging chain (started after this prep): one chain at a time
        external_call["maxmo_dma_rows_out", NoneType](
            Int32(Int(npu_thread_idx())), UInt32(rb + O_OUT), UInt32(Int(dst.unsafe_offset(t0 * ldd + h * DD))),
            Int32(DD * 4), Int32(valid), Int32(ldd * 4))
    var f2 = external_call["maxmo_qtimer", UInt64]()
    var ds = _f(rb + O_KS)              # [DD][DD] over the K S0 | Q S0 area, both consumed above
    _unpack(ds, DD, _t(rb, T_DSO), DD // 32, DD // 32)
    var f3 = external_call["maxmo_qtimer", UInt64]()
    var lam_last = SIMD[F, 128](sc[unsafe_offset=3 * CH - 1])
    for r in range(DD):
        sv.unsafe_store(r * DD, sv.unsafe_load[width=128](r * DD) * lam_last + ds.unsafe_load[width=128](r * DD))
    if last:
        var Sh = S.unsafe_offset(h * DD * DD)
        for r in range(DD):
            Sh.unsafe_store(r * DD, sv.unsafe_load[width=128](r * DD))
    var f4 = external_call["maxmo_qtimer", UInt64]()
    st[unsafe_offset=8] += f1 - f0
    st[unsafe_offset=9] += f2 - f1
    st[unsafe_offset=10] += f3 - f2
    st[unsafe_offset=11] += f4 - f3


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_gdn_chunk_f32(
    S: Pointer[Float32, MutUntrackedOrigin],
    qkv: Pointer[Float32, ImmUntrackedOrigin],
    ldq: Int,
    ab: Pointer[Float32, ImmUntrackedOrigin],
    ldab: Int,
    ssm_a: Pointer[Float32, ImmUntrackedOrigin],
    dt_bias: Pointer[Float32, ImmUntrackedOrigin],
    z: Pointer[Float32, ImmUntrackedOrigin],
    ldz: Int,
    norm_w: Pointer[Float32, ImmUntrackedOrigin],
    dst: Pointer[Float32, MutUntrackedOrigin],
    ldd: Int,
    m: Int,
    vtcm: Pointer[UInt8, MutUntrackedOrigin],
    vtcm_bytes: Int,
    times: Pointer[UInt64, MutUntrackedOrigin],
) abi("C"):
    """maxmo_gdn_rows_f32 (prefill GDN recurrence + gated norm for m tokens) in the chunked form; same arguments,
    same outputs and state, plus the VTCM region. Every worker of the team calls it. Worker 0 adds qtimer ticks to
    `times`: [0] prep, [1] HMX phase 1, [2] solve, [3] HMX phase 2, [4] finish."""
    comptime assert PF_GDN_VNORM or not PF_GDN_IO, "gdn chunk: PF_GDN_IO requires PF_GDN_VNORM"
    comptime if HMX_THREADS == 0:
        return
    comptime assert GDN_H % HVX_WORKERS == 0 and DD == 128, "chunked GDN layout"
    if SCALES + HVX_WORKERS * PER > vtcm_bytes:
        return          # identical on every thread, so no thread skips a barrier the others take
    var tid = Int(npu_thread_idx())
    var base = Int(vtcm)
    if tid == 0:
        var sp = vtcm.unsafe_bitcast[UInt32]()
        sp.unsafe_store(SIMD[DType.uint32, 32](0x3C00))
        sp.unsafe_offset(32).unsafe_store(SIMD[DType.uint32, 32](0))
    _bar()
    var nchunks = (m + CH - 1) // CH
    var rb = base + SCALES + tid * PER
    var tt = Array[UInt64, 5](fill=0)
    comptime if PF_GDN_DMA:
        comptime assert DD * 4 < 65536, "2-D DMA row size"
        if tid < HVX_WORKERS:
            _stage_item(rb, qkv, ldq, z, ldz, tid, 0, min(CH, m), tid, 0)
    var stp = _f(rb + O_SC + 8 * CH * 4).unsafe_bitcast[UInt64]()   # sub-phase ticks (8), after the scratch rows
    # the per-token scalar rows: read one element at a time, so on the cached stack rather than in VTCM
    var scr = _f(rb + O_SC)
    var sc_stack = stack_allocation[8 * CH, DType.float32, alignment=128]()
    comptime if PF_GDN_LSTACK:
        scr = sc_stack
    for i in range(12):
        stp[unsafe_offset=i] = 0
    for grp in range(GDN_H // HVX_WORKERS):
        var h = grp * HVX_WORKERS + tid
        for c in range(nchunks):
            var item = grp * nchunks + c        # this worker's item count: the z staging buffer parity
            var t0 = c * CH
            var valid = min(CH, m - t0)
            var q0 = external_call["maxmo_qtimer", UInt64]()
            if tid < HVX_WORKERS:
                comptime if PF_GDN_PF:
                    # L2 hints: the gate rows are read directly by _prep (two scalars per row), so only that hint
                    # is always needed.  q / k / v, z and the output rows are staged by DMA under PF_GDN_DMA /
                    # PF_GDN_IO, issued a chunk ahead and hidden by the current chunk's HMX/solve/finish; hinting
                    # them again buys nothing and costs the issue time of five 2-D fetches per item.
                    comptime if not PF_GDN_DMA:
                        var nt0 = t0 + CH
                        var nh = h
                        if nt0 >= m:
                            nt0 = 0
                            nh = h + HVX_WORKERS
                        if nh < GDN_H:
                            var nrows = min(CH, m - nt0)
                            var nk = nh % GDN_KH
                            comptime for off in range(3):
                                var col = (nk * DD) if off == 0 else ((GDN_KH * DD + nk * DD) if off == 1 else
                                                                      (2 * GDN_KH * DD + nh * DD))
                                _l2fetch_rows(qkv.unsafe_offset(nt0 * ldq + col).unsafe_bitcast[UInt8](), DD * 4,
                                              ldq * 4, nrows)
                    comptime if not PF_GDN_IO:
                        _l2fetch_rows(z.unsafe_offset(t0 * ldz + h * DD).unsafe_bitcast[UInt8](), DD * 4, ldz * 4, valid)
                    # the gate rows (beta | alpha, GDN_AB_PAD floats each) of this chunk: read one scalar per row below
                    _l2fetch_rows(ab.unsafe_offset(t0 * ldab).unsafe_bitcast[UInt8](), 2 * GDN_AB_PAD * 4, ldab * 4,
                                  valid)
                    comptime if not PF_GDN_IO:
                        # and the output rows _finish writes
                        _l2fetch_rows(dst.unsafe_offset(t0 * ldd + h * DD).unsafe_bitcast[UInt8](), DD * 4, ldd * 4,
                                      valid)
                comptime if PF_GDN_DMA:
                    var w0 = external_call["maxmo_qtimer", UInt64]()
                    _ = _dma_wait()
                    stp[unsafe_offset=7] += external_call["maxmo_qtimer", UInt64]() - w0
                _prep(rb, scr, S, h, c == 0, qkv, ldq, ab, ldab, ssm_a, dt_bias, t0, valid, stp)
                comptime if PF_GDN_DMA:     # the staging block is consumed: start the next item's rows
                    var nt0 = t0 + CH
                    var nh = h
                    if nt0 >= m:
                        nt0 = 0
                        nh = h + HVX_WORKERS
                    if nh < GDN_H:
                        _stage_item(rb, qkv, ldq, z, ldz, nh, nt0, min(CH, m - nt0), tid, (item + 1) % 2)
            _bar()
            var q1 = external_call["maxmo_qtimer", UInt64]()
            if tid == HMX_TID:
                for w in range(HVX_WORKERS):
                    var r = base + SCALES + w * PER
                    hmx_gemm_tiles(_ta(r, T_KKO), _ta(r, T_KA), _ta(r, T_KW), UInt32(base), 2, 2, DD // 32)
                    hmx_gemm_tiles(_ta(r, T_QKO), _ta(r, T_QA), _ta(r, T_KW), UInt32(base), 2, 2, DD // 32)
                    hmx_gemm_tiles(_ta(r, T_KSO), _ta(r, T_KA), _ta(r, T_SW), UInt32(base), 2, DD // 32, DD // 32)
                    hmx_gemm_tiles(_ta(r, T_QSO), _ta(r, T_QA), _ta(r, T_SW), UInt32(base), 2, DD // 32, DD // 32)
            _bar()
            var q2 = external_call["maxmo_qtimer", UInt64]()
            if tid < HVX_WORKERS:
                _solve(rb, scr, stp)
            _bar()
            var q3 = external_call["maxmo_qtimer", UInt64]()
            if tid == HMX_TID:
                for w in range(HVX_WORKERS):
                    var r = base + SCALES + w * PER
                    comptime if PF_GDN_BLOCKT:     # C1 = (-L10) T00, then T10 = T11 C1 into T's tile (1, 0)
                        hmx_gemm_tiles(_ta(r, T_C1), _ta(r, T_L10), _ta(r, T_TA), UInt32(base), 1, 1, 1)
                        hmx_gemm_tiles(_ta(r, T_TA + 2), _ta(r, T_TA + 3), _ta(r, T_C1), UInt32(base), 1, 1, 1)
                    comptime if PF_GDN_TSOLVE or PF_GDN_BLOCKT:     # u = T R, as the weight tiles of B = u^T
                        hmx_gemm_tiles_t(_ta(r, T_UW), _ta(r, T_TA), _ta(r, T_RW), UInt32(base), CH // 32, DD // 32,
                                         CH // 32, 1, CH // 32)
                    hmx_gemm_tiles(_ta(r, T_OIO), _ta(r, T_AA), _ta(r, T_UW), UInt32(base), 2, DD // 32, CH // 32)
                    hmx_gemm_tiles(_ta(r, T_DSO), _ta(r, T_KDA), _ta(r, T_UW), UInt32(base), DD // 32, DD // 32,
                                   CH // 32)
            _bar()
            var q4 = external_call["maxmo_qtimer", UInt64]()
            if tid < HVX_WORKERS:
                _finish(rb, scr, S, h, c == nchunks - 1, z, ldz, norm_w, dst, ldd, t0, valid, stp, item % 2)
            var q5 = external_call["maxmo_qtimer", UInt64]()
            tt[0] += q1 - q0
            tt[1] += q2 - q1
            tt[2] += q3 - q2
            tt[3] += q4 - q3
            tt[4] += q5 - q4
    comptime if PF_GDN_IO:
        if tid < HVX_WORKERS:
            _ = _dma_wait()     # the last item's output rows
    _bar()
    if tid == 0:
        comptime for i in range(5):
            times[unsafe_offset=i] += tt[i]
        for i in range(12):    # [15..26]: prep loads / gates+W / K^T / packs; solve unpack+L / T build / rest;
                               # the staging DMA wait; finish O unpack / outputs / dS unpack / state update
            times[unsafe_offset=15 + i] += stp[unsafe_offset=i]
