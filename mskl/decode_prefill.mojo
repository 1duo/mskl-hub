"""Batched prefill for the Qwen3.5 family (GDN + gated full attention, SwiGLU): M prompt tokens per call.

Every projection runs batched on HMX (`gemm_hmx_proj`), reading the decode weight tiles. Everything between the
projections is the decode kernel applied to one row at a time, in token order, with the same state slots: the
RMSNorms, the GDN conv / gated delta rule / gated norm, q/k norm, RoPE, the K/V append and causal attention, SwiGLU.
So a prefill of M tokens leaves the recurrent, conv and KV state that M decode steps would leave, and the only
numerical difference from decode is the projection arithmetic (fp16 HMX instead of int8 vrmpy). The per-row
mixing kernels are the next targets once the projections are measured inside the model (docs/HMX.md).

The activations live in a caller-provided fp32 work area `pf`: x | xn | a | b | c | d (row-major [M][...]):
  x   residual stream          [M][HIDDEN]
  xn  normed rows              [M][HIDDEN]
  a   GDN qkv / attention q    [M][max(GDN_CH, N_Q * ATTN_QSTRIDE)]
  b   GDN z / attention k      [M][max(GDN_H * GDN_D, N_KV * HD)]
  c   GDN beta|alpha | att v   [M][max(64, N_KV * HD)]  (beta at 0, alpha at 32: each padded to 32 outputs)
  d   mixer output / ffn act   [M][INTER]   (the mixer output is the first HIDDEN-wide part)
  e   ffn up                   [M][INTER]
"""

from std.ffi import external_call
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from qaic_std.target import npu_thread_idx
from prim_assert import device_assert
from model_gen import (
    ATTN_QSTRIDE, CTX, GDN_AB_PAD, GDN_CH, GDN_CONV_ELEMS, GDN_D, GDN_H, GDN_KH, GDN_S_ELEMS, HD, HIDDEN, HMX_THREADS,
    HVX_WORKERS, FMT_Q4_0_BYTES, INTER, K_NORM_SLOT, N_KV, N_Q, NORM_EPS, PER_LAYER, PF_KINDS,
    Q_NORM_SLOT, REQUIRES_HADAMARD, HADAMARD_INV_SQRT, ROPE_HALF,
    ROPE_TABLE_ELEMS, SCHED_ATTN, SCHED_GDN, T_EMBED, T_LAYER0, T_PLAN0, ATTN_KV_ELEMS, KV_LAYER_HALF, StateSlots,
    STATE_BYTES, T_SIGN_HIDDEN, T_SIGN_INTER, TERNARY_WEIGHTS,
    ATTN_GATE_MODE, ATTN_GATE_SLOT, ATTN_QK_NORM, LFM_CONV_ELEMS, LFM_CONV_OFFSET, POST_FFN_ATTN_SLOT, POST_FFN_CONV_SLOT,
    POST_OP_ATTN_SLOT, POST_OP_CONV_SLOT, SANDWICH_NORM, SCHED_CONV,
)
from conv_short import maxmo_lfm_shortconv_rows_f32
from decode_contract import check_contract
from attn_gdn import maxmo_gdn_conv_rows_f32, maxmo_gdn_rows_f32
from attn_gqa import maxmo_attn_f32, maxmo_kv_append_rows_f32, maxmo_qk_rope_rows_f32
from attn_gqa_fast import maxmo_attn_f32_fast
from elementwise import maxmo_silu_mul_f32, maxmo_silu_mul_tanh_f32
from tune import ATTN_FAST_MIN, PF_RES_OUT, PF_ACT_REUSE, PF_FFN_VTCM, PF_SWIGLU_FUSE, PF_ATTN_FAST, PF_ATTN_HMX, PF_GDN_CHUNK, PF_SILU_TANH, PF_MIXED_FFN
from attn_gqa_prefill import maxmo_attn_prefill_f32
from attn_gdn_chunk import maxmo_gdn_chunk_f32
from embed import maxmo_embed_f32, maxmo_embed_t2
from gemm_hmx_proj import maxmo_hmx_pack_swiglu, maxmo_hmx_proj
from hadamard_fwht import maxmo_fwht_sign_rows_f32
from norm import maxmo_rmsnorm_f32
from prim_hmx import HMX_TILE, HMX_TILE_BYTES, HMX_TILE_ELEMS, hmx_rows_to_f32
from prim_state import StateView
from prim_hvx import _rsqrt_fast

comptime F32 = DType.float32
comptime F32Mut = Pointer[Float32, MutUntrackedOrigin]

# PF_KINDS slots (gen.KIND_ORDER): the projection formats the batched prefill compiles in.
comptime K_QKV = 0          # GDN attn_qkv
comptime K_GDNGATE = 1      # GDN attn_gate (z)
comptime K_BETA = 2         # GDN ssm_beta
comptime K_ALPHA = 3        # GDN ssm_alpha
comptime K_SSMOUT = 4       # GDN ssm_out
comptime K_Q = 5
comptime K_K = 6
comptime K_V = 7
comptime K_O = 8
comptime K_FG = 9           # FFN gate
comptime K_FU = 10          # FFN up
comptime K_FD = 11          # FFN down (per-layer; the offset table carries the authoritative value)
comptime K_CONVIN = 12      # LFM short-conv in_proj
comptime K_CONVOUT = 13     # LFM short-conv out_proj

comptime A_W = max(GDN_CH, N_Q * ATTN_QSTRIDE)
comptime B_W = max(GDN_H * GDN_D, N_KV * HD)
comptime C_W = max(64, N_KV * HD)
comptime PF_ROW_FLOATS = 2 * HIDDEN + A_W + B_W + C_W + 2 * INTER   # fp32 work-area floats per prompt row
comptime REUSE = 2 if PF_ACT_REUSE else 0   # _proj flag: x's activation tiles are already in the VTCM


@inline(.always)
def _bar():
    external_call["npu_barrier", NoneType]()


@inline(.always)
def _wt(weights: Pointer[UInt8, ImmUntrackedOrigin], table: Pointer[UInt32, ImmUntrackedOrigin],
        idx: Int) -> Pointer[UInt8, ImmUntrackedOrigin]:
    return weights.unsafe_offset(Int(table[unsafe_offset=idx]))


@inline(.always)
def _ft(weights: Pointer[UInt8, ImmUntrackedOrigin], table: Pointer[UInt32, ImmUntrackedOrigin],
        idx: Int) -> Pointer[Float32, ImmUntrackedOrigin]:
    return weights.unsafe_offset(Int(table[unsafe_offset=idx])).unsafe_bitcast[Float32]()


@inline(.always)
def _proj(y: Pointer[Float32, MutUntrackedOrigin], ldy: Int, x: Pointer[Float32, MutUntrackedOrigin], ldx: Int,
          w: Pointer[UInt8, ImmUntrackedOrigin], m: Int, n: Int, k: Int, kind: Int, add: Int,
          vtcm: Pointer[UInt8, MutUntrackedOrigin], vtcm_bytes: Int, t: Pointer[UInt64, MutUntrackedOrigin]):
    """One batched projection on HMX, then a barrier so every row of y is published. Its ticks (worker 0) are
    added to t[16] so the host can split a layer into projection and per-row time, and the kernel's four phase
    timers (t[0..3], per call) to t[29..32]."""
    var t0 = external_call["maxmo_qtimer", UInt64]()
    maxmo_hmx_proj(y, x, w, vtcm, vtcm_bytes, m, n, k, ldx, ldy, add, kind, t)
    _bar()
    if Int(npu_thread_idx()) == 0:
        t[unsafe_offset=16] += external_call["maxmo_qtimer", UInt64]() - t0
        for i in range(4):
            t[unsafe_offset=29 + i] += t[unsafe_offset=i]
        t[unsafe_offset=37] += t[unsafe_offset=4]     # worker 0's DMA wait
        t[unsafe_offset=38] += t[unsafe_offset=5]     # worker 0's dequant


@inline(.always)
def _rot_rows(x: Pointer[Float32, MutUntrackedOrigin], ldx: Int, signs: Pointer[Float32, ImmUntrackedOrigin],
              m: Int, width: Int, sign_first: Int = 1):
    """Batched H (s * x) (sign_first=1) or s * (H x) (0) on m rows; dead code when the model has no Hadamard."""
    comptime if REQUIRES_HADAMARD:
        maxmo_fwht_sign_rows_f32(x, ldx, signs, m, width, sign_first, Float32(HADAMARD_INV_SQRT))


@inline(.always)
def _group_heads_rows(dst: Pointer[Float32, MutUntrackedOrigin], ldd: Int, src: Pointer[Float32, ImmUntrackedOrigin],
                      lds: Int, m: Int):
    """Value heads tiled [rep][k] -> grouped [k][rep], for every prompt row (the GDN fold was computed in the
    training order; the decode path's _group_heads does the same for one row)."""
    comptime if GDN_KH != GDN_H:
        var tid = Int(npu_thread_idx())
        if tid < HVX_WORKERS:
            comptime rep = GDN_H // GDN_KH
            for r in range(tid, m, HVX_WORKERS):
                var dr = dst.unsafe_offset(r * ldd)
                var sr = src.unsafe_offset(r * lds)
                for h in range(GDN_H):
                    var d = ((h % GDN_KH) * rep + h // GDN_KH) * GDN_D
                    dr.unsafe_store(d, sr.unsafe_load[width=64](h * GDN_D))
                    dr.unsafe_store(d + 64, sr.unsafe_load[width=64](h * GDN_D + 64))


@inline(.always)
def _rows_norm(y: Pointer[Float32, MutUntrackedOrigin], x: Pointer[Float32, MutUntrackedOrigin],
               g: Pointer[Float32, ImmUntrackedOrigin], m: Int, width: Int, eps: Float32):
    """RMSNorm of m rows (the decode kernel splits rows over the workers)."""
    var r = 0
    while r < m:
        var rows = min(16, m - r)
        maxmo_rmsnorm_f32(y.unsafe_offset(r * width), x.unsafe_offset(r * width), g, rows, width, width, eps)
        r += rows
    _bar()


@inline(.always)
def _res_fits(m: Int, k: Int, out_bytes: Int, vtcm_bytes: Int) -> Bool:
    """Room for a q4_0 projection with K = k and one output-row tile per step below a resident fp16 output."""
    var kt = k // HMX_TILE
    var mt = m // HMX_TILE
    return 2 * m * k + 2 * HMX_TILE_BYTES + 2 * (kt + mt) * HMX_TILE_BYTES + 2 * kt * FMT_Q4_0_BYTES + \
        out_bytes <= vtcm_bytes


@inline(.always)
def _rows_norm_add_res(x: Pointer[Float32, MutUntrackedOrigin], res: Pointer[Float16, MutUntrackedOrigin],
                       g: Pointer[Float32, ImmUntrackedOrigin], m: Int, width: Int, eps: Float32):
    """x[r] += rmsnorm(o[r]) * g, o being a VTCM-resident fp16 output ([m/32][width/32] HMX tiles, row-pair
    interleaved). Whole row pairs per worker; the tiles are read twice (sum of squares, then the add)."""
    var tid = Int(npu_thread_idx())
    var nt = width // HMX_TILE
    if tid < HVX_WORKERS:
        var npairs = m // 2
        for rp in range((npairs * tid) // HVX_WORKERS, (npairs * (tid + 1)) // HVX_WORKERS):
            var r = 2 * rp
            var base = res.unsafe_offset(((r // HMX_TILE) * nt) * HMX_TILE_ELEMS + (rp % (HMX_TILE // 2)) * 64)
            var acc0 = SIMD[F32, 32](0)
            var acc1 = SIMD[F32, 32](0)
            for j in range(nt):
                var ab = hmx_rows_to_f32(base.unsafe_offset(j * HMX_TILE_ELEMS).unsafe_load[width=64]())
                acc0 += ab[0] * ab[0]
                acc1 += ab[1] * ab[1]
            var inv0 = _rsqrt_fast[32](SIMD[F32, 32](acc0.reduce_add() / Float32(width) + eps))
            var inv1 = _rsqrt_fast[32](SIMD[F32, 32](acc1.reduce_add() / Float32(width) + eps))
            var x0 = x.unsafe_offset(r * width)
            var x1 = x0.unsafe_offset(width)
            for j in range(nt):
                var ab = hmx_rows_to_f32(base.unsafe_offset(j * HMX_TILE_ELEMS).unsafe_load[width=64]())
                var gv = g.unsafe_load[width=32](j * 32)
                x0.unsafe_store(j * 32, x0.unsafe_load[width=32](j * 32) + ab[0] * inv0 * gv)
                x1.unsafe_store(j * 32, x1.unsafe_load[width=32](j * 32) + ab[1] * inv1 * gv)
    _bar()


@inline(.always)
def _rows_norm_add(x: Pointer[Float32, MutUntrackedOrigin], o: Pointer[Float32, MutUntrackedOrigin],
                   g: Pointer[Float32, ImmUntrackedOrigin], m: Int, width: Int, eps: Float32):
    """x[r] += rmsnorm(o[r]) * g for m rows (the sandwich norms after an operator and after the FFN), rows over the
    workers, then a barrier."""
    var tid = Int(npu_thread_idx())
    if tid < HVX_WORKERS:
        for r in range(tid, m, HVX_WORKERS):
            var orow = o.unsafe_offset(r * width)
            var xr = x.unsafe_offset(r * width)
            var acc = SIMD[F32, 64](0)
            for j in range(0, width, 64):
                var v = orow.unsafe_load[width=64](j)
                acc += v * v
            var inv = _rsqrt_fast[64](SIMD[F32, 64](acc.reduce_add() / Float32(width) + eps))
            for j in range(0, width, 64):
                xr.unsafe_store(j, xr.unsafe_load[width=64](j) + orow.unsafe_load[width=64](j) * inv *
                                g.unsafe_load[width=64](j))
    _bar()


@inline(.always)
def _ffn_layer(
    x: F32Mut,
    xn: F32Mut,
    d: F32Mut,
    e: F32Mut,
    weights: Pointer[UInt8, ImmUntrackedOrigin],
    table: Pointer[UInt32, ImmUntrackedOrigin],
    l: Int,
    kind: Int,
    m: Int,
    vtcm: Pointer[UInt8, MutUntrackedOrigin],
    vtcm_bytes: Int,
    pt: Pointer[UInt64, MutUntrackedOrigin],
):
    """One layer's SwiGLU FFN for m rows. The caller passes row-offset pointers so a 512-row chunk can run the
    attention at 512 and this FFN as two 256-row resident halves."""
    var tid = Int(npu_thread_idx())
    var eps = Float32(NORM_EPS)
    var w = T_LAYER0 + l * PER_LAYER
    var down_kind = Int(table[unsafe_offset=w + 5])
    var fg_kind = Int(PF_KINDS[K_FG])
    var fu_kind = Int(PF_KINDS[K_FU])
    # SwiGLU FFN; the down projection adds into x, or (SANDWICH_NORM) writes xn for the post-FFN norm-add
    var fy = xn if SANDWICH_NORM else x
    var fadd = 0 if SANDWICH_NORM else 1
    var ffn_done = False
    var tn2 = external_call["maxmo_qtimer", UInt64]()
    _rows_norm(xn, x, _ft(weights, table, w + 1), m, HIDDEN, eps)
    comptime if REQUIRES_HADAMARD:   # the gate/up projections read H (s * xn)
        _rot_rows(xn, HIDDEN, _ft(weights, table, T_SIGN_HIDDEN), m, HIDDEN, 1)
        _bar()
    if tid == 0:
        pt[unsafe_offset=33] += external_call["maxmo_qtimer", UInt64]() - tn2
    # PF_FFN_VTCM: the gate projection's output stays in the VTCM as fp16 activation tiles (the low res_bytes),
    # the up projection's unpack turns them into silu(gate) * up in place, and the down projection takes them
    # as its activation: no fp32 gate / up rows in DDR and no SwiGLU pass. Gate and up run in the VTCM above
    # the resident tiles. (Identical on every thread, so all take the same branch and barriers.)  A Hadamard
    # model cannot: its down projection reads H (s * silu(gate) * up), which needs the rows in memory.
    var res_bytes = (m // HMX_TILE) * (INTER // HMX_TILE) * HMX_TILE_BYTES
    # (the projection picks its own group size from the room left; two output-row tiles is the floor here)
    var ffn_vtcm = PF_FFN_VTCM and (not REQUIRES_HADAMARD) and res_bytes + 2 * m * HIDDEN + 2 * HMX_TILE_BYTES + \
        2 * 2 * ((HIDDEN // HMX_TILE + m // HMX_TILE) * HMX_TILE_BYTES +
                 (HIDDEN // HMX_TILE) * FMT_Q4_0_BYTES) <= vtcm_bytes
    if ffn_vtcm:
        var res = vtcm.unsafe_bitcast[Float32]()
        var v2 = vtcm.unsafe_offset(res_bytes)
        _proj(res, INTER, xn, HIDDEN, _wt(weights, table, w + 2), m, INTER, HIDDEN, fg_kind, 8, v2,
              vtcm_bytes - res_bytes, pt)
        _proj(res, INTER, xn, HIDDEN, _wt(weights, table, w + 3), m, INTER, HIDDEN, fu_kind, REUSE | 16, v2,
              vtcm_bytes - res_bytes, pt)
        var ob = m * HIDDEN * 2
        if SANDWICH_NORM and PF_RES_OUT and vtcm_bytes - res_bytes >= ob + 4 * HMX_TILE_BYTES + 2 * (
                (INTER // HMX_TILE + m // HMX_TILE) * HMX_TILE_BYTES + (INTER // HMX_TILE) * FMT_Q4_0_BYTES):
            var rp = vtcm.unsafe_offset(vtcm_bytes - ob)
            _proj(rp.unsafe_bitcast[Float32](), HIDDEN, d, INTER, _wt(weights, table, w + 4), m, HIDDEN, INTER,
                  down_kind, 8 | 2, vtcm, vtcm_bytes - ob, pt)
            _rows_norm_add_res(x, rp.unsafe_bitcast[Float16](),
                               _ft(weights, table, w + (POST_FFN_CONV_SLOT if kind == SCHED_CONV else
                                                        POST_FFN_ATTN_SLOT)), m, HIDDEN, eps)
            ffn_done = True
        else:
            _proj(fy, HIDDEN, d, INTER, _wt(weights, table, w + 4), m, HIDDEN, INTER, down_kind, fadd | 2, vtcm,
                  vtcm_bytes, pt)
    else:
        _proj(d, INTER, xn, HIDDEN, _wt(weights, table, w + 2), m, INTER, HIDDEN, fg_kind, 0, vtcm, vtcm_bytes,
              pt)
    if not ffn_vtcm:
        comptime if PF_SWIGLU_FUSE and (not REQUIRES_HADAMARD):     # silu(gate) * up computed in the down
            _proj(e, INTER, xn, HIDDEN, _wt(weights, table, w + 3), m, INTER, HIDDEN, fu_kind, REUSE, vtcm,
                  vtcm_bytes, pt)
            var tg = external_call["maxmo_qtimer", UInt64]()
            maxmo_hmx_pack_swiglu(vtcm, d, e, m, INTER, INTER)
            _bar()
            if tid == 0:
                pt[unsafe_offset=34] += external_call["maxmo_qtimer", UInt64]() - tg
            _proj(fy, HIDDEN, d, INTER, _wt(weights, table, w + 4), m, HIDDEN, INTER, down_kind, fadd | 2, vtcm,
                  vtcm_bytes, pt)
        else:
            _proj(e, INTER, xn, HIDDEN, _wt(weights, table, w + 3), m, INTER, HIDDEN, fu_kind, REUSE, vtcm,
                  vtcm_bytes, pt)
            var tg = external_call["maxmo_qtimer", UInt64]()
            comptime if PF_SILU_TANH:
                maxmo_silu_mul_tanh_f32(d, d, e, m * INTER)
            else:
                for r in range(m):
                    maxmo_silu_mul_f32(d.unsafe_offset(r * INTER), d.unsafe_offset(r * INTER),
                                       e.unsafe_offset(r * INTER), INTER)
            _bar()
            if tid == 0:
                pt[unsafe_offset=34] += external_call["maxmo_qtimer", UInt64]() - tg
            comptime if REQUIRES_HADAMARD:   # the down projection reads H (s * silu(gate) * up)
                var tr = external_call["maxmo_qtimer", UInt64]()
                _rot_rows(d, INTER, _ft(weights, table, T_SIGN_INTER), m, INTER, 1)
                _bar()
                if tid == 0:
                    pt[unsafe_offset=14] += external_call["maxmo_qtimer", UInt64]() - tr
            _proj(fy, HIDDEN, d, INTER, _wt(weights, table, w + 4), m, HIDDEN, INTER, down_kind, fadd, vtcm, vtcm_bytes,
                  pt)
    comptime if SANDWICH_NORM:
        if not ffn_done:
            _rows_norm_add(x, xn, _ft(weights, table, w + (POST_FFN_CONV_SLOT if kind == SCHED_CONV else
                                                           POST_FFN_ATTN_SLOT)), m, HIDDEN, eps)


@__llvm_metadata(`llvm.hexagon_hvx`)
def mskl_prefill_impl(
    weights: Pointer[UInt8, ImmUntrackedOrigin],
    table: Pointer[UInt32, ImmUntrackedOrigin],
    state: Pointer[UInt8, MutUntrackedOrigin],
    kv: Pointer[Float32, MutUntrackedOrigin],
    gdn: Pointer[Float32, MutUntrackedOrigin],
    conv: Pointer[Float32, MutUntrackedOrigin],
    rope_tab: Pointer[Float32, ImmUntrackedOrigin],
    tokens: Pointer[Int32, ImmUntrackedOrigin],
    pf: Pointer[Float32, MutUntrackedOrigin],
    vtcm: Pointer[UInt8, MutUntrackedOrigin],
    vtcm_bytes: Int,
    m: Int,
    pos0: Int,
    layer_lo: Int,
    layer_n: Int,
    ffn_parts: Int,
    times: Pointer[UInt64, MutUntrackedOrigin],
) abi("C"):
    """Run prompt tokens tokens[0:m] at positions pos0 .. pos0 + m - 1 through layers [layer_lo, layer_lo + layer_n)
    of one weight base, then the decode final norm, LM head and argmax on the last row (logits in the state's LOGITS
    slot, the token in ctrl[8]) when that range ends the model.

    A resident model passes (0, n_layers) and this is the whole schedule.  A windowed model passes one window's
    range per call: the residual stays in the `pf` work area between calls, the embedding runs only for layer_lo==0,
    and only the call whose range ends at the last layer copies the last row into the state's X slot for the head.
    `ffn_parts` is the number of equal FFN row groups the runtime derived from the VTCM budget (1 = unsplit); each
    group's rows stay a 32-row multiple.
    `times[l]` gets layer l's qtimer ticks (only the layers this call ran); `times[64 + 16]` the total ticks spent in
    projections."""
    check_contract()
    comptime assert ATTN_QK_NORM, "mskl_prefill: ATTN_QK_NORM=False is not implemented"
    comptime assert not (ATTN_GATE_MODE == 2 and not PF_ATTN_HMX), (
        "mskl_prefill: ATTN_GATE_MODE=2 needs PF_ATTN_HMX")
    comptime if HMX_THREADS == 0:
        return
    device_assert(ffn_parts >= 1 and ffn_parts <= m // HMX_TILE and (m // HMX_TILE) % ffn_parts == 0,
                  "prefill: ffn row groups")
    var tid = Int(npu_thread_idx())
    var sv = StateView(state, table, STATE_BYTES)
    var eps = Float32(NORM_EPS)
    var x = pf
    var xn = x.unsafe_offset(m * HIDDEN)
    var a = xn.unsafe_offset(m * HIDDEN)
    var b = a.unsafe_offset(m * A_W)
    var c = b.unsafe_offset(m * B_W)
    var d = c.unsafe_offset(m * C_W)
    var e = d.unsafe_offset(m * INTER)
    var pt = times.unsafe_offset(64)       # per-projection timer scratch; pt[16] accumulates projection time
    # Read the layer-stop probe before the timer clear below (pt[63] is times[127]).
    var total = Int(table[unsafe_offset=0])
    var lo = layer_lo
    var hi = layer_lo + layer_n
    var stop = Int(times[unsafe_offset=127])
    if stop > 0 and stop < hi:
        hi = stop
    if hi < lo:
        hi = lo
    _bar()                                 # every thread has read the stop before pt[63] is cleared below
    if tid == 0:
        pt[unsafe_offset=14] = 0   # FFN inter-width rotation
        pt[unsafe_offset=16] = 0   # projections
        pt[unsafe_offset=17] = 0   # GDN conv rows
        pt[unsafe_offset=18] = 0   # GDN recurrence
        for i in range(20, 64):
            pt[unsafe_offset=i] = 0   # attention [20..23], GDN chunk [24..28], projection phases [29..32],
                                      # norms [33], SwiGLU [34], q / k norm + RoPE + KV append [35], attention [36],
                                      # q|k|v projection wall [62], o projection wall [63]
    var scratch = sv.get(StateSlots.SCRATCH).unsafe_ptr()
    var embed_w = weights.unsafe_offset(Int(table[unsafe_offset=T_EMBED]))

    # Embedding, one row per token (the decode gather).  The encoding follows the weight family
    # (TERNARY_WEIGHTS), not the rotation: the 27B is t2 without a Hadamard.  A Hadamard model then rotates the
    # whole chunk once (its residual basis is s * (H z)); a window past the first resumes from the residual the
    # previous window left in `x`, exactly like the decode path's layer window.
    if lo == 0:
        for r in range(m):
            comptime if TERNARY_WEIGHTS:
                maxmo_embed_t2(x.unsafe_offset(r * HIDDEN), embed_w, Int(tokens[unsafe_offset=r]))
            else:
                maxmo_embed_f32(x.unsafe_offset(r * HIDDEN), embed_w, Int(tokens[unsafe_offset=r]))
        _bar()
        comptime if REQUIRES_HADAMARD:
            _rot_rows(x, HIDDEN, _ft(weights, table, T_SIGN_HIDDEN), m, HIDDEN, 0)
            _bar()

    # times[127] != 0 stops after that many layers (prefill_layer_probe.py; the host writes it, 0 = all)
    for l in range(lo, hi):
        var t0 = external_call["maxmo_qtimer", UInt64]()
        var w = T_LAYER0 + l * PER_LAYER
        var sched = table[unsafe_offset=w + 15]
        var kind = Int(sched & 0xFF)
        var slot = Int(sched >> 8)
        var plan = table[unsafe_offset=T_PLAN0 + l]
        var window = Int(plan & 0xFFFF)
        var rope_index = Int((plan >> 16) & 0xFF)
        var down_kind = Int(table[unsafe_offset=w + 5])
        var tn = external_call["maxmo_qtimer", UInt64]()
        _rows_norm(xn, x, _ft(weights, table, w + 0), m, HIDDEN, eps)
        if tid == 0:
            pt[unsafe_offset=33] += external_call["maxmo_qtimer", UInt64]() - tn
        if kind == SCHED_GDN:
            var S = gdn.unsafe_offset(slot * GDN_S_ELEMS)
            var cs = conv.unsafe_offset(slot * GDN_CONV_ELEMS)
            comptime if REQUIRES_HADAMARD:
                # beta / alpha are the f32 folds over the *unrotated* normed row: run them first, then rotate
                # the normed rows in place and hand them to the ternary qkv / gate projections.
                _proj(c, C_W, xn, HIDDEN, _wt(weights, table, w + 8), m, GDN_AB_PAD, HIDDEN, Int(PF_KINDS[K_BETA]), 0,
                      vtcm, vtcm_bytes, pt)
                _proj(c.unsafe_offset(GDN_AB_PAD), C_W, xn, HIDDEN, _wt(weights, table, w + 9), m, GDN_AB_PAD, HIDDEN,
                      Int(PF_KINDS[K_ALPHA]), REUSE, vtcm, vtcm_bytes, pt)
                _rot_rows(xn, HIDDEN, _ft(weights, table, T_SIGN_HIDDEN), m, HIDDEN, 1)
                _bar()
                _proj(a, A_W, xn, HIDDEN, _wt(weights, table, w + 6), m, GDN_CH, HIDDEN, Int(PF_KINDS[K_QKV]), 0,
                      vtcm, vtcm_bytes, pt)
                _proj(b, B_W, xn, HIDDEN, _wt(weights, table, w + 7), m, GDN_H * GDN_D, HIDDEN,
                      Int(PF_KINDS[K_GDNGATE]), REUSE, vtcm, vtcm_bytes, pt)
            else:
                _proj(a, A_W, xn, HIDDEN, _wt(weights, table, w + 6), m, GDN_CH, HIDDEN, Int(PF_KINDS[K_QKV]), 0,
                      vtcm, vtcm_bytes, pt)
                _proj(b, B_W, xn, HIDDEN, _wt(weights, table, w + 7), m, GDN_H * GDN_D, HIDDEN,
                      Int(PF_KINDS[K_GDNGATE]), REUSE, vtcm, vtcm_bytes, pt)
                # beta / alpha: GDN_H outputs each, padded to whole 32-row tiles (GDN_AB_PAD), so they run through
                # HMX as one GDN_AB_PAD-wide projection each; only the first GDN_H columns are read.
                _proj(c, C_W, xn, HIDDEN, _wt(weights, table, w + 8), m, GDN_AB_PAD, HIDDEN, Int(PF_KINDS[K_BETA]),
                      REUSE, vtcm, vtcm_bytes, pt)
                _proj(c.unsafe_offset(GDN_AB_PAD), C_W, xn, HIDDEN, _wt(weights, table, w + 9), m, GDN_AB_PAD,
                      HIDDEN, Int(PF_KINDS[K_ALPHA]), REUSE, vtcm, vtcm_bytes, pt)
            # The causal conv over all m rows, each worker carrying its channels' history (one barrier); its
            # GDN_CH-wide rows go into d and e (unused until the FFN), 2 * INTER >= GDN_CH floats per row. Then
            # every head's recurrence runs over all m rows with its state in VTCM (one barrier for the whole step).
            comptime assert 2 * INTER >= GDN_CH, "the conv output rows must fit the d | e work area"
            var tc = external_call["maxmo_qtimer", UInt64]()
            maxmo_gdn_conv_rows_f32(d, GDN_CH, a, A_W, cs, _ft(weights, table, w + 11), m)
            _bar()
            var ts = external_call["maxmo_qtimer", UInt64]()
            comptime if PF_GDN_CHUNK:
                maxmo_gdn_chunk_f32(S, d, GDN_CH, c, C_W, _ft(weights, table, w + 12), _ft(weights, table, w + 13), b,
                                    B_W, _ft(weights, table, w + 14), a, A_W, m, vtcm, vtcm_bytes,
                                    pt.unsafe_offset(24))
            else:
                maxmo_gdn_rows_f32(S, d, GDN_CH, c, C_W, _ft(weights, table, w + 12), _ft(weights, table, w + 13), b,
                                   B_W, _ft(weights, table, w + 14), a, A_W, m, vtcm.unsafe_bitcast[Float32]())
            _bar()
            if tid == 0:
                pt[unsafe_offset=17] += ts - tc
                pt[unsafe_offset=18] += external_call["maxmo_qtimer", UInt64]() - ts
            comptime if REQUIRES_HADAMARD:   # the ssm_out projection reads H (s * mixer output)
                comptime assert GDN_H * GDN_D == HIDDEN, "the GDN output is rotated with the hidden-width sign"
                comptime if GDN_KH != GDN_H:
                    # Shared q/k heads: the fold is in the training (grouped) order; regroup the value heads
                    # into xn (dead after the projections that read it) and rotate there.
                    _group_heads_rows(xn, HIDDEN, a, A_W, m)
                    _bar()
                    _rot_rows(xn, HIDDEN, _ft(weights, table, T_SIGN_HIDDEN), m, GDN_H * GDN_D, 1)
                    _bar()
                    _proj(x, HIDDEN, xn, HIDDEN, _wt(weights, table, w + 10), m, HIDDEN, GDN_H * GDN_D,
                          Int(PF_KINDS[K_SSMOUT]), 1, vtcm, vtcm_bytes, pt)
                else:
                    _rot_rows(a, A_W, _ft(weights, table, T_SIGN_HIDDEN), m, GDN_H * GDN_D, 1)
                    _bar()
                    _proj(x, HIDDEN, a, A_W, _wt(weights, table, w + 10), m, HIDDEN, GDN_H * GDN_D,
                          Int(PF_KINDS[K_SSMOUT]), 1, vtcm, vtcm_bytes, pt)
            else:
                _proj(x, HIDDEN, a, A_W, _wt(weights, table, w + 10), m, HIDDEN, GDN_H * GDN_D,
                      Int(PF_KINDS[K_SSMOUT]), 1, vtcm, vtcm_bytes, pt)
        elif kind == SCHED_ATTN:
            var kc = kv.unsafe_offset(slot * ATTN_KV_ELEMS)
            var vc = kc.unsafe_offset(KV_LAYER_HALF)
            var tq = external_call["maxmo_qtimer", UInt64]()
            comptime if REQUIRES_HADAMARD:   # q / k / v read H (s * xn)
                _rot_rows(xn, HIDDEN, _ft(weights, table, T_SIGN_HIDDEN), m, HIDDEN, 1)
                _bar()
            _proj(a, A_W, xn, HIDDEN, _wt(weights, table, w + 6), m, N_Q * ATTN_QSTRIDE, HIDDEN,
                  Int(PF_KINDS[K_Q]), 0, vtcm, vtcm_bytes, pt)
            _proj(b, B_W, xn, HIDDEN, _wt(weights, table, w + 7), m, N_KV * HD, HIDDEN, Int(PF_KINDS[K_K]), REUSE,
                  vtcm, vtcm_bytes, pt)
            _proj(c, C_W, xn, HIDDEN, _wt(weights, table, w + 8), m, N_KV * HD, HIDDEN, Int(PF_KINDS[K_V]), REUSE,
                  vtcm, vtcm_bytes, pt)
            comptime if ATTN_GATE_MODE == 2:   # N_Q gates per row (packed as one 32-row tile) into e, unused here
                comptime assert N_Q <= 32 and INTER >= 32, "the head gates are one output tile"
                _proj(e, INTER, xn, HIDDEN, _wt(weights, table, w + ATTN_GATE_SLOT), m, 32, HIDDEN,
                      Int(PF_KINDS[K_GDNGATE]), REUSE, vtcm, vtcm_bytes, pt)
            if tid == 0:
                pt[unsafe_offset=62] += external_call["maxmo_qtimer", UInt64]() - tq     # q | k | v projections
            var tr = external_call["maxmo_qtimer", UInt64]()
            maxmo_qk_rope_rows_f32(a, A_W, b, B_W, _ft(weights, table, w + Q_NORM_SLOT),
                                   _ft(weights, table, w + K_NORM_SLOT),
                                   rope_tab.unsafe_offset(rope_index * ROPE_TABLE_ELEMS), pos0, m, eps)
            _bar()
            maxmo_kv_append_rows_f32(kc, vc, b, B_W, c, C_W, pos0, m)
            _bar()
            var ta = external_call["maxmo_qtimer", UInt64]()
            comptime if PF_ATTN_HMX:
                maxmo_attn_prefill_f32(d, INTER, a, A_W, kc, vc, pos0, m, window, vtcm, vtcm_bytes, pt.unsafe_offset(20),
                                       e, INTER)
                _bar()
            if tid == 0:
                pt[unsafe_offset=35] += ta - tr
                pt[unsafe_offset=36] += external_call["maxmo_qtimer", UInt64]() - ta
            for r in range(0 if PF_ATTN_HMX else m):
                var qr = a.unsafe_offset(r * A_W)
                var kv_len = pos0 + r + 1
                comptime if PF_ATTN_FAST:
                    if kv_len >= ATTN_FAST_MIN:
                        maxmo_attn_f32_fast(d.unsafe_offset(r * INTER), qr, kc, vc, scratch, qr, kv_len, window)
                    else:
                        maxmo_attn_f32(d.unsafe_offset(r * INTER), qr, kc, vc, scratch, qr, kv_len, window)
                else:
                    maxmo_attn_f32(d.unsafe_offset(r * INTER), qr, kc, vc, scratch, qr, kv_len, window)
                _bar()
            comptime if REQUIRES_HADAMARD:   # the o projection reads H (s * attention output)
                _rot_rows(d, INTER, _ft(weights, table, T_SIGN_HIDDEN), m, HIDDEN, 1)
                _bar()
            var tob = external_call["maxmo_qtimer", UInt64]()
            comptime if SANDWICH_NORM:   # o = attn_output(d), then x += rmsnorm(o) * post_attention_norm
                var ob = m * HIDDEN * 2
                if PF_RES_OUT and _res_fits(m, N_Q * HD, ob, vtcm_bytes):
                    var rp = vtcm.unsafe_offset(vtcm_bytes - ob)
                    _proj(rp.unsafe_bitcast[Float32](), HIDDEN, d, INTER, _wt(weights, table, w + 9), m, HIDDEN,
                          N_Q * HD, Int(PF_KINDS[K_O]), 8, vtcm, vtcm_bytes - ob, pt)
                    _rows_norm_add_res(x, rp.unsafe_bitcast[Float16](), _ft(weights, table, w + POST_OP_ATTN_SLOT), m,
                                       HIDDEN, eps)
                else:
                    _proj(xn, HIDDEN, d, INTER, _wt(weights, table, w + 9), m, HIDDEN, N_Q * HD,
                          Int(PF_KINDS[K_O]), 0, vtcm, vtcm_bytes, pt)
                    _rows_norm_add(x, xn, _ft(weights, table, w + POST_OP_ATTN_SLOT), m, HIDDEN, eps)
            else:
                _proj(x, HIDDEN, d, INTER, _wt(weights, table, w + 9), m, HIDDEN, N_Q * HD, Int(PF_KINDS[K_O]), 1,
                      vtcm, vtcm_bytes, pt)
            if tid == 0:
                pt[unsafe_offset=63] += external_call["maxmo_qtimer", UInt64]() - tob    # o projection (+ norm)
        elif kind == SCHED_CONV:
            # LFM gated short conv: in_proj -> B|C|X rows in a, the conv over all rows into d, out_proj
            var cs = conv.unsafe_offset(LFM_CONV_OFFSET + slot * LFM_CONV_ELEMS)
            comptime if LFM_CONV_ELEMS > 0:     # the branch is dead (and its shapes irrelevant) without conv layers
                comptime assert A_W >= 3 * HIDDEN and INTER >= HIDDEN, "conv rows fit the a and d work areas"
            _proj(a, A_W, xn, HIDDEN, _wt(weights, table, w + 6), m, 3 * HIDDEN, HIDDEN, Int(PF_KINDS[K_CONVIN]), 0,
                  vtcm, vtcm_bytes, pt)
            var tc = external_call["maxmo_qtimer", UInt64]()
            maxmo_lfm_shortconv_rows_f32(d, INTER, a, A_W, cs, _ft(weights, table, w + 8), m)
            _bar()
            if tid == 0:
                pt[unsafe_offset=17] += external_call["maxmo_qtimer", UInt64]() - tc
            comptime if SANDWICH_NORM:
                var ob = m * HIDDEN * 2
                if PF_RES_OUT and _res_fits(m, HIDDEN, ob, vtcm_bytes):
                    var rp = vtcm.unsafe_offset(vtcm_bytes - ob)
                    _proj(rp.unsafe_bitcast[Float32](), HIDDEN, d, INTER, _wt(weights, table, w + 7), m, HIDDEN,
                          HIDDEN, Int(PF_KINDS[K_CONVOUT]), 8, vtcm, vtcm_bytes - ob, pt)
                    _rows_norm_add_res(x, rp.unsafe_bitcast[Float16](), _ft(weights, table, w + POST_OP_CONV_SLOT), m,
                                       HIDDEN, eps)
                else:
                    _proj(xn, HIDDEN, d, INTER, _wt(weights, table, w + 7), m, HIDDEN, HIDDEN,
                          Int(PF_KINDS[K_CONVOUT]), 0, vtcm, vtcm_bytes, pt)
                    _rows_norm_add(x, xn, _ft(weights, table, w + POST_OP_CONV_SLOT), m, HIDDEN, eps)
            else:
                _proj(x, HIDDEN, d, INTER, _wt(weights, table, w + 7), m, HIDDEN, HIDDEN, Int(PF_KINDS[K_CONVOUT]), 1,
                      vtcm, vtcm_bytes, pt)
        var part_count = 1
        var ffn_m = m
        comptime if PF_MIXED_FFN:
            # The runtime derives the group count from the VTCM budget (the smallest divisor of m/32 whose
            # down-projection activation fits), so every chunk the host is told about runs as priced.
            if ffn_parts > 1:
                part_count = ffn_parts
                ffn_m = m // part_count
        for fh in range(part_count):
            _ffn_layer(x.unsafe_offset(fh * ffn_m * HIDDEN), xn.unsafe_offset(fh * ffn_m * HIDDEN),
                       d.unsafe_offset(fh * ffn_m * INTER), e.unsafe_offset(fh * ffn_m * INTER),
                       weights, table, l, kind, ffn_m, vtcm, vtcm_bytes, pt)
        if tid == 0:
            times[unsafe_offset=l] = external_call["maxmo_qtimer", UInt64]() - t0

    # The last row's residual goes to the state's X slot; decode's final norm, head and argmax take it from there.
    # Only the call whose range ends the model does this: a window in the middle leaves the residual in `pf` for the
    # next window, and the probe's early stop keeps the old whole-model tail.
    if layer_lo + layer_n == total:
        var last = x.unsafe_offset((m - 1) * HIDDEN)
        var xs = sv.get(StateSlots.X).unsafe_ptr()
        if tid < HVX_WORKERS:
            for j in range(tid * 64, HIDDEN, HVX_WORKERS * 64):
                xs.unsafe_store(j, last.unsafe_load[width=64](j))
        _bar()
