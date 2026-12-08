"""Dense-LLM decode_step mega-kernel. Shape constants and the layer schedule are generated from
maxmo/model/<model>.py; the kernel itself is model-agnostic. Every layer reads its mixing primitive
and state slot from the offset table (slot 15), then runs the shared HVX primitive for that kind:
embedding -> n_layers -> final norm -> tied q6c head -> argmax, one call per token.

Byte offsets of every weight / activation / state buffer come from an offset table the host writes
(maxmo/layout.py reads it; the arena ABI is recorded in kernels/PROVENANCE.md). Activations are fp32
between ops and int8-quantized (per 32-element block) at each projection's input; GEMVs use vrmpybus.
A barrier separates every phase (implemented by the MAX skel shim, kernels/src/shim/max_runtime.c).
"""

from std.ffi import external_call
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from qaic_std.target import npu_thread_idx
from model_gen import (
    ATTN_GATE_MODE, ATTN_GATE_SLOT, ATTN_KV_ELEMS, ATTN_QK_NORM, ATTN_QSTRIDE, CTX,
    GDN_CH, GDN_CONV_ELEMS, GDN_D, GDN_H, GDN_KH, GDN_S_ELEMS, HD, HEAD_KIND, HIDDEN,
    HVX_WORKERS, INTER, K_NORM_SLOT, KV_LAYER_HALF, LAYERS, LAYER_PLANS, LFM_CONV_ELEMS, LFM_CONV_OFFSET,
    N_KV, N_Q, NORM_EPS, PER_LAYER, POST_FFN_ATTN_SLOT, POST_FFN_CONV_SLOT,
    POST_OP_ATTN_SLOT, POST_OP_CONV_SLOT, Q_NORM_SLOT, ROPE_HALF, ROPE_TABLE_ELEMS, THREADS,
    SANDWICH_NORM, SCHED_ATTN, SCHED_CONV, SCHED_GDN,
    REQUIRES_HADAMARD, HADAMARD_BLOCK, HADAMARD_INV_SQRT,
    TERNARY_WEIGHTS, GDN_AB_T2, GDN_V_GROUPED, NVFP4_WEIGHTS,
    T_EMBED, T_FNORM, T_HEAD, T_LAYER0, T_PLAN0, T_SIGN_HIDDEN, T_SIGN_INTER, VOCAB, VOCAB_PAD,
)
from attn_gdn import maxmo_gdn_conv_f32, maxmo_gdn_gatenorm_f32, maxmo_gdn_step_f32, maxmo_gdn_step_norm_f32
from attn_gqa import maxmo_attn_f32, maxmo_kv8_convert, maxmo_kv_append_f32
from attn_gqa_fast import maxmo_attn_f32_fast
from conv_short import maxmo_lfm_shortconv_f32
from elementwise import maxmo_add_f32, maxmo_silu_mul_f32
from embed import maxmo_embed_f32
from formats import Q4_0, Q4_1, Q5_K, Q6C, Q6_K, Q8_0, WeightFormat
from gemv_i8 import gemv, gemv_add, gemv_attn, gemv_two, maxmo_gemv_batch, maxmo_gemv_i8
from gemv_i8_gate_up import maxmo_gemv_silu_quant, maxmo_gemv_silu_quant_dma, maxmo_gemv_silu_quant_dma2, maxmo_gemv_up_silu_quant, maxmo_silu_quant_f32
from norm import maxmo_norm_quant, maxmo_rmsnorm_add_f32, maxmo_rmsnorm_f32
from prim_dma import DMA_SLOT, _dma_start
from prim_hvx import _l2fetch_range
from quant_act import maxmo_quant_act
from rope import maxmo_rope_f32
from tune import (T2_PRIME, AB_PREFETCH, HEAD_GROUP, LAYER_GROUP, DMA_MIN_N, GATEUP_SPLIT, ATTN_FAST_MIN,
                  GATEUP_FUSE_UP, ATTN_K8, ATTN_V8, QKNR_FUSE, GEMV_PRIME)
from decode_prefill import PF_ROW_FLOATS, mskl_prefill_impl

# Ternary (PrismML) models: generated REQUIRES_HADAMARD selects the t2 GEMV and the
# blockwise Hadamard.  The import is unconditional so the symbols resolve for any
# model, but the call sites are `comptime if`, so a model with the constant False
# emits neither module and its object code is unchanged.
from embed import maxmo_embed_t2
from gemv_t2 import _t2_tile_bytes, maxmo_gemv_t2, maxmo_t2_prime
# NVFP4 (Inkling / Qwen3.5-9B-NVFP4): a model-wide weight family.  The import is
# unconditional and the call sites are `comptime if`, so the existing models emit
# neither the module nor a changed function body.
from gemv_nvfp4 import maxmo_gemv_nvfp4
from hadamard_fwht import maxmo_fwht_sign_f32, maxmo_fwht_quant_f32
from decode_contract import check_contract
from prim_assert import device_assert
from prim_state import StateView
from prim_tile import _q4_0_tile_bytes
from model_gen import (
    FMT_Q4_0_BYTES, FMT_Q4_1_BYTES, FMT_Q5_K_BYTES, FMT_Q6C_BYTES, FMT_Q6C_ELEMS, FMT_Q6_K_BYTES, FMT_Q6_K_ELEMS,
    FMT_Q8_0_BYTES, KIND_Q4_0, KIND_Q4_1, KIND_Q6C, KIND_Q6_K, KIND_Q8_0, STATE_BYTES, StateSlots,
)
from model_gen import (
    PH_START, PH_EMBED, PH_TOP_NORM, PH_ATTN_QKV_BEGIN,
    PH_ATTN_QKV, PH_QK_NORM, PH_ROPE, PH_KV_APPEND,
    PH_ATTENTION, PH_ATTN_QUANT, PH_ATTN_O, PH_GDN_QKVZ_BEGIN,
    PH_GDN_QKVZ, PH_GDN_CONV, PH_GDN_STEP,
    PH_GDN_QUANT, PH_GDN_O, PH_POST_OP_NORM, PH_FFN_NORM,
    PH_GATE_UP, PH_GATE_UP_END, PH_FFN_DOWN_BEGIN, PH_FFN_DOWN,
    PH_POST_FFN_NORM, PH_FINAL_NORM, PH_HEAD, PH_ARGMAX,
    PH_DONE, PH_CONV_QKV_BEGIN, PH_CONV_QKV, PH_SHORTCONV,
    PH_CONV_QUANT, PH_CONV_O,
)



@inline(.always)
def _bar():
    external_call["npu_barrier", NoneType]()



@inline(.always)
def _pm(prof: Pointer[UInt64, MutUntrackedOrigin], on: Bool, tid: Int, site: Int):
    """Phase stamp (thread 0, only when profiling): entry = site << 32 | qtimer low 32 bits; prof[0] is the count."""
    if on and tid == 0:
        var n = Int(prof[unsafe_offset=0]) + 1
        if n < 1024:
            prof[unsafe_offset=n] = (UInt64(site) << 32) | (external_call["maxmo_qtimer", UInt64]() & 0xFFFFFFFF)
            prof[unsafe_offset=0] = UInt64(n)


@inline(.always)
def _dma_fits(k: Int, kind: Int) -> Bool:
    """True when one 32-row tile of this quant kind fits a DMA slot (e.g. not Qwen3-4B ffn_down, K=9728)."""
    var kk = kind & 7
    var tb = ((k // FMT_Q6C_ELEMS) * FMT_Q6C_BYTES) if kk == KIND_Q6C else ((k // FMT_Q6_K_ELEMS) * FMT_Q6_K_BYTES if kk == KIND_Q6_K else (k // 32) * (FMT_Q4_0_BYTES if kk == KIND_Q4_0 else FMT_Q4_1_BYTES if kk == KIND_Q4_1 else FMT_Q8_0_BYTES if kk == KIND_Q8_0 else FMT_Q5_K_BYTES))
    return tb <= DMA_SLOT


@inline(.always)
def _prime(tid: Int, w: Pointer[UInt8, ImmUntrackedOrigin], k: Int, n: Int, kind: Int) -> Int:
    """GEMV_PRIME: start this worker's first DMA group of the next GEMV into slot 0 now, so its fetch overlaps
    the barrier and the norm/quant phases before it. Returns the GEMV kind bit (32) that tells the ring its
    first group is already in flight; 0 when the GEMV would not use DMA (then nothing was started)."""
    comptime if TERNARY_WEIGHTS:
        return 0   # sized for the q4/q8 tiles; the ternary GEMV is primed by _pt (maxmo_t2_prime) instead
    comptime if NVFP4_WEIGHTS:
        return 0   # the NVFP4 tile may exceed the slot; its ring has no prime caller yet
    comptime if GEMV_PRIME:
        var kk = kind & 7
        var tb = (k // 32) * (FMT_Q4_0_BYTES if kk == KIND_Q4_0 else FMT_Q4_1_BYTES if kk == KIND_Q4_1 else FMT_Q8_0_BYTES if kk == KIND_Q8_0 else FMT_Q5_K_BYTES)
        if n >= DMA_MIN_N and kk <= 3 and tb <= DMA_SLOT and tid < HVX_WORKERS:
            var g = max(1, min(LAYER_GROUP, DMA_SLOT // tb))
            var tiles = (n + 31) // 32
            if tid < (tiles + g - 1) // g:
                _dma_start(tid, 0, w.unsafe_offset(tid * g * tb), min(g, tiles - tid * g) * tb)
                return 32
    return 0


@inline(.always)
def _g[Fmt: WeightFormat](y: Pointer[Float32, MutUntrackedOrigin], a8: Pointer[UInt8, MutUntrackedOrigin],
                        w: Pointer[UInt8, ImmUntrackedOrigin], k: Int, n: Int, bits: Int):
    """Layer projection in one compile-time weight format; `bits` carries the DMA/prime flags."""
    comptime if NVFP4_WEIGHTS:
        maxmo_gemv_nvfp4(y, a8, w, k, n, 1 if (bits & 32) != 0 else 0)
        return
    comptime if TERNARY_WEIGHTS:
        maxmo_gemv_t2(y, a8, w, k, n, 1 if (bits & 32) != 0 else 0)
        return
    var flags = bits
    if n >= DMA_MIN_N and _dma_fits(k, Fmt.KIND):
        flags |= 16
    else:
        flags &= ~32
    gemv[Fmt, 1](y, a8, w, k, n, flags, 1 | (LAYER_GROUP << 24))


@inline(.always)
def _ga[Fmt: WeightFormat](y: Pointer[Float32, MutUntrackedOrigin], a8: Pointer[UInt8, MutUntrackedOrigin],
                         w: Pointer[UInt8, ImmUntrackedOrigin], x: Pointer[Float32, MutUntrackedOrigin],
                         k: Int, n: Int, bits: Int):
    """Projection whose output is immediately added into the residual x."""
    comptime if NVFP4_WEIGHTS:
        maxmo_gemv_nvfp4(y, a8, w, k, n, 1 if (bits & 32) != 0 else 0)
        _bar()
        maxmo_add_f32(x, y, n)
        return
    var flags = bits
    if n >= DMA_MIN_N and _dma_fits(k, Fmt.KIND):
        flags |= 16
    else:
        flags &= ~32
    gemv_add[Fmt](y, a8, w, x, k, n, flags, 1 | (LAYER_GROUP << 24))


@inline(.always)
def _gr[Fmt: WeightFormat](o: Pointer[Float32, MutUntrackedOrigin], a8: Pointer[UInt8, MutUntrackedOrigin],
                         w: Pointer[UInt8, ImmUntrackedOrigin], x: Pointer[Float32, MutUntrackedOrigin],
                         k: Int, n: Int, bits: Int):
    """Projection whose output is added into the residual x.  The ternary and NVFP4 GEMVs have no fused-add
    variant, so they land in `o` first and a second phase adds it; the caller's next barrier publishes the sum."""
    comptime if NVFP4_WEIGHTS:
        maxmo_gemv_nvfp4(o, a8, w, k, n, 1 if (bits & 32) != 0 else 0)
        _bar()
        maxmo_add_f32(x, o, n)
    elif TERNARY_WEIGHTS:
        maxmo_gemv_t2(o, a8, w, k, n, 1 if (bits & 32) != 0 else 0)
        _bar()
        maxmo_add_f32(x, o, n)
    else:
        _ga[Fmt](o, a8, w, x, k, n, bits)


@inline(.always)
def _g_down(y: Pointer[Float32, MutUntrackedOrigin], a8: Pointer[UInt8, MutUntrackedOrigin],
            w: Pointer[UInt8, ImmUntrackedOrigin], k: Int, n: Int, bits: Int, kind: Int):
    """FFN down projection: q4_1 on the mixed layers, q4_0 otherwise, selected once per layer."""
    comptime if NVFP4_WEIGHTS:
        # The format tag is unused on an NVFP4 family; _g dispatches on the generated constant.
        _g[Q4_0](y, a8, w, k, n, bits)
    else:
        if kind == KIND_Q4_1:
            _g[Q4_1](y, a8, w, k, n, bits)
        else:
            _g[Q4_0](y, a8, w, k, n, bits)


@inline(.always)
def _ga_down(y: Pointer[Float32, MutUntrackedOrigin], a8: Pointer[UInt8, MutUntrackedOrigin],
             w: Pointer[UInt8, ImmUntrackedOrigin], x: Pointer[Float32, MutUntrackedOrigin],
             k: Int, n: Int, bits: Int, kind: Int):
    """FFN down projection with the residual add, format selected once per layer."""
    comptime if NVFP4_WEIGHTS:
        _ga[Q4_0](y, a8, w, x, k, n, bits)
    else:
        if kind == KIND_Q4_1:
            _ga[Q4_1](y, a8, w, x, k, n, bits)
        else:
            _ga[Q4_0](y, a8, w, x, k, n, bits)


@inline(.always)
def _head(logits: Pointer[Float32, MutUntrackedOrigin], a8: Pointer[UInt8, MutUntrackedOrigin], head_w: Pointer[UInt8, ImmUntrackedOrigin]):
    """The LM head: VOCAB_PAD logits from the final activation packet (ternary or int8 head, by weight family).
    The last 32-row tile runs past VOCAB; the argmax ignores the padded tail."""
    comptime if TERNARY_WEIGHTS:
        maxmo_gemv_t2(logits, a8, head_w, HIDDEN, VOCAB_PAD, 0)
    elif HEAD_KIND == KIND_Q6_K:
        gemv[Q6_K, 1](logits, a8, head_w, HIDDEN, VOCAB_PAD, 16, 1 | (HEAD_GROUP << 24))
    elif HEAD_KIND == KIND_Q4_0:
        gemv[Q4_0, 1](logits, a8, head_w, HIDDEN, VOCAB_PAD, 16, 1 | (HEAD_GROUP << 24))
    else:
        gemv[Q6C, 1](logits, a8, head_w, HIDDEN, VOCAB_PAD, 16, 1 | (HEAD_GROUP << 24))


@inline(.always)
def _rot(x: Pointer[Float32, MutUntrackedOrigin], signs: Pointer[Float32, ImmUntrackedOrigin], width: Int, sign_first: Int):
    """Blockwise normalized Hadamard with the explicit sign (sign_first=1: H (s*x); 0: s*(H x)), in place."""
    maxmo_fwht_sign_f32(x, signs, width, sign_first, Float32(HADAMARD_INV_SQRT))


@inline(.always)
def _group_heads(dst: Pointer[Float32, MutUntrackedOrigin], src: Pointer[Float32, MutUntrackedOrigin], tid: Int):
    """Value heads tiled [rep][k] -> grouped [k][rep] (the order a v-grouped fold was computed in).
    Head h = r * GDN_KH + k lands in slot k * (GDN_H // GDN_KH) + r."""
    if tid >= HVX_WORKERS:
        return
    comptime rep = GDN_H // GDN_KH
    for h in range(tid, GDN_H, HVX_WORKERS):
        var r = h // GDN_KH
        var k = h % GDN_KH
        var d = (k * rep + r) * GDN_D
        dst.unsafe_store(d, src.unsafe_load[width=64](h * GDN_D))
        dst.unsafe_store(d + 64, src.unsafe_load[width=64](h * GDN_D + 64))


@inline(.always)
def _prefetch_ab(w: Pointer[Float32, ImmUntrackedOrigin], k: Int, n: Int, tid: Int):
    """l2fetch this worker's contiguous rows of an alpha/beta matrix (see _mv_f32 under AB_PREFETCH)."""
    if tid >= HVX_WORKERS:
        return
    var per = n // HVX_WORKERS
    _l2fetch_range(w.unsafe_offset(tid * per * k).unsafe_bitcast[UInt8](), per * k * 4)


@inline(.always)
def _pt(w: Pointer[UInt8, ImmUntrackedOrigin], k: Int, n: Int) -> Int:
    """T2_PRIME: start this worker's first tile of the next ternary GEMV now; returns kind bit 5 for that GEMV
    (0 when the GEMV will not use the ring, so nothing was started)."""
    comptime if TERNARY_WEIGHTS and T2_PRIME:
        if _t2_tile_bytes(k) <= DMA_SLOT:
            maxmo_t2_prime(w, k, n)
            return 32
    return 0


@inline(.always)
def _rotq(x: Pointer[Float32, MutUntrackedOrigin], signs: Pointer[Float32, ImmUntrackedOrigin], a8: Pointer[UInt8, MutUntrackedOrigin], width: Int):
    """H (s*x) and its int8 activation packet in one call (single stage, perm=1); the caller's next barrier publishes a8."""
    maxmo_fwht_quant_f32(x, signs, a8, width, Float32(HADAMARD_INV_SQRT))


@inline(.always)
def _norm_prep(xn: Pointer[Float32, MutUntrackedOrigin], a8: Pointer[UInt8, MutUntrackedOrigin], x: Pointer[Float32, MutUntrackedOrigin],
               gamma: Pointer[Float32, ImmUntrackedOrigin], signs: Pointer[Float32, ImmUntrackedOrigin], eps: Float32, two: Int, perm: Int):
    """RMSNorm of the residual x into xn, then the activation packet a projection reads, in a8.
    The int8 family fuses both (maxmo_norm_quant). A ternary model normalizes first and then builds the
    t2 packet (single stage, permuted), rotating the normed vector when the model also lives in the
    Hadamard basis. The caller's next barrier publishes a8."""
    comptime if TERNARY_WEIGHTS:
        maxmo_rmsnorm_f32(xn, x, gamma, 1, HIDDEN, HIDDEN, eps)
        _bar()
        comptime if REQUIRES_HADAMARD:
            _rotq(xn, signs, a8, HIDDEN)
        else:
            maxmo_quant_act(a8, xn, HIDDEN, 0, 1)
    else:
        maxmo_norm_quant(xn, a8, x, gamma, HIDDEN, eps, two, perm)


@inline(.always)
def _mv_f32(y: Pointer[Float32, MutUntrackedOrigin], w: Pointer[Float32, ImmUntrackedOrigin], x: Pointer[Float32, MutUntrackedOrigin], k: Int, n: Int, tid: Int):
    """y[n] = W[n,k] @ x for the small fp32 matrices a ternary model leaves unquantized (GDN alpha/beta)."""
    if tid >= HVX_WORKERS:
        return
    comptime if AB_PREFETCH:
        var per = n // HVX_WORKERS    # contiguous rows per worker (the range _prefetch_ab fetched)
        for r in range(tid * per, (tid + 1) * per):
            var acc = SIMD[DType.float32, 64](0)
            for j in range(0, k, 64):
                acc += w.unsafe_load[width=64](r * k + j) * x.unsafe_load[width=64](j)
            y[unsafe_offset=r] = acc.reduce_add()
    else:
        for r in range(tid, n, HVX_WORKERS):
            var acc = SIMD[DType.float32, 64](0)
            for j in range(0, k, 64):
                acc += w.unsafe_load[width=64](r * k + j) * x.unsafe_load[width=64](j)
            y[unsafe_offset=r] = acc.reduce_add()


@inline(.always)
def _f[origin: Origin](base: Pointer[UInt8, origin], off: UInt32) -> Pointer[Float32, origin]:
    device_assert(Int(off) % 128 == 0, "state/weight offset must be 128B aligned")
    return base.unsafe_offset(Int(off)).unsafe_bitcast[Float32]()


@inline(.always)
def _w(weights: Pointer[UInt8, ImmUntrackedOrigin], table: Pointer[UInt32, ImmUntrackedOrigin], idx: Int) -> Pointer[UInt8, ImmUntrackedOrigin]:
    var off = table[unsafe_offset=idx]
    device_assert(Int(off) % 128 == 0, "weight offset must be 128B aligned")
    return weights.unsafe_offset(Int(off))


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def mskl_decode_step(
    weights: Pointer[UInt8, ImmUntrackedOrigin],
    weights1: Pointer[UInt8, ImmUntrackedOrigin],
    weights2: Pointer[UInt8, ImmUntrackedOrigin],
    table: Pointer[UInt32, ImmUntrackedOrigin],
    state: Pointer[UInt8, MutUntrackedOrigin],
    kv: Pointer[Float32, MutUntrackedOrigin],
    gdn: Pointer[Float32, MutUntrackedOrigin],
    conv: Pointer[Float32, MutUntrackedOrigin],
    rope_tab: Pointer[Float32, ImmUntrackedOrigin],
    token: Int,
    position: Int,
    layer_lo: Int,
    n_layers: Int,
    run_head: Int,
    logits_out: Pointer[Float32, MutUntrackedOrigin],
    next_out: Pointer[Int32, MutUntrackedOrigin],
) abi("C"):
    check_contract()
    device_assert(token >= 0 and token < VOCAB, "decode: token out of range")
    device_assert(position >= 0 and position < CTX, "decode: position out of range")
    device_assert(layer_lo >= 0 and n_layers >= 1 and layer_lo + n_layers <= LAYERS,
                  "decode: layer window out of range")
    device_assert(run_head >= 0 and run_head <= 7, "decode: run_head out of range")
    # Keep the split weight segments live in the device ABI: the skel reads
    # their addresses to rebase the offset table. The condition is never true.
    if state[unsafe_offset=0] == 0xFF:
        if weights1[unsafe_offset=0] == 0xFF and weights2[unsafe_offset=0] == 0xFF:
            device_assert(False, "split segment guard")
    device_assert(Int(table[unsafe_offset=0]) == LAYERS, "decode: table model mismatch")
    comptime for l in range(LAYERS):
        device_assert(
            Int(table[unsafe_offset=T_LAYER0 + l * PER_LAYER + 15])
            == (Int(LAYER_PLANS[l][0]) | (Int(LAYER_PLANS[l][1]) << 8)),
            "decode: layer schedule drift",
        )
        device_assert(
            Int(table[unsafe_offset=T_PLAN0 + l])
            == (Int(LAYER_PLANS[l][2]) | (Int(LAYER_PLANS[l][3]) << 16)),
            "decode: layer plan drift",
        )
    var tid = Int(npu_thread_idx())
    var sv = StateView(state, table, STATE_BYTES)
    var x = sv.get(StateSlots.X).unsafe_ptr()
    var xn = sv.get(StateSlots.XN).unsafe_ptr()
    var qkv = sv.get(StateSlots.QKV).unsafe_ptr()
    var qkv2 = sv.get(StateSlots.QKV2).unsafe_ptr()
    var z = sv.get(StateSlots.Z).unsafe_ptr()
    var bb = sv.get(StateSlots.BB).unsafe_ptr()
    var aa = sv.get(StateSlots.AA).unsafe_ptr()
    var gout = sv.get(StateSlots.GOUT).unsafe_ptr()  # kept for the test probe that exports the unfused GDN kernels
    var qbuf = sv.get(StateSlots.QBUF).unsafe_ptr()
    var kbuf = sv.get(StateSlots.KBUF).unsafe_ptr()
    var vbuf = sv.get(StateSlots.VBUF).unsafe_ptr()
    var aout = sv.get(StateSlots.AOUT).unsafe_ptr()
    var o = sv.get(StateSlots.O).unsafe_ptr()
    var gate = sv.get(StateSlots.GATE).unsafe_ptr()
    var up = sv.get(StateSlots.UP).unsafe_ptr()
    var act = sv.get(StateSlots.ACT).unsafe_ptr()
    var logits = logits_out
    var scratch = sv.get(StateSlots.SCRATCH).unsafe_ptr()
    var ctrl = sv.get(StateSlots.CTRL).unsafe_ptr()
    var a8 = sv.get(StateSlots.ACT8).unsafe_ptr()
    var prof = sv.get(StateSlots.PROF).unsafe_ptr()
    var on = (run_head & 2) != 0
    var head = (run_head & 1) != 0
    var head_only = (run_head & 4) != 0   # after a prefill: X already holds the residual; skip embed and layers
    var embed_w = weights.unsafe_offset(Int(table[unsafe_offset=T_EMBED]))
    var head_w = weights.unsafe_offset(Int(table[unsafe_offset=T_HEAD]))
    var attn_gate = sv.get(StateSlots.ATTN_GATE).unsafe_ptr()
    var eps = Float32(NORM_EPS)
    var sign_h = _f(weights, table[unsafe_offset=T_SIGN_HIDDEN])
    var sign_i = _f(weights, table[unsafe_offset=T_SIGN_INTER])

    # ctrl words: 0 embed done, 1 layers done, 2 final norm done, 3 head done, 4 argmax done, 8 token.
    if tid == 0:
        for i in range(16):
            ctrl[unsafe_offset=i] = 0
        if on:
            prof[unsafe_offset=0] = 0
    _bar()
    _pm(prof, on, tid, PH_START)

    # A window that does not start at layer 0 resumes from the residual the previous window left in x.
    comptime if TERNARY_WEIGHTS:
        if not head_only and layer_lo == 0:
            maxmo_embed_t2(x, embed_w, token)
            _bar()
            comptime if REQUIRES_HADAMARD:
                _rot(x, sign_h, HIDDEN, 0)
    else:
        if not head_only and layer_lo == 0:
            maxmo_embed_f32(x, embed_w, token)
    _bar()
    _pm(prof, on, tid, PH_EMBED)
    if tid == 0:
        ctrl[unsafe_offset=0] = 1

    for l in range(0 if head_only else layer_lo, 0 if head_only else layer_lo + n_layers):
        var w = T_LAYER0 + l * PER_LAYER
        var down_kind = Int(table[unsafe_offset=w + 5])
        var sched = table[unsafe_offset=w + 15]
        var kind = Int(sched & 0xFF)
        var slot = Int(sched >> 8)
        var plan = table[unsafe_offset=T_PLAN0 + l]
        var window = Int(plan & 0xFFFF)
        var rope_index = Int((plan >> 16) & 0xFF)
        var post_op_slot = 0
        var post_ffn_slot = 0
        var pq = 0
        if kind == SCHED_ATTN:
            comptime if ATTN_GATE_MODE != 2:
                pq = _prime(tid, _w(weights, table, w + 6), HIDDEN, N_Q * ATTN_QSTRIDE, 0)
        var tq = 0
        comptime if TERNARY_WEIGHTS:
            if kind == SCHED_GDN:
                tq = _pt(_w(weights, table, w + 6), HIDDEN, GDN_CH)
            elif kind == SCHED_ATTN:
                tq = _pt(_w(weights, table, w + 6), HIDDEN, N_Q * ATTN_QSTRIDE)
            comptime if AB_PREFETCH and not GDN_AB_T2:
                if kind == SCHED_GDN:   # start the fp32 alpha/beta rows moving before the norm and its barrier
                    _prefetch_ab(_f(weights, table[unsafe_offset=w + 8]), HIDDEN, GDN_H, tid)
                    _prefetch_ab(_f(weights, table[unsafe_offset=w + 9]), HIDDEN, GDN_H, tid)
            maxmo_rmsnorm_f32(xn, x, _f(weights, table[unsafe_offset=w + 0]), 1, HIDDEN, HIDDEN, eps)
            _bar()
            comptime if not GDN_AB_T2:
                # alpha/beta read the unrotated normed activation (fp32, outside the Hadamard fold)
                if kind == SCHED_GDN:
                    _mv_f32(bb, _f(weights, table[unsafe_offset=w + 8]), xn, HIDDEN, GDN_H, tid)
                    _mv_f32(aa, _f(weights, table[unsafe_offset=w + 9]), xn, HIDDEN, GDN_H, tid)
                    _bar()
            comptime if REQUIRES_HADAMARD:
                _rotq(xn, sign_h, a8, HIDDEN)
            else:
                maxmo_quant_act(a8, xn, HIDDEN, 0, 1)
        else:
            maxmo_norm_quant(xn, a8, x, _f(weights, table[unsafe_offset=w + 0]), HIDDEN, eps, 0, 0)
        _bar()
        _pm(prof, on, tid, PH_TOP_NORM)
        if kind == SCHED_ATTN:
            # ---- attention block: gated GQA or plain GQA, per the generated primitive flags ----
            var kc = kv.unsafe_offset(slot * ATTN_KV_ELEMS)
            var vc = kc.unsafe_offset(KV_LAYER_HALF)
            var cos_p = rope_tab.unsafe_offset(rope_index * ROPE_TABLE_ELEMS + position * ROPE_HALF)
            var sin_p = cos_p.unsafe_offset(CTX * ROPE_HALF)
            post_op_slot = POST_OP_ATTN_SLOT
            post_ffn_slot = POST_FFN_ATTN_SLOT
            _pm(prof, on, tid, PH_ATTN_QKV_BEGIN)
            comptime if ATTN_GATE_MODE == 2:
                gemv_attn[Q4_0](qbuf, kbuf, vbuf, attn_gate, a8, _w(weights, table, w + 6),
                                HIDDEN, N_Q * ATTN_QSTRIDE, N_KV * HD, N_KV * HD, N_Q)
            else:
                _g[Q4_0](qbuf, a8, _w(weights, table, w + 6), HIDDEN, N_Q * ATTN_QSTRIDE, pq | tq)
                _g[Q4_0](kbuf, a8, _w(weights, table, w + 7), HIDDEN, N_KV * HD, 0)
                _g[Q4_0](vbuf, a8, _w(weights, table, w + 8), HIDDEN, N_KV * HD, 0)
            _bar()
            _pm(prof, on, tid, PH_ATTN_QKV)
            comptime if QKNR_FUSE and ATTN_QK_NORM:
                # One pass per head: norm then RoPE in place (each head is owned by one worker, so no barrier
                # between them), then the K/V append for this worker's KV heads. Two barriers fewer per layer.
                maxmo_rmsnorm_f32(qbuf, qbuf, _f(weights, table[unsafe_offset=w + Q_NORM_SLOT]), N_Q, HD, ATTN_QSTRIDE, eps)
                maxmo_rmsnorm_f32(kbuf, kbuf, _f(weights, table[unsafe_offset=w + K_NORM_SLOT]), N_KV, HD, HD, eps)
                maxmo_rope_f32(qbuf, cos_p, sin_p, N_Q, ATTN_QSTRIDE)
                maxmo_rope_f32(kbuf, cos_p, sin_p, N_KV, HD)
                maxmo_kv_append_f32(kc, vc, kbuf, vbuf, position)
                _pm(prof, on, tid, PH_ROPE)
            else:
                comptime if ATTN_QK_NORM:
                    # q_norm on each head's query half (stride ATTN_QSTRIDE); k_norm on k
                    maxmo_rmsnorm_f32(qbuf, qbuf, _f(weights, table[unsafe_offset=w + Q_NORM_SLOT]), N_Q, HD, ATTN_QSTRIDE, eps)
                    maxmo_rmsnorm_f32(kbuf, kbuf, _f(weights, table[unsafe_offset=w + K_NORM_SLOT]), N_KV, HD, HD, eps)
                    _bar()
                    _pm(prof, on, tid, PH_QK_NORM)
                maxmo_rope_f32(qbuf, cos_p, sin_p, N_Q, ATTN_QSTRIDE)
                maxmo_rope_f32(kbuf, cos_p, sin_p, N_KV, HD)
                _bar()
                _pm(prof, on, tid, PH_ROPE)
                maxmo_kv_append_f32(kc, vc, kbuf, vbuf, position)
            _bar()
            _pm(prof, on, tid, PH_KV_APPEND)
            # The grouped/vector-softmax kernel wins from ~64 tokens up; below that the original per-head kernel
            # has less setup and is faster. ATTN_K8/ATTN_V8 store int8 K/V, which only the fast kernel reads.
            if not (ATTN_K8 or ATTN_V8) and position < ATTN_FAST_MIN:
                maxmo_attn_f32(aout, qbuf, kc, vc, scratch, attn_gate, position + 1, window)
            else:
                maxmo_attn_f32_fast(aout, qbuf, kc, vc, scratch, attn_gate, position + 1, window)
            _bar()
            _pm(prof, on, tid, PH_ATTENTION)
            var po = _prime(tid, _w(weights, table, w + 9), N_Q * HD, HIDDEN, 0) | _pt(_w(weights, table, w + 9), N_Q * HD, HIDDEN)
            comptime if REQUIRES_HADAMARD:
                comptime assert N_Q * HD == HIDDEN, "the attention output is rotated with the hidden-width sign"
                _rotq(aout, sign_h, a8, N_Q * HD)
            else:
                maxmo_quant_act(a8, aout, N_Q * HD, 0, 1 if TERNARY_WEIGHTS else 0)
            _bar()
            _pm(prof, on, tid, PH_ATTN_QUANT)
            comptime if SANDWICH_NORM:
                _g[Q4_0](o, a8, _w(weights, table, w + 9), N_Q * HD, HIDDEN, po)
            else:
                _gr[Q4_0](o, a8, _w(weights, table, w + 9), x, N_Q * HD, HIDDEN, po)
            _bar()
            _pm(prof, on, tid, PH_ATTN_O)
        elif kind == SCHED_CONV:
            # ---- gated depthwise short conv (LFM2/3 family) ----
            var cs = conv.unsafe_offset(LFM_CONV_OFFSET + slot * LFM_CONV_ELEMS)
            post_op_slot = POST_OP_CONV_SLOT
            post_ffn_slot = POST_FFN_CONV_SLOT
            _pm(prof, on, tid, PH_CONV_QKV_BEGIN)
            _g[Q4_0](qkv, a8, _w(weights, table, w + 6), HIDDEN, 3 * HIDDEN, 0)
            _bar()
            _pm(prof, on, tid, PH_CONV_QKV)
            maxmo_lfm_shortconv_f32(aout, qkv, cs, _f(weights, table[unsafe_offset=w + 8]))
            _bar()
            _pm(prof, on, tid, PH_SHORTCONV)
            maxmo_quant_act(a8, aout, HIDDEN, 0, 0)
            _bar()
            _pm(prof, on, tid, PH_CONV_QUANT)
            comptime if SANDWICH_NORM:
                _g[Q4_0](o, a8, _w(weights, table, w + 7), HIDDEN, HIDDEN, 0)
            else:
                _ga[Q4_0](o, a8, _w(weights, table, w + 7), x, HIDDEN, HIDDEN, 0)
            _bar()
            _pm(prof, on, tid, PH_CONV_O)
        elif kind == SCHED_GDN:
            # ---- recurrent block: gated delta rule ----
            var S = gdn.unsafe_offset(slot * GDN_S_ELEMS)
            var cs = conv.unsafe_offset(slot * GDN_CONV_ELEMS)
            _pm(prof, on, tid, PH_GDN_QKVZ_BEGIN)
            comptime if TERNARY_WEIGHTS:
                _g[Q4_0](qkv, a8, _w(weights, table, w + 6), HIDDEN, GDN_CH, tq)
                _g[Q4_0](z, a8, _w(weights, table, w + 7), HIDDEN, GDN_H * GDN_D, 0)
                comptime if GDN_AB_T2:   # packed ternary folds, read with the same t2 GEMV as the rest
                    _g[Q4_0](bb, a8, _w(weights, table, w + 8), HIDDEN, GDN_H, 0)
                    _g[Q4_0](aa, a8, _w(weights, table, w + 9), HIDDEN, GDN_H, 0)
            elif NVFP4_WEIGHTS:
                # The Qwen3.5-9B NVFP4 spec packs the alpha/beta folds as NVFP4 too; each projection is its own GEMV.
                _g[Q4_0](qkv, a8, _w(weights, table, w + 6), HIDDEN, GDN_CH, tq)
                _g[Q4_0](z, a8, _w(weights, table, w + 7), HIDDEN, GDN_H * GDN_D, 0)
                _g[Q4_0](bb, a8, _w(weights, table, w + 8), HIDDEN, GDN_H, 0)
                _g[Q4_0](aa, a8, _w(weights, table, w + 9), HIDDEN, GDN_H, 0)
            else:
                gemv_two[Q4_0](qkv, z, a8, _w(weights, table, w + 6), _w(weights, table, w + 7),
                                 HIDDEN, GDN_CH, GDN_H * GDN_D)
                _g[Q8_0](bb, a8, _w(weights, table, w + 8), HIDDEN, GDN_H, 0)
                _g[Q8_0](aa, a8, _w(weights, table, w + 9), HIDDEN, GDN_H, 0)
            if tid == 0:   # warm the conv's cold state ring and taps while the projection group finishes
                _l2fetch_range(cs.unsafe_bitcast[UInt8](), GDN_CONV_ELEMS * 4)
                var cwb = _f(weights, table[unsafe_offset=w + 11]).unsafe_bitcast[UInt8]()
                _l2fetch_range(cwb, (GDN_CONV_ELEMS + GDN_CH) * 4)
            _bar()
            _pm(prof, on, tid, PH_GDN_QKVZ)
            maxmo_gdn_conv_f32(qkv2, qkv, cs, _f(weights, table[unsafe_offset=w + 11]))
            _bar()
            _pm(prof, on, tid, PH_GDN_CONV)
            var go = _pt(_w(weights, table, w + 10), GDN_H * GDN_D, HIDDEN)
            if tid == 0:   # z is the next phase's cold operand; the step gives the hint time to land
                _l2fetch_range(z.unsafe_bitcast[UInt8](), GDN_H * GDN_D * 4)
            maxmo_gdn_step_norm_f32(S, qkv2, bb, aa, _f(weights, table[unsafe_offset=w + 12]),
                         _f(weights, table[unsafe_offset=w + 13]), z,
                         _f(weights, table[unsafe_offset=w + 14]), aout)
            _bar()
            _pm(prof, on, tid, PH_GDN_STEP)
            var gdn_out = aout
            comptime if GDN_V_GROUPED:
                comptime assert GDN_KH != GDN_H and GDN_H * GDN_D == HIDDEN, \
                    "a grouped fold is regrouped in the hidden-width scratch"
                _group_heads(xn, aout, tid)   # xn is dead after the projections that read a8
                _bar()
                gdn_out = xn
            comptime if REQUIRES_HADAMARD:
                _rotq(gdn_out, sign_h, a8, GDN_H * GDN_D)
            else:
                maxmo_quant_act(a8, gdn_out, GDN_H * GDN_D, 0, 1 if TERNARY_WEIGHTS else 0)
            _bar()
            _pm(prof, on, tid, PH_GDN_QUANT)
            comptime if SANDWICH_NORM:
                _g[Q5_K](o, a8, _w(weights, table, w + 10), GDN_H * GDN_D, HIDDEN, 0)
            else:
                _gr[Q5_K](o, a8, _w(weights, table, w + 10), x, GDN_H * GDN_D, HIDDEN, go)
            _bar()
            _pm(prof, on, tid, PH_GDN_O)
        else:
            # The runtime validates every schedule word before dispatch; an
            # unknown kind here is a contract violation, not a layer type.
            if tid == 0:
                ctrl[unsafe_offset=13] = 1
            return
        comptime if SANDWICH_NORM:
            maxmo_rmsnorm_add_f32(x, o, _f(weights, table[unsafe_offset=w + post_op_slot]), HIDDEN, eps)
            _bar()
            _pm(prof, on, tid, PH_POST_OP_NORM)
        var pg = 0
        var pd = 0
        var pgt = 0
        var pdt = 0
        comptime if TERNARY_WEIGHTS:
            pgt = _pt(_w(weights, table, w + 2), HIDDEN, INTER)
        comptime if GATEUP_SPLIT and GATEUP_FUSE_UP:
            pg = _prime(tid, _w(weights, table, w + 2), HIDDEN, INTER, 0)
        _norm_prep(xn, a8, x, _f(weights, table[unsafe_offset=w + 1]), sign_h, eps, 0, 0)
        _bar()
        _pm(prof, on, tid, PH_FFN_NORM)
        comptime if TERNARY_WEIGHTS:
            _g[Q4_0](gate, a8, _w(weights, table, w + 2), HIDDEN, INTER, pgt)
            _g[Q4_0](up, a8, _w(weights, table, w + 3), HIDDEN, INTER, 0)
            pdt = _pt(_w(weights, table, w + 4), INTER, HIDDEN)
            _bar()
            maxmo_silu_mul_f32(act, gate, up, INTER)
            _bar()
            comptime if REQUIRES_HADAMARD:
                _rotq(act, sign_i, a8, INTER)
            else:
                maxmo_quant_act(a8, act, INTER, 0, 1)
        elif NVFP4_WEIGHTS:
            # The q4 fused gate/up kernels read q4_0 tiles; on NVFP4 the two GEMVs are separate and SiLU +
            # quantization is the ordinary split pass.
            _g[Q4_0](gate, a8, _w(weights, table, w + 2), HIDDEN, INTER, 0)
            _g[Q4_0](up, a8, _w(weights, table, w + 3), HIDDEN, INTER, 0)
            _bar()
            _pm(prof, on, tid, PH_GATE_UP)
            maxmo_silu_quant_f32(act.unsafe_bitcast[UInt8](), gate, up, INTER, 0)
        else:
            comptime if GATEUP_SPLIT:
                comptime if GATEUP_FUSE_UP:
                    # Gate GEMV, barrier, then the up GEMV quantizes silu(gate)*up in its own tile
                    # epilogue: no fp32 up store, no separate SiLU pass, one barrier fewer.
                    _g[Q4_0](gate, a8, _w(weights, table, w + 2), HIDDEN, INTER, pg)
                    # up's first tile while the other workers finish gate and the barrier
                    comptime if GEMV_PRIME:
                        _dma_start(tid, 0, _w(weights, table, w + 3).unsafe_offset(tid * _q4_0_tile_bytes(HIDDEN)), _q4_0_tile_bytes(HIDDEN))
                    _bar()
                    _pm(prof, on, tid, PH_GATE_UP)
                    maxmo_gemv_up_silu_quant(act.unsafe_bitcast[UInt8](), gate, a8, _w(weights, table, w + 3),
                                             HIDDEN, INTER, 0 | (2 if GEMV_PRIME else 0))
                    # This worker's up ring is drained: start its first down tile (175 KiB at K=9728) now.
                    pd = _prime(tid, _w(weights, table, w + 4), INTER, HIDDEN, down_kind)
                else:
                    _g[Q4_0](gate, a8, _w(weights, table, w + 2), HIDDEN, INTER, 0)
                    _g[Q4_0](up, a8, _w(weights, table, w + 3), HIDDEN, INTER, 0)
                    _bar()
                    _pm(prof, on, tid, PH_GATE_UP)
                    maxmo_silu_quant_f32(act.unsafe_bitcast[UInt8](), gate, up, INTER, 0)
            else:
                maxmo_gemv_silu_quant_dma(act.unsafe_bitcast[UInt8](), _w(weights, table, w + 2), _w(weights, table, w + 3), a8,
                                    HIDDEN, INTER, 0)
        _bar()
        _pm(prof, on, tid, PH_GATE_UP_END)
        _pm(prof, on, tid, PH_FFN_DOWN_BEGIN)
        comptime if TERNARY_WEIGHTS:
            _gr[Q4_0](o, a8, _w(weights, table, w + 4), x, INTER, HIDDEN, pdt)
        elif SANDWICH_NORM:
            _g_down(o, act.unsafe_bitcast[UInt8](), _w(weights, table, w + 4), INTER, HIDDEN, 0, down_kind)
        else:
            _ga_down(o, act.unsafe_bitcast[UInt8](), _w(weights, table, w + 4), x, INTER, HIDDEN, pd, down_kind)
        _bar()
        _pm(prof, on, tid, PH_FFN_DOWN)
        comptime if SANDWICH_NORM:
            maxmo_rmsnorm_add_f32(x, o, _f(weights, table[unsafe_offset=w + post_ffn_slot]), HIDDEN, eps)
            _bar()
            _pm(prof, on, tid, PH_POST_FFN_NORM)
        if tid == 0:
            ctrl[unsafe_offset=1] = UInt32(l + 1)

    if head:
        _norm_prep(xn, a8, x, _f(weights, table[unsafe_offset=T_FNORM]), sign_h, eps, 0, 1 if HEAD_KIND == 5 else 0)
        _bar()
        _pm(prof, on, tid, PH_FINAL_NORM)
        if tid == 0:
            ctrl[unsafe_offset=2] = 1
        _head(logits, a8, head_w)
        _bar()
        _pm(prof, on, tid, PH_HEAD)
        if tid == 0:
            ctrl[unsafe_offset=3] = 1
        # argmax, lowest index wins ties (torch.argmax). The head writes whole
        # 32-row tiles, so the split covers VOCAB_PAD while the scan stops at
        # VOCAB: the padded tail never wins.
        comptime assert HVX_WORKERS <= 8, "the argmax partials (ARGP) hold 8 values then 8 indices"
        var part = sv.get(StateSlots.ARGP).unsafe_ptr().unsafe_bitcast[UInt8]()
        var pv = part.unsafe_bitcast[Float32]()
        var pi = part.unsafe_offset(32).unsafe_bitcast[Int32]()
        if tid < HVX_WORKERS:
            var per = VOCAB_PAD // HVX_WORKERS
            var lo = tid * per
            var hi = min(lo + per, VOCAB)
            var best = Float32(-3.0e38)
            var bi = lo
            var i = lo
            # Pass 1: elementwise running max (no horizontal reduce per group), one reduce at the end. Pass 2: the
            # first index equal to that max, so ties resolve to the lowest index exactly like torch.argmax.
            var n64 = (hi - lo) // 64 if hi > lo else 0
            if n64 > 0:
                var vm = logits.unsafe_load[width=64](lo)
                for g in range(1, n64):
                    vm = max(vm, logits.unsafe_load[width=64](lo + g * 64))
                best = vm.reduce_max()
                var g = 0
                while g < n64:
                    var v = logits.unsafe_load[width=64](lo + g * 64)
                    if v.eq(SIMD[DType.float32, 64](best)).reduce_or():
                        for j in range(64):
                            if v[j] == best:
                                bi = lo + g * 64 + j
                                break
                        break
                    g += 1
                i = lo + n64 * 64
            while i < hi:
                if logits[unsafe_offset=i] > best:
                    best = logits[unsafe_offset=i]
                    bi = i
                i += 1
            pv[unsafe_offset=tid] = best
            pi[unsafe_offset=tid] = Int32(bi)
        _bar()
        _pm(prof, on, tid, PH_ARGMAX)
        if tid == 0:
            var best = pv[unsafe_offset=0]
            var bi = pi[unsafe_offset=0]
            for w in range(1, HVX_WORKERS):
                if pv[unsafe_offset=w] > best:
                    best = pv[unsafe_offset=w]
                    bi = pi[unsafe_offset=w]
            ctrl[unsafe_offset=8] = UInt32(bi)
            ctrl[unsafe_offset=4] = 1
            # The MAX op hands the graph's next-token output here, so the host
            # does not have to read the state after the launch.
            next_out[unsafe_offset=0] = Int32(bi)
    _bar()
    _pm(prof, on, tid, PH_DONE)


# ---- ternary (PrismML) hooks -------------------------------------------------------------------------------
#
# The validated Bonsai forward rotates every projection input: h = H (s * x), with
# the sign applied before the transform (the fork's build_lora_mm order), and the
# embedding lookup uses the opposite composition, s * (H z).  The decode path does
# not call the transform yet, so this reachable-but-unreachable reference keeps
# hadamard_fwht.mojo in the module for REQUIRES_HADAMARD models -- Mojo drops an imported
# module that nothing in the compiled unit touches.  It is a single guarded call,
# not a second exported entry point, because two @export HVX functions where one
# calls the other produced a skel the DSP refuses to load.


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_t2_probe(
    y: Pointer[Float32, MutUntrackedOrigin],
    act: Pointer[UInt8, ImmUntrackedOrigin],
    w: Pointer[UInt8, ImmUntrackedOrigin],
    k: Int,
    n: Int,
) abi("C"):
    """Keeps maxmo_gemv_t2 in the module: Mojo drops a module nothing references,
    and the weak stub in runtime.c would otherwise answer in its place."""
    maxmo_gemv_t2(y, act, w, k, n, 0)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_hadamard_keep(
    x: Pointer[Float32, MutUntrackedOrigin],
    n: Int,
    flags: Int,
) abi("C"):
    """flags bit0 = sign first (projection), else sign after (embedding lookup)."""
    comptime if REQUIRES_HADAMARD:
        if n > 0:
            maxmo_fwht_sign_f32(x, x, n, flags & 1, 0.044194173824159216)


# ---- measurement probe (test-only; used by maxmo/scripts/roofline.py). Lives here, not in maxmo_ops, because Mojo only
# emits functions reachable from the compiled module: nothing in decode_step calls it, so it must be defined here.


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_gemv_i8_probe(
    y: Pointer[Float32, MutUntrackedOrigin],
    act: Pointer[UInt8, ImmUntrackedOrigin],
    w: Pointer[UInt8, ImmUntrackedOrigin],
    k: Int,
    n: Int,
    kind: Int,
    reps: Int,
) abi("C"):
    """Keeps the runtime-kind GEMV in the module for the OP_GEMV test/benchmark op; production decode uses
    gemv[F, npass] with a compile-time format."""
    maxmo_gemv_i8(y, act, w, k, n, kind, reps)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_gemv_batch_probe(
    y: Pointer[Float32, MutUntrackedOrigin],
    ldy: Int,
    act: Pointer[UInt8, ImmUntrackedOrigin],
    lda: Int,
    w: Pointer[UInt8, ImmUntrackedOrigin],
    m: Int,
    k: Int,
    n: Int,
    kind: Int,
    reps: Int,
) abi("C"):
    """Test entry: m-row GEMV at a runtime kind; one weight pass serves m rows."""
    if (kind & 8) != 0:
        maxmo_gemv_batch[2](y, ldy, act, lda, w, m, k, n, kind, reps)
    else:
        maxmo_gemv_batch[1](y, ldy, act, lda, w, m, k, n, kind, reps)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_silu_probe(
    y: Pointer[Float32, MutUntrackedOrigin],
    gate: Pointer[Float32, ImmUntrackedOrigin],
    up: Pointer[Float32, ImmUntrackedOrigin],
    n: Int,
) abi("C"):
    """Keeps maxmo_silu_mul_f32 in the module: the runtime's T_SILU test op calls it by symbol, but decode now fuses
    SiLU into maxmo_gemv_silu_quant, so nothing in the model references it (Mojo only emits reachable functions)."""
    maxmo_silu_mul_f32(y, gate, up, n)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_gdn_test_probe(
    S: Pointer[Float32, MutUntrackedOrigin],
    qkv: Pointer[Float32, MutUntrackedOrigin],
    bb: Pointer[Float32, MutUntrackedOrigin],
    aa: Pointer[Float32, MutUntrackedOrigin],
    ssm_a: Pointer[Float32, MutUntrackedOrigin],
    dt_bias: Pointer[Float32, MutUntrackedOrigin],
    z: Pointer[Float32, MutUntrackedOrigin],
    norm_w: Pointer[Float32, MutUntrackedOrigin],
    dst: Pointer[Float32, MutUntrackedOrigin],
) abi("C"):
    """Keeps the unfused GDN kernels in the module: the runtime's T_GDN and
    T_GATENORM test ops reference them by symbol even though decode now uses
    maxmo_gdn_step_norm_f32."""
    maxmo_gdn_step_f32(S, qkv, bb, aa, ssm_a, dt_bias, dst)
    maxmo_gdn_gatenorm_f32(dst, dst, z, norm_w)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_stream_u8(
    dst: Pointer[UInt8, MutUntrackedOrigin],
    src: Pointer[UInt8, MutUntrackedOrigin],
    nvec: Int,
) abi("C"):
    """Plain streaming read of nvec 128-byte vectors split evenly over the workers; XOR-reduce so the loads cannot be
    elided. No prefetch hints, no unpacking: the memory-side floor for this access style. nvec % 64 == 0."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var per = nvec // HVX_WORKERS
    var base = src.unsafe_offset(tid * per * 128)
    var a0 = SIMD[DType.uint8, 128](0)
    var a1 = SIMD[DType.uint8, 128](0)
    var a2 = SIMD[DType.uint8, 128](0)
    var a3 = SIMD[DType.uint8, 128](0)
    for i in range(0, per, 4):
        a0 ^= base.unsafe_load[width=128](i * 128)
        a1 ^= base.unsafe_load[width=128]((i + 1) * 128)
        a2 ^= base.unsafe_load[width=128]((i + 2) * 128)
        a3 ^= base.unsafe_load[width=128]((i + 3) * 128)
    dst.unsafe_store(tid * 128, a0 ^ a1 ^ a2 ^ a3)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def mskl_decode_steps(
    weights: Pointer[UInt8, ImmUntrackedOrigin],
    weights1: Pointer[UInt8, ImmUntrackedOrigin],
    weights2: Pointer[UInt8, ImmUntrackedOrigin],
    table: Pointer[UInt32, ImmUntrackedOrigin],
    state: Pointer[UInt8, MutUntrackedOrigin],
    kv: Pointer[Float32, MutUntrackedOrigin],
    gdn: Pointer[Float32, MutUntrackedOrigin],
    conv: Pointer[Float32, MutUntrackedOrigin],
    rope_tab: Pointer[Float32, ImmUntrackedOrigin],
    token: Int,
    position: Int,
    batch: Int,
    layer_lo: Int,
    n_layers: Int,
    run_head: Int,
    logits_out: Pointer[Float32, MutUntrackedOrigin],
    tokens_out: Pointer[Int32, MutUntrackedOrigin],
    next_out: Pointer[Int32, MutUntrackedOrigin],
) abi("C"):
    """Runs `batch` greedy decode steps in one launch (max 32).

    The host pays the split-arena mapping once per batch instead of once per
    token; the per-step work and the token stream are identical to
    `mskl_decode_step`.
    """
    device_assert(batch >= 1 and batch <= 32, "decode: batch out of range")
    device_assert(position >= 0 and position + batch <= CTX,
                  "decode: batch window out of range")
    var tok = token
    var pos = position
    for i in range(batch):
        mskl_decode_step(
            weights,
            weights1,
            weights2,
            table,
            state,
            kv,
            gdn,
            conv,
            rope_tab,
            tok,
            pos,
            layer_lo,
            n_layers,
            run_head,
            logits_out,
            tokens_out.unsafe_offset(i),
        )
        tok = Int(tokens_out[unsafe_offset=i])
        pos += 1
    next_out[unsafe_offset=0] = tokens_out[unsafe_offset=batch - 1]

# ---- HMX (prefill skel only) ---------------------------------------------------------------------------------
# The runtime's T_HMX_GEMM test op calls the HMX GEMM by symbol; nothing in decode does, so this export keeps the
# module in the object (Mojo only emits what this file's exports reach).


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_kv8_probe(
    table: Pointer[UInt32, ImmUntrackedOrigin],
    kv: Pointer[Float32, MutUntrackedOrigin],
    scratch: Pointer[Float32, MutUntrackedOrigin],
    pos_end: Int,
) abi("C"):
    """Keeps maxmo_kv8_convert in the module: the runtime calls it by symbol, and nothing in decode_step does."""
    maxmo_kv8_convert(table, kv, scratch, pos_end)

# ---- prefill entry --------------------------------------------------------------------------------------------
# The token object carries both entries so a runtime that loads one skel (HexMo) gets decode and prefill from the
# same image. The body lives in decode_prefill; only this wrapper is exported, so the loader never sees two HVX
# export roots calling each other.

@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def mskl_prefill(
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
    """Batched HMX prefill: M prompt rows through layers [layer_lo, +layer_n), then the head on the last row."""
    comptime assert PF_ROW_FLOATS > 0, "prefill work-area size"
    mskl_prefill_impl(weights, table, state, kv, gdn, conv, rope_tab, tokens, pf, vtcm, vtcm_bytes, m, pos0,
                      layer_lo, layer_n, ffn_parts, times)
