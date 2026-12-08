"""The Sana block body.

One launch runs one block: adaLN-single, the self-attention projections and
ReLU linear attention, cross-attention over the projected caption, the
GLUMBConv FFN, and the two gated residuals. The projections share the streamed
f16 HMX path; the block's other math is in `sana_ops`.

Mode 0 is the projection smoke test (`out = x @ Wq^T`), kept so the f16 path
and the Windows closure can be gated before the full block.
"""

from std.ffi import external_call
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from qaic_std.target import npu_thread_idx

from gemm_hmx_proj import maxmo_hmx_proj
from model_gen import (
    KIND_F16,
    CAPTION_PAD,
    CAPTION_TOKENS,
    CROSS_HEAD_DIM,
    CROSS_HEADS,
    FFN,
    HEADS,
    HVX_WORKERS,
    INNER,
    NORM_EPS,
    RMS_EPS,
    T_FD,
    T_FDB,
    T_FI,
    T_FIB,
    T_FP,
    T_K,
    T_NK,
    T_NQ,
    T_O,
    T_OB,
    T_Q,
    T_V,
    T_XK,
    T_XKB,
    T_XNQ,
    T_XNK,
    T_XO,
    T_XOB,
    T_XQ,
    T_XQB,
    T_XV,
    T_XVB,
    TABLE_WORDS,
    WIDTH,
    W_ATT,
    W_CAPK,
    W_CAPV,
    W_FF,
    W_GATE,
    W_H,
    W_KT,
    W_KV,
    W_QKV,
    W_TIMER,
    X_KT,
    X_OH,
    X_QH,
    X_SC,
    X_VT,
)
from sana_ops import (
    add_bias_rows,
    add_rows,
    ada_ln,
    bias_silu_rows,
    gate_add_rows,
    glumb_dw,
    linattn_apply,
    linattn_kv,
    rmsnorm_rows,
    xattn,
    xattn_hmx,
    xattn_scores,
    xattn_transpose,
)


@inline(.always)
def _bar():
    external_call["npu_barrier", NoneType]()


@inline(.always)
def _w(
    arena: Pointer[UInt8, ImmUntrackedOrigin],
    table: Pointer[UInt32, ImmUntrackedOrigin],
    idx: Int,
) -> Pointer[UInt8, ImmUntrackedOrigin]:
    return arena.unsafe_offset(Int(table.unsafe_load(idx)))


@inline(.always)
def _f(
    arena: Pointer[UInt8, ImmUntrackedOrigin],
    table: Pointer[UInt32, ImmUntrackedOrigin],
    idx: Int,
) -> Pointer[Float32, ImmUntrackedOrigin]:
    return arena.unsafe_offset(Int(table.unsafe_load(idx))).unsafe_bitcast[Float32]()


@inline(.always)
def _proj(
    y: Pointer[Float32, MutUntrackedOrigin],
    ldy: Int,
    x: Pointer[Float32, ImmUntrackedOrigin],
    ldx: Int,
    w: Pointer[UInt8, ImmUntrackedOrigin],
    m: Int,
    n: Int,
    k: Int,
    add: Int,
    vtcm: Pointer[UInt8, MutUntrackedOrigin],
    vtcm_bytes: Int,
    times: Pointer[UInt64, MutUntrackedOrigin],
):
    var t0 = external_call["maxmo_qtimer", UInt64]()
    maxmo_hmx_proj(y, x, w, vtcm, vtcm_bytes, m, n, k, ldx, ldy, add, KIND_F16, times)
    _bar()
    if Int(npu_thread_idx()) == 0:
        times[16] += external_call["maxmo_qtimer", UInt64]() - t0


def _sana_block_one(
    dst: Pointer[Float32, MutUntrackedOrigin],
    arena: Pointer[UInt8, ImmUntrackedOrigin],
    x: Pointer[Float32, ImmUntrackedOrigin],
    cap: Pointer[Float32, ImmUntrackedOrigin],
    mod: Pointer[Float32, ImmUntrackedOrigin],
    depth: Pointer[Float32, ImmUntrackedOrigin],
    table: Pointer[UInt32, ImmUntrackedOrigin],
    work: Pointer[Float32, MutUntrackedOrigin],
    rows: Int,
    wd: Int,
    mode: Int,
    copy_in: Bool,
    vtcm: Pointer[UInt8, MutUntrackedOrigin],
    vtcm_bytes: Int,
    times: Pointer[UInt64, MutUntrackedOrigin],
):
    """One virtual block: `rows` latent rows on an `(rows / wd) x wd` grid."""
    var tid = Int(npu_thread_idx())
    var w_q = _w(arena, table, T_Q)
    if mode == 0:
        _proj(dst, WIDTH, x, WIDTH, w_q, rows, WIDTH, WIDTH, 0, vtcm, vtcm_bytes, times)
        return

    var h = work.unsafe_offset(W_H)
    var qkv = work.unsafe_offset(W_QKV)
    var att = work.unsafe_offset(W_ATT)
    var ff = work.unsafe_offset(W_FF)
    var gate = work.unsafe_offset(W_GATE)
    var kv = work.unsafe_offset(W_KV)
    var kt = work.unsafe_offset(W_KT)
    var capk = work.unsafe_offset(W_CAPK)
    var capv = work.unsafe_offset(W_CAPV)
    var timer = work.unsafe_offset(W_TIMER).unsafe_bitcast[UInt64]()
    var t_block = external_call["maxmo_qtimer", UInt64]()

    # The running latent starts as the input. A fused launch keeps the
    # previous block's output in `dst`, so only the first copy is needed.
    if copy_in:
        var vectors = rows * WIDTH // 64
        for v in range(tid, vectors, HVX_WORKERS):
            var o = v * 64
            dst.unsafe_store(o, x.unsafe_load[width=64](o))
        _bar()

    # ---- self-attention ----
    var t_sec = external_call["maxmo_qtimer", UInt64]()
    ada_ln(h, dst, mod, mod.unsafe_offset(WIDTH), rows, WIDTH, NORM_EPS)
    _bar()
    if tid == 0:
        timer[20] += external_call["maxmo_qtimer", UInt64]() - t_sec
    t_sec = external_call["maxmo_qtimer", UInt64]()
    _proj(qkv, 3 * WIDTH, h, WIDTH, w_q, rows, WIDTH, WIDTH, 0, vtcm, vtcm_bytes, timer)
    _proj(
        qkv.unsafe_offset(WIDTH), 3 * WIDTH, h, WIDTH, _w(arena, table, T_K),
        rows, WIDTH, WIDTH, 2, vtcm, vtcm_bytes, timer,
    )
    _proj(
        qkv.unsafe_offset(2 * WIDTH), 3 * WIDTH, h, WIDTH, _w(arena, table, T_V),
        rows, WIDTH, WIDTH, 2, vtcm, vtcm_bytes, timer,
    )
    _bar()
    rmsnorm_rows(qkv, _f(arena, table, T_NQ), rows, WIDTH, 3 * WIDTH, RMS_EPS, True)
    rmsnorm_rows(
        qkv.unsafe_offset(WIDTH), _f(arena, table, T_NK),
        rows, WIDTH, 3 * WIDTH, RMS_EPS, True,
    )
    _bar()
    linattn_kv(kv, qkv.unsafe_offset(WIDTH), qkv.unsafe_offset(2 * WIDTH), rows, HEADS, 3 * WIDTH)
    _bar()
    linattn_apply(att, qkv, kv, rows, HEADS, 3 * WIDTH, WIDTH)
    _bar()
    if tid == 0:
        timer[17] += external_call["maxmo_qtimer", UInt64]() - t_sec
    t_sec = external_call["maxmo_qtimer", UInt64]()
    _proj(h, WIDTH, att, WIDTH, _w(arena, table, T_O), rows, WIDTH, WIDTH, 0, vtcm, vtcm_bytes, timer)
    add_bias_rows(h, _f(arena, table, T_OB), rows, WIDTH, WIDTH)
    gate_add_rows(dst, h, mod.unsafe_offset(2 * WIDTH), rows, WIDTH)
    _bar()
    if tid == 0:
        timer[20] += external_call["maxmo_qtimer", UInt64]() - t_sec

    # ---- cross-attention over the projected caption ----
    t_sec = external_call["maxmo_qtimer", UInt64]()
    _proj(att, WIDTH, dst, WIDTH, _w(arena, table, T_XQ), rows, WIDTH, WIDTH, 0, vtcm, vtcm_bytes, timer)
    add_bias_rows(att, _f(arena, table, T_XQB), rows, WIDTH, WIDTH)
    rmsnorm_rows(att, _f(arena, table, T_XNQ), rows, WIDTH, WIDTH, RMS_EPS, False)
    _proj(
        capk, WIDTH, cap, WIDTH, _w(arena, table, T_XK),
        CAPTION_PAD, WIDTH, WIDTH, 0, vtcm, vtcm_bytes, timer,
    )
    add_bias_rows(capk, _f(arena, table, T_XKB), CAPTION_PAD, WIDTH, WIDTH)
    rmsnorm_rows(capk, _f(arena, table, T_XNK), CAPTION_PAD, WIDTH, WIDTH, RMS_EPS, False)
    _proj(
        capv, WIDTH, cap, WIDTH, _w(arena, table, T_XV),
        CAPTION_PAD, WIDTH, WIDTH, 0, vtcm, vtcm_bytes, timer,
    )
    add_bias_rows(capv, _f(arena, table, T_XVB), CAPTION_PAD, WIDTH, WIDTH)
    _bar()
    if mode == 3:
        xattn_scores(
            dst, att, capk,
            work.unsafe_offset(X_QH),
            work.unsafe_offset(X_KT),
            work.unsafe_offset(X_SC),
            rows, vtcm, vtcm_bytes, timer,
        )
        return
    if mode == 2:
        xattn_hmx(
            h, att, capk, capv,
            work.unsafe_offset(X_QH),
            work.unsafe_offset(X_KT),
            work.unsafe_offset(X_VT),
            work.unsafe_offset(X_SC),
            work.unsafe_offset(X_OH),
            rows, vtcm, vtcm_bytes, timer,
        )
    else:
        xattn_transpose(kt, capk, CAPTION_TOKENS, CAPTION_PAD, CROSS_HEADS, WIDTH)
        _bar()
        # K and V are 2.95 MB and every query row reads all of them. Stage both
        # in VTCM once; the attention's reads then leave DDR alone.
        var kt_v = vtcm.unsafe_bitcast[Float32]()
        var v_v = kt_v.unsafe_offset(CROSS_HEADS * CROSS_HEAD_DIM * CAPTION_PAD)
        var kt_vecs = CROSS_HEADS * CROSS_HEAD_DIM * CAPTION_PAD // 64
        for vi in range(tid, kt_vecs, HVX_WORKERS):
            var o = vi * 64
            kt_v.unsafe_store(o, kt.unsafe_load[width=64](o))
        var v_vecs = CAPTION_PAD * WIDTH // 64
        for vi in range(tid, v_vecs, HVX_WORKERS):
            var o = vi * 64
            v_v.unsafe_store(o, capv.unsafe_load[width=64](o))
        _bar()
        xattn(h, att, kt_v, v_v, rows, CAPTION_TOKENS, CAPTION_PAD, CROSS_HEADS, WIDTH)
        _bar()
    _proj(att, WIDTH, h, WIDTH, _w(arena, table, T_XO), rows, WIDTH, WIDTH, 0, vtcm, vtcm_bytes, timer)
    add_bias_rows(att, _f(arena, table, T_XOB), rows, WIDTH, WIDTH)
    add_rows(dst, att, rows, WIDTH)
    _bar()
    if tid == 0:
        timer[18] += external_call["maxmo_qtimer", UInt64]() - t_sec

    # ---- GLUMBConv FFN ----
    t_sec = external_call["maxmo_qtimer", UInt64]()
    ada_ln(
        h, dst, mod.unsafe_offset(3 * WIDTH), mod.unsafe_offset(4 * WIDTH),
        rows, WIDTH, NORM_EPS,
    )
    _bar()
    _proj(ff, INNER, h, WIDTH, _w(arena, table, T_FI), rows, INNER, WIDTH, 0, vtcm, vtcm_bytes, timer)
    bias_silu_rows(ff, _f(arena, table, T_FIB), rows, INNER)
    _bar()
    var t_glumb = external_call["maxmo_qtimer", UInt64]()
    glumb_dw(gate, ff, depth, _f(arena, table, T_FDB), rows // wd, wd, FFN)
    _bar()
    if tid == 0:
        timer[22] += external_call["maxmo_qtimer", UInt64]() - t_glumb
    _proj(att, WIDTH, gate, FFN, _w(arena, table, T_FP), rows, WIDTH, FFN, 0, vtcm, vtcm_bytes, timer)
    gate_add_rows(dst, att, mod.unsafe_offset(5 * WIDTH), rows, WIDTH)
    _bar()
    if tid == 0:
        timer[19] += external_call["maxmo_qtimer", UInt64]() - t_sec
        timer[21] = external_call["maxmo_qtimer", UInt64]() - t_block


def maxmo_sana_block(
    dst: Pointer[Float32, MutUntrackedOrigin],
    arena: Pointer[UInt8, ImmUntrackedOrigin],
    x: Pointer[Float32, ImmUntrackedOrigin],
    cap: Pointer[Float32, ImmUntrackedOrigin],
    mod: Pointer[Float32, ImmUntrackedOrigin],
    depth: Pointer[Float32, ImmUntrackedOrigin],
    table: Pointer[UInt32, ImmUntrackedOrigin],
    work: Pointer[Float32, MutUntrackedOrigin],
    rows: Int,
    wd: Int,
    mode: Int,
    blocks: Int,
    vtcm: Pointer[UInt8, MutUntrackedOrigin],
    vtcm_bytes: Int,
    times: Pointer[UInt64, MutUntrackedOrigin],
):
    """Runs `blocks` consecutive blocks; the host supplies per-block tables."""
    var timer = work.unsafe_offset(W_TIMER).unsafe_bitcast[UInt64]()
    if Int(npu_thread_idx()) == 0:
        for i in range(16, 23):
            timer[i] = 0
    _bar()
    for block in range(blocks):
        var xin = x
        if block > 0:
            xin = dst
        _sana_block_one(
            dst,
            arena,
            xin,
            cap,
            mod.unsafe_offset(block * 6 * WIDTH),
            depth.unsafe_offset(block * 9 * INNER),
            table.unsafe_offset(block * TABLE_WORDS),
            work,
            rows,
            wd,
            mode,
            block == 0,
            vtcm,
            vtcm_bytes,
            times,
        )
