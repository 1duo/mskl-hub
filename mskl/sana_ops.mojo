"""Sana-Sprint block primitives.

The block's non-projection math: adaLN-single, RMSNorm, the ReLU linear
attention (per-head 32x32 summary then apply), 72-wide softmax cross-attention,
the GLUMB 3x3 depthwise gate, and the residual/gate row updates. Every function
is called by the whole team; the block body places the barriers.
"""

from std.ffi import external_call
from std.math import max, sqrt
from std.memory import stack_allocation
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from qaic_std.target import npu_thread_idx

from gemm_hmx_proj import maxmo_hmx_proj
from model_gen import CAPTION_PAD, CAPTION_TOKENS, CROSS_HEADS, HVX_WORKERS, KIND_F16, WIDTH
from prim_hvx import F, _exp_fast, _vec_silu


def add_bias_rows(
    y: Pointer[Float32, MutUntrackedOrigin],
    bias: Pointer[Float32, ImmUntrackedOrigin],
    rows: Int,
    n: Int,
    ld: Int,
):
    """y[r][j] += bias[j] for `rows` rows of n columns."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for r in range(tid, rows, HVX_WORKERS):
        var yr = y.unsafe_offset(r * ld)
        for j in range(0, n, 64):
            yr.unsafe_store(j, yr.unsafe_load[width=64](j) + bias.unsafe_load[width=64](j))


def add_rows(
    x: Pointer[Float32, MutUntrackedOrigin],
    y: Pointer[Float32, ImmUntrackedOrigin],
    rows: Int,
    n: Int,
):
    """x += y on full rows."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for r in range(tid, rows, HVX_WORKERS):
        var xr = x.unsafe_offset(r * n)
        var yr = y.unsafe_offset(r * n)
        for j in range(0, n, 64):
            xr.unsafe_store(j, xr.unsafe_load[width=64](j) + yr.unsafe_load[width=64](j))


def gate_add_rows(
    x: Pointer[Float32, MutUntrackedOrigin],
    y: Pointer[Float32, ImmUntrackedOrigin],
    gate: Pointer[Float32, ImmUntrackedOrigin],
    rows: Int,
    n: Int,
):
    """x[r] += gate * y[r] for a shared gate row."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for r in range(tid, rows, HVX_WORKERS):
        var xr = x.unsafe_offset(r * n)
        var yr = y.unsafe_offset(r * n)
        for j in range(0, n, 64):
            xr.unsafe_store(j, xr.unsafe_load[width=64](j) + gate.unsafe_load[width=64](j) * yr.unsafe_load[width=64](j))


def bias_silu_rows(
    y: Pointer[Float32, MutUntrackedOrigin],
    bias: Pointer[Float32, ImmUntrackedOrigin],
    rows: Int,
    n: Int,
):
    """y = silu(y + bias) on full rows in one pass."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for r in range(tid, rows, HVX_WORKERS):
        var yr = y.unsafe_offset(r * n)
        for j in range(0, n, 64):
            yr.unsafe_store(j, _vec_silu(yr.unsafe_load[width=64](j) + bias.unsafe_load[width=64](j)))


def silu_rows(y: Pointer[Float32, MutUntrackedOrigin], rows: Int, n: Int):
    """y = silu(y) on full rows (n a multiple of 64)."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for r in range(tid, rows, HVX_WORKERS):
        var yr = y.unsafe_offset(r * n)
        for j in range(0, n, 64):
            yr.unsafe_store(j, _vec_silu(yr.unsafe_load[width=64](j)))


def rmsnorm_rows(
    x: Pointer[Float32, MutUntrackedOrigin],
    weight: Pointer[Float32, ImmUntrackedOrigin],
    rows: Int,
    n: Int,
    ld: Int,
    eps: Float32,
    relu: Bool,
):
    """x[r] = rmsnorm(x[r]) * weight, optionally followed by ReLU.

    The RMS is over the full row (n = all heads), which is what Sana's
    `rms_norm_across_heads` means. `ld` is the row stride.
    """
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for r in range(tid, rows, HVX_WORKERS):
        var xr = x.unsafe_offset(r * ld)
        var s = SIMD[F, 64](0)
        for j in range(0, n, 64):
            var v = xr.unsafe_load[width=64](j)
            s += v * v
        var inv = SIMD[F, 64](1.0 / sqrt(s.reduce_add() / Float32(n) + eps))
        for j in range(0, n, 64):
            var v = xr.unsafe_load[width=64](j) * inv * weight.unsafe_load[width=64](j)
            if relu:
                v = v.gt(0.0).select(v, SIMD[F, 64](0))
            xr.unsafe_store(j, v)


def ada_ln(
    dst: Pointer[Float32, MutUntrackedOrigin],
    src: Pointer[Float32, ImmUntrackedOrigin],
    shift: Pointer[Float32, ImmUntrackedOrigin],
    scale: Pointer[Float32, ImmUntrackedOrigin],
    rows: Int,
    n: Int,
    eps: Float32,
):
    """dst[r] = layernorm(src[r]) * (1 + scale) + shift (adaLN-single)."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for r in range(tid, rows, HVX_WORKERS):
        var xr = src.unsafe_offset(r * n)
        var yr = dst.unsafe_offset(r * n)
        var s = SIMD[F, 64](0)
        for j in range(0, n, 64):
            s += xr.unsafe_load[width=64](j)
        var mean = SIMD[F, 64](s.reduce_add() / Float32(n))
        var q = SIMD[F, 64](0)
        for j in range(0, n, 64):
            var d = xr.unsafe_load[width=64](j) - mean
            q += d * d
        var inv = SIMD[F, 64](1.0 / sqrt(q.reduce_add() / Float32(n) + eps))
        for j in range(0, n, 64):
            var nv = (xr.unsafe_load[width=64](j) - mean) * inv
            yr.unsafe_store(j, nv * (scale.unsafe_load[width=64](j) + 1.0) + shift.unsafe_load[width=64](j))


def linattn_kv(
    kv: Pointer[Float32, MutUntrackedOrigin],
    k: Pointer[Float32, ImmUntrackedOrigin],
    v: Pointer[Float32, ImmUntrackedOrigin],
    rows: Int,
    heads: Int,
    ld: Int,
):
    """kv[h][d][e] = sum_t relu(k[t][h][d]) * v[t][h][e]; row 32 is ksum.

    `k` and `v` are [rows][ld] with head h at column h * 32.
    """
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for hh in range(tid, heads, HVX_WORKERS):
        var base = kv.unsafe_offset(hh * 33 * 32)
        for i in range(33):
            base.unsafe_store(i * 32, SIMD[F, 32](0))
        for t in range(rows):
            var kr = k.unsafe_offset(t * ld + hh * 32)
            var vv = v.unsafe_load[width=32](t * ld + hh * 32)
            for d in range(32):
                var kd = kr.unsafe_load(d)
                if kd < 0:
                    kd = 0
                var row = base.unsafe_offset(d * 32)
                row.unsafe_store(0, row.unsafe_load[width=32](0) + SIMD[F, 32](kd) * vv)
            var ks = base.unsafe_offset(32 * 32)
            var kvec = kr.unsafe_load[width=32](0)
            ks.unsafe_store(0, ks.unsafe_load[width=32](0) + kvec.gt(0.0).select(kvec, SIMD[F, 32](0)))


def linattn_apply(
    dst: Pointer[Float32, MutUntrackedOrigin],
    q: Pointer[Float32, ImmUntrackedOrigin],
    kv: Pointer[Float32, ImmUntrackedOrigin],
    rows: Int,
    heads: Int,
    ldq: Int,
    ldd: Int,
):
    """dst[t][h] = (relu(q[t][h]) @ kv[h]) / (relu(q[t][h]) . ksum[h] + 1e-15)."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for t in range(tid, rows, HVX_WORKERS):
        for hh in range(heads):
            var qr = q.unsafe_offset(t * ldq + hh * 32)
            var base = kv.unsafe_offset(hh * 33 * 32)
            var acc = SIMD[F, 32](0)
            var den = Float32(0)
            for d in range(32):
                var qd = qr.unsafe_load(d)
                if qd < 0:
                    qd = 0
                acc += SIMD[F, 32](qd) * base.unsafe_load[width=32](d * 32)
                den += qd * base.unsafe_load(32 * 32 + d)
            dst.unsafe_store(t * ldd + hh * 32, acc * SIMD[F, 32](1.0 / (den + 1e-15)))


def xattn_transpose(
    kt: Pointer[Float32, MutUntrackedOrigin],
    k: Pointer[Float32, ImmUntrackedOrigin],
    nk: Int,
    nkp: Int,
    heads: Int,
    ld: Int,
):
    """kt[h][d][s] = k[s][h * 72 + d]; pad keys are zero because k's rows are."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for hh in range(tid, heads, HVX_WORKERS):
        for d in range(72):
            var dst = kt.unsafe_offset((hh * 72 + d) * nkp)
            for s in range(nk):
                dst.unsafe_store(s, k.unsafe_load(s * ld + hh * 72 + d))
            for s in range(nk, nkp):
                dst.unsafe_store(s, 0.0)


def xattn(
    dst: Pointer[Float32, MutUntrackedOrigin],
    q: Pointer[Float32, ImmUntrackedOrigin],
    kt: Pointer[Float32, ImmUntrackedOrigin],
    v: Pointer[Float32, ImmUntrackedOrigin],
    rows: Int,
    nk: Int,
    nkp: Int,
    heads: Int,
    ld: Int,
):
    """Non-causal softmax over `nk` keys, head 72; kt is transposed and padded."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var scale = SIMD[F, 64](0.11785113019775793)  # 1 / sqrt(72)
    var sc = stack_allocation[320, DType.float32, alignment=128]()
    for t in range(tid, rows, HVX_WORKERS):
        for hh in range(heads):
            var qr = q.unsafe_offset(t * ld + hh * 72)
            var ktr = kt.unsafe_offset(hh * 72 * nkp)
            var mv = SIMD[F, 64](-3.0e38)
            for j in range(0, nkp, 64):
                var d = SIMD[F, 64](0)
                for c in range(72):
                    d += SIMD[F, 64](qr.unsafe_load(c)) * ktr.unsafe_load[width=64](c * nkp + j)
                d = d * scale
                sc.unsafe_store(j, d)
                if j + 64 <= nk:
                    mv = max(mv, d)
            var m = mv.reduce_max()
            for j in range(nk // 64 * 64, nk):
                m = max(m, sc.unsafe_load(j))
            var mb = SIMD[F, 64](m)
            for j in range(0, nkp, 64):
                sc.unsafe_store(j, _exp_fast[64](sc.unsafe_load[width=64](j) - mb))
            for j in range(nk, nkp):
                sc.unsafe_store(j, 0.0)
            var lv = SIMD[F, 64](0)
            for j in range(0, nkp, 64):
                lv += sc.unsafe_load[width=64](j)
            var a = SIMD[F, 64](0)
            var b = SIMD[F, 8](0)
            for s in range(nk):
                var p = sc.unsafe_load(s)
                var vr = v.unsafe_offset(s * ld + hh * 72)
                a += SIMD[F, 64](p) * vr.unsafe_load[width=64](0)
                b += SIMD[F, 8](p) * vr.unsafe_load[width=8](64)
            var o = dst.unsafe_offset(t * ld + hh * 72)
            var inv = Float32(1.0) / lv.reduce_add()
            o.unsafe_store(0, a * SIMD[F, 64](inv))
            o.unsafe_store(64, b * SIMD[F, 8](inv))


@inline(.always)
def _barx():
    external_call["npu_barrier", NoneType]()


def _pack_q(
    dst: Pointer[Float32, MutUntrackedOrigin],
    q: Pointer[Float32, ImmUntrackedOrigin],
    head: Int,
    rows: Int,
):
    """q rows -> contiguous [rows][96], head 72 wide, the rest zero."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for r in range(tid, rows, HVX_WORKERS):
        var src = q.unsafe_offset(r * WIDTH + head * 72)
        var out = dst.unsafe_offset(r * 96)
        out.unsafe_store(0, src.unsafe_load[width=64](0))
        out.unsafe_store(64, src.unsafe_load[width=8](64))
        for d in range(72, 96):
            out.unsafe_store(d, 0.0)


def _tile_k(
    dst: Pointer[Float32, MutUntrackedOrigin],
    k: Pointer[Float32, ImmUntrackedOrigin],
    head: Int,
    nk: Int,
    nkp: Int,
):
    """K [nkp][72] -> the projection's [nkp/32][3] f16 HMX tiles (N=keys, K=96)."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var d16 = dst.unsafe_bitcast[Float16]()
    for n in range(tid, nkp, HVX_WORKERS):
        var nb = n // 32
        var nn = n % 32
        for d in range(96):
            var value = Float32(0)
            if d < 72 and n < nk:
                value = k.unsafe_load(n * WIDTH + head * 72 + d)
            var kb = d // 32
            var kk = d % 32
            d16.unsafe_store((nb * 3 + kb) * 1024 + (kk // 2) * 64 + 2 * nn + (kk % 2), Float16(value))


def _tile_v(
    dst: Pointer[Float32, MutUntrackedOrigin],
    v: Pointer[Float32, ImmUntrackedOrigin],
    head: Int,
    nk: Int,
    nkp: Int,
):
    """V [nkp][72] -> the projection's [3][nkp/32] f16 HMX tiles (N=96, K=keys)."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var d16 = dst.unsafe_bitcast[Float16]()
    for n in range(tid, 96, HVX_WORKERS):
        var nb = n // 32
        var nn = n % 32
        for kk in range(nkp):
            var value = Float32(0)
            if n < 72 and kk < nk:
                value = v.unsafe_load(kk * WIDTH + head * 72 + n)
            var kb = kk // 32
            var kx = kk % 32
            d16.unsafe_store((nb * 10 + kb) * 1024 + (kx // 2) * 64 + 2 * nn + (kx % 2), Float16(value))


def _softmax_scores(
    scores: Pointer[Float32, MutUntrackedOrigin],
    rows: Int,
    nk: Int,
    nkp: Int,
):
    """Scale, softmax over the first nk keys, zero the pad keys, normalize."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var scale = SIMD[F, 64](0.11785113019775793)  # 1 / sqrt(72)
    for r in range(tid, rows, HVX_WORKERS):
        var sr = scores.unsafe_offset(r * nkp)
        var mv = SIMD[F, 64](-3.0e38)
        for j in range(0, nkp, 64):
            var d = sr.unsafe_load[width=64](j) * scale
            sr.unsafe_store(j, d)
            if j + 64 <= nk:
                mv = max(mv, d)
        var m = mv.reduce_max()
        for j in range(nk // 64 * 64, nk):
            m = max(m, sr.unsafe_load(j))
        var mb = SIMD[F, 64](m)
        for j in range(0, nkp, 64):
            sr.unsafe_store(j, _exp_fast[64](sr.unsafe_load[width=64](j) - mb))
        for j in range(nk, nkp):
            sr.unsafe_store(j, 0.0)
        var lv = SIMD[F, 64](0)
        for j in range(0, nkp, 64):
            lv += sr.unsafe_load[width=64](j)
        var inv = SIMD[F, 64](1.0 / lv.reduce_add())
        for j in range(0, nkp, 64):
            sr.unsafe_store(j, sr.unsafe_load[width=64](j) * inv)


def _scatter_o(
    dst: Pointer[Float32, MutUntrackedOrigin],
    o: Pointer[Float32, ImmUntrackedOrigin],
    head: Int,
    rows: Int,
):
    """[rows][96] head result -> dst columns head * 72 ... + 72."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for r in range(tid, rows, HVX_WORKERS):
        var src = o.unsafe_offset(r * 96)
        var out = dst.unsafe_offset(r * WIDTH + head * 72)
        out.unsafe_store(0, src.unsafe_load[width=64](0))
        out.unsafe_store(64, src.unsafe_load[width=8](64))


def xattn_hmx(
    dst: Pointer[Float32, MutUntrackedOrigin],
    q: Pointer[Float32, ImmUntrackedOrigin],
    k: Pointer[Float32, ImmUntrackedOrigin],
    v: Pointer[Float32, ImmUntrackedOrigin],
    qh: Pointer[Float32, MutUntrackedOrigin],
    ktile: Pointer[Float32, MutUntrackedOrigin],
    vtile: Pointer[Float32, MutUntrackedOrigin],
    scores: Pointer[Float32, MutUntrackedOrigin],
    oh: Pointer[Float32, MutUntrackedOrigin],
    rows: Int,
    vtcm: Pointer[UInt8, MutUntrackedOrigin],
    vtcm_bytes: Int,
    times: Pointer[UInt64, MutUntrackedOrigin],
):
    """Cross-attention as two HMX GEMMs per head: scores then P V.

    Head width 72 is padded to 96, so every GEMM dimension is a multiple of 32.
    The K/V tiles are written on the device, so both projections force direct
    weight loads (flag 64): the DMA stage reads stale DDR for them.
    """
    for head in range(CROSS_HEADS):
        _pack_q(qh, q, head, rows)
        _tile_k(ktile, k, head, CAPTION_TOKENS, CAPTION_PAD)
        _tile_v(vtile, v, head, CAPTION_TOKENS, CAPTION_PAD)
        _barx()
        maxmo_hmx_proj(
            scores,
            qh,
            ktile.unsafe_bitcast[UInt8](),
            vtcm,
            vtcm_bytes,
            rows,
            CAPTION_PAD,
            96,
            96,
            CAPTION_PAD,
            64,
            KIND_F16,
            times,
        )
        _barx()
        _softmax_scores(scores, rows, CAPTION_TOKENS, CAPTION_PAD)
        _barx()
        maxmo_hmx_proj(
            oh,
            scores,
            vtile.unsafe_bitcast[UInt8](),
            vtcm,
            vtcm_bytes,
            rows,
            96,
            CAPTION_PAD,
            CAPTION_PAD,
            96,
            64,
            KIND_F16,
            times,
        )
        _barx()
        _scatter_o(dst, oh, head, rows)
        _barx()


def xattn_scores(
    dst: Pointer[Float32, MutUntrackedOrigin],
    q: Pointer[Float32, ImmUntrackedOrigin],
    k: Pointer[Float32, ImmUntrackedOrigin],
    qh: Pointer[Float32, MutUntrackedOrigin],
    ktile: Pointer[Float32, MutUntrackedOrigin],
    scores: Pointer[Float32, MutUntrackedOrigin],
    rows: Int,
    vtcm: Pointer[UInt8, MutUntrackedOrigin],
    vtcm_bytes: Int,
    times: Pointer[UInt64, MutUntrackedOrigin],
):
    """Debug: head 0 Q/K pack + score projection, dumped into dst[0:320]."""
    _pack_q(qh, q, 0, rows)
    _tile_k(ktile, k, 0, CAPTION_TOKENS, CAPTION_PAD)
    _barx()
    maxmo_hmx_proj(
        scores,
        qh,
        ktile.unsafe_bitcast[UInt8](),
        vtcm,
        vtcm_bytes,
        rows,
        CAPTION_PAD,
        96,
        96,
        CAPTION_PAD,
        64,
        KIND_F16,
        times,
    )
    _barx()
    var tid = Int(npu_thread_idx())
    if tid < HVX_WORKERS:
        for r in range(tid, rows, HVX_WORKERS):
            var s = scores.unsafe_offset(r * CAPTION_PAD)
            var d = dst.unsafe_offset(r * WIDTH)
            for j in range(0, CAPTION_PAD, 64):
                d.unsafe_store(j, s.unsafe_load[width=64](j))
    _barx()


def glumb_dw(
    dst: Pointer[Float32, MutUntrackedOrigin],
    y: Pointer[Float32, ImmUntrackedOrigin],
    taps: Pointer[Float32, ImmUntrackedOrigin],
    bias: Pointer[Float32, ImmUntrackedOrigin],
    h: Int,
    wd: Int,
    f: Int,
):
    """dst[t][c] = dw(y)[t][c] * silu(dw(y)[t][f + c]).

    y is the [h][wd][2f] SiLU of conv_inverted; taps are tap-major [9][2f];
    dst is [h][wd][f]. A worker owns whole 64-channel blocks and walks every
    token, so the three-row halo of one block stays in cache instead of
    streaming the full 2f channels once per token.
    """
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var f2 = 2 * f
    for jb in range(tid, f // 64, HVX_WORKERS):
        var j = jb * 64
        var ab = bias.unsafe_load[width=64](j)
        var gb = bias.unsafe_load[width=64](f + j)
        for r in range(h):
            for c in range(wd):
                var a = ab
                var g = gb
                for dy in range(3):
                    var rr = r + dy - 1
                    if rr < 0 or rr >= h:
                        continue
                    for dx in range(3):
                        var cc = c + dx - 1
                        if cc < 0 or cc >= wd:
                            continue
                        var src = y.unsafe_offset((rr * wd + cc) * f2)
                        var tap = taps.unsafe_offset((dy * 3 + dx) * f2)
                        a += src.unsafe_load[width=64](j) * tap.unsafe_load[width=64](j)
                        g += src.unsafe_load[width=64](f + j) * tap.unsafe_load[width=64](f + j)
                dst.unsafe_store((r * wd + c) * f + j, a * _vec_silu(g))
