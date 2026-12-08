"""Diffusion-transformer token mixing (Sana-Sprint block): the GLUMB 3x3 depthwise convolution with its SiLU gate, and
ReLU linear attention as two passes (per-head key-value summary, then the per-token apply)."""

from qaic_std.target import npu_thread_idx
from std.math import max
from std.memory import stack_allocation
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from model_gen import HVX_WORKERS
from prim_hvx import F, _vec_exp64, _vec_silu


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def hexmo_glumb_dw_f32(
    o: Pointer[Float32, MutUntrackedOrigin],
    y: Pointer[Float32, ImmUntrackedOrigin],
    w: Pointer[Float32, ImmUntrackedOrigin],
    b: Pointer[Float32, ImmUntrackedOrigin],
    h: Int,
    wd: Int,
    f: Int,
) abi("C"):
    """o[t][c] = dw(y)[t][c] * silu(dw(y)[t][f + c]) for a [h][wd] token grid, y [h*wd][2f], f % 64 == 0.
    dw is the 3x3 depthwise convolution (zero padding, bias b [2f]); w holds its taps tap-major, [9][2f]."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var f2 = 2 * f
    for t in range(tid, h * wd, HVX_WORKERS):
        var r = t // wd
        var c = t - r * wd
        for j in range(0, f, 64):
            var a = b.unsafe_load[width=64](j)
            var g = b.unsafe_load[width=64](f + j)
            for dy in range(3):
                var rr = r + dy - 1
                if rr < 0 or rr >= h:
                    continue
                for dx in range(3):
                    var cc = c + dx - 1
                    if cc < 0 or cc >= wd:
                        continue
                    var src = y.unsafe_offset((rr * wd + cc) * f2)
                    var tap = w.unsafe_offset((dy * 3 + dx) * f2)
                    a += src.unsafe_load[width=64](j) * tap.unsafe_load[width=64](j)
                    g += src.unsafe_load[width=64](f + j) * tap.unsafe_load[width=64](f + j)
            o.unsafe_store(t * f + j, a * _vec_silu(g))


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def hexmo_linattn_kv_f32(
    kv: Pointer[Float32, MutUntrackedOrigin],
    k: Pointer[Float32, ImmUntrackedOrigin],
    v: Pointer[Float32, ImmUntrackedOrigin],
    n: Int,
    heads: Int,
    ld: Int,
) abi("C"):
    """Per head (head_dim 32): kv[h][d][e] = sum_t relu(k[t][h][d]) * v[t][h][e], and row 32 of kv[h] holds
    ksum[h][d] = sum_t relu(k[t][h][d]). kv is [heads][33][32]; k and v are [n][ld] with head h at column h * 32."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for hh in range(tid, heads, HVX_WORKERS):
        var base = kv.unsafe_offset(hh * 33 * 32)
        for i in range(33):
            base.unsafe_store(i * 32, SIMD[F, 32](0))
        for t in range(n):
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


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def hexmo_linattn_apply_f32(
    dst: Pointer[Float32, MutUntrackedOrigin],
    q: Pointer[Float32, ImmUntrackedOrigin],
    kv: Pointer[Float32, ImmUntrackedOrigin],
    n: Int,
    heads: Int,
    ld: Int,
) abi("C"):
    """dst[t][h] = (relu(q[t][h]) @ kv[h]) / (relu(q[t][h]) . ksum[h] + 1e-15), head_dim 32; dst and q are [n][ld]."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for t in range(tid, n, HVX_WORKERS):
        for hh in range(heads):
            var qr = q.unsafe_offset(t * ld + hh * 32)
            var base = kv.unsafe_offset(hh * 33 * 32)
            var acc = SIMD[F, 32](0)
            var den = Float32(0)
            for d in range(32):
                var qd = qr.unsafe_load(d)
                if qd < 0:
                    qd = 0
                acc += SIMD[F, 32](qd) * base.unsafe_load[width=32](d * 32)
                den += qd * base.unsafe_load(32 * 32 + d)
            dst.unsafe_store(t * ld + hh * 32, acc * SIMD[F, 32](1.0 / (den + 1e-15)))


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def hexmo_xattn_f32(
    dst: Pointer[Float32, MutUntrackedOrigin],
    q: Pointer[Float32, ImmUntrackedOrigin],
    kt: Pointer[Float32, ImmUntrackedOrigin],
    v: Pointer[Float32, ImmUntrackedOrigin],
    n: Int,
    nk: Int,
    heads: Int,
    ld: Int,
) abi("C"):
    """Non-causal softmax cross-attention, head_dim 72, no mask: dst[t][h] = softmax_s(q . k / sqrt(72)) v.
    q and dst are [n][ld], v is [nk][ld] (head h at column h * 72). kt is K transposed per head and padded to
    nkp = ceil64(nk) keys: kt[h][d][s], so one 64-lane multiply-add scores 64 keys with no horizontal reduction.
    The scores of one (token, head) live in a stack row; pad keys are zeroed after the exp, so they weigh nothing."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var nkp = (nk + 63) // 64 * 64
    device_assert(nkp <= 1024, "xattn: key count exceeds the 1024-float stack row")
    var scale = SIMD[F, 64](0.11785113019775793)  # 1 / sqrt(72)
    var sc = stack_allocation[1024, DType.float32, alignment=128]()
    for t in range(tid, n, HVX_WORKERS):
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
                sc.unsafe_store(j, _vec_exp64(sc.unsafe_load[width=64](j) - mb))
            for j in range(nk, nkp):
                sc.unsafe_store(j, 0)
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
