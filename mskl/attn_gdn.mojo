"""GatedDeltaNet decode (the linear-attention layer of Qwen3.5 and Bonsai): causal conv, state update,
and the gated output norm."""

from qaic_std.target import npu_thread_idx
from std.ffi import external_call
from std.math import exp, log, sqrt
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from model_gen import GDN_AB_PAD, GDN_CH, GDN_CONV_ELEMS, GDN_D, GDN_H, GDN_KH, GDN_SCALE, HVX_WORKERS
from tune import CONV_TANH, PF_CONV_ROWS, PF_CONV_TANH, PF_GATE_TANH, PF_GDN_ACC
from prim_math import _silu_tanh
from prim_hvx import F, _l2fetch_range, _sigmoid, _silu_fast, _vec_sigmoid


@inline(.always)
def _vtcm_scratch(tid: Int) -> Pointer[Float32, MutUntrackedOrigin]:
    """Per-worker VTCM region for one head's decayed state rows (64 KiB)."""
    var addr = external_call["maxmo_vtcm_scratch_addr", UInt32](Int32(tid))
    return Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(addr))


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_gdn_conv_f32(
    dst: Pointer[Float32, MutUntrackedOrigin],
    inp: Pointer[Float32, ImmUntrackedOrigin],
    state: Pointer[Float32, MutUntrackedOrigin],
    convw: Pointer[Float32, ImmUntrackedOrigin],
) abi("C"):
    """Depthwise causal conv (kernel GDN_CONV_K) + SiLU over GDN_CH channels, one token. state =
    [GDN_CONV_K-1][GDN_CH] previous inputs (oldest first), convw = [tap 0..K-1][GDN_CH] with the last tap
    on the current input. Updates state."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    if tid == 0:   # cold every token: the state ring and the conv taps
        _l2fetch_range(state.unsafe_bitcast[UInt8](), GDN_CONV_ELEMS * 4)
        _l2fetch_range(convw.unsafe_bitcast[UInt8](), (GDN_CONV_ELEMS + GDN_CH) * 4)
    var per = (GDN_CH // 64) // HVX_WORKERS   # contiguous channel range per worker: sequential 6 KiB per buffer
    for c in range(tid * per, tid * per + per):
        var o = c * 64
        var s0 = state.unsafe_load[width=64](o)
        var s1 = state.unsafe_load[width=64](GDN_CH + o)
        var s2 = state.unsafe_load[width=64](2 * GDN_CH + o)
        var cur = inp.unsafe_load[width=64](o)
        var z = convw.unsafe_load[width=64](o) * s0 + convw.unsafe_load[width=64](GDN_CH + o) * s1
        z += convw.unsafe_load[width=64](2 * GDN_CH + o) * s2 + convw.unsafe_load[width=64](3 * GDN_CH + o) * cur
        comptime if CONV_TANH:
            dst.unsafe_store(o, _silu_tanh(z))
        else:
            dst.unsafe_store(o, z * _vec_sigmoid(z))
        state.unsafe_store(o, s1)
        state.unsafe_store(GDN_CH + o, s2)
        state.unsafe_store(2 * GDN_CH + o, cur)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_gdn_conv_vtcm_f32(
    dst: Pointer[Float32, MutUntrackedOrigin],
    inp: Pointer[Float32, ImmUntrackedOrigin],
    state: Pointer[Float32, MutUntrackedOrigin],
    state_c: Pointer[Float32, ImmUntrackedOrigin],
    convw_c: Pointer[Float32, ImmUntrackedOrigin],
) abi("C"):
    """Same conv as maxmo_gdn_conv_f32, but the previous state ring and the taps
    are read from a VTCM staging copy (`state_c`, `convw_c`) while the updated
    ring is written back to DDR `state`."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var per = (GDN_CH // 64) // HVX_WORKERS
    for c in range(tid * per, tid * per + per):
        var o = c * 64
        var s0 = state_c.unsafe_load[width=64](o)
        var s1 = state_c.unsafe_load[width=64](GDN_CH + o)
        var s2 = state_c.unsafe_load[width=64](2 * GDN_CH + o)
        var cur = inp.unsafe_load[width=64](o)
        var z = convw_c.unsafe_load[width=64](o) * s0 + convw_c.unsafe_load[width=64](GDN_CH + o) * s1
        z += convw_c.unsafe_load[width=64](2 * GDN_CH + o) * s2 + convw_c.unsafe_load[width=64](3 * GDN_CH + o) * cur
        var sv = _silu_tanh(z) if CONV_TANH else z * _vec_sigmoid(z)
        dst.unsafe_store(o, sv)
        state.unsafe_store(o, s1)
        state.unsafe_store(GDN_CH + o, s2)
        state.unsafe_store(2 * GDN_CH + o, cur)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_gdn_step_f32(
    S: Pointer[Float32, MutUntrackedOrigin],
    qkv: Pointer[Float32, MutUntrackedOrigin],
    bb: Pointer[Float32, ImmUntrackedOrigin],
    aa: Pointer[Float32, ImmUntrackedOrigin],
    ssm_a: Pointer[Float32, ImmUntrackedOrigin],
    dt_bias: Pointer[Float32, ImmUntrackedOrigin],
    dst: Pointer[Float32, MutUntrackedOrigin],
) abi("C"):
    """One-token gated delta rule, GDN_H heads of GDN_D x GDN_D fp32 state S[h][k][v].
    q,k are L2-normalised (eps 1e-6, inside the rule) and q scaled by 1/sqrt(GDN_D); beta = sigmoid(b);
    g = ssm_a * softplus(a + dt_bias) (ssm_a = -exp(A_log) is stored directly in the GGUF);
      S = S*exp(g);  kv = S^T k;  delta = (v - kv)*beta;  S += k (x) delta;  out = S^T q.
    qkv ([GDN_CH], conv output) is normalised in place; q|k|v = qkv[0:GDN_H*GDN_D]|
    [GDN_H*GDN_D:2*GDN_H*GDN_D]|[2*GDN_H*GDN_D:GDN_CH]."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    if tid < GDN_H:   # prime this worker's first head; the loop prefetches the next one
        var S0 = S.unsafe_offset(tid * GDN_D * GDN_D)
        _l2fetch_range(S0.unsafe_bitcast[UInt8](), GDN_D * GDN_D * 4)
    for h in range(tid, GDN_H, HVX_WORKERS):
        var nh = h + HVX_WORKERS
        if nh < GDN_H:
            var Sn = S.unsafe_offset(nh * GDN_D * GDN_D)
            _l2fetch_range(Sn.unsafe_bitcast[UInt8](), GDN_D * GDN_D * 4)
        # q/k have GDN_KH heads shared by GDN_H // GDN_KH value heads each (value head h reads q/k head h % GDN_KH).
        # GDN_KH is a multiple of HVX_WORKERS, so one worker owns every value head of a q/k head and visits the
        # first (h < GDN_KH) before the rest: it normalises the shared head in place once.
        var hk = h % GDN_KH
        var qp = qkv.unsafe_offset(hk * GDN_D)
        var kp = qkv.unsafe_offset(GDN_KH * GDN_D + hk * GDN_D)
        var vp = qkv.unsafe_offset(2 * GDN_KH * GDN_D + h * GDN_D)
        if h < GDN_KH:
            var qv = qp.unsafe_load[width=128](0)
            var kv = kp.unsafe_load[width=128](0)
            var qs = 1.0 / sqrt((qv * qv).reduce_add() + 1e-6) * GDN_SCALE
            var ks = 1.0 / sqrt((kv * kv).reduce_add() + 1e-6)
            qv = qv * SIMD[F, 128](qs)
            kv = kv * SIMD[F, 128](ks)
            qp.unsafe_store(0, qv)  # whole-vector stores only
            kp.unsafe_store(0, kv)
        var x = aa[unsafe_offset=h] + dt_bias[unsafe_offset=h]
        var sp = x
        if x <= 20.0:
            sp = log(1.0 + exp(x))
        var decay = SIMD[F, 128](exp(ssm_a[unsafe_offset=h] * sp))
        var beta = SIMD[F, 128](_sigmoid(bb[unsafe_offset=h]))
        var Sh = S.unsafe_offset(h * GDN_D * GDN_D)
        var kvm = SIMD[F, 128](0)
        for r in range(GDN_D):   # pass 1: kvm only (the decayed row is recomputed in pass 2 instead of stored)
            var row = Sh.unsafe_load[width=128](r * GDN_D) * decay
            kvm += row * SIMD[F, 128](kp[unsafe_offset=r])
        var delta = (vp.unsafe_load[width=128](0) - kvm) * beta
        var o = SIMD[F, 128](0)
        for r in range(GDN_D):
            var row = Sh.unsafe_load[width=128](r * GDN_D) * decay + SIMD[F, 128](kp[unsafe_offset=r]) * delta
            Sh.unsafe_store(r * GDN_D, row)
            o += row * SIMD[F, 128](qp[unsafe_offset=r])
        dst.unsafe_store(h * GDN_D, o)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_gdn_step_norm_f32(
    S: Pointer[Float32, MutUntrackedOrigin],
    qkv: Pointer[Float32, MutUntrackedOrigin],
    bb: Pointer[Float32, ImmUntrackedOrigin],
    aa: Pointer[Float32, ImmUntrackedOrigin],
    ssm_a: Pointer[Float32, ImmUntrackedOrigin],
    dt_bias: Pointer[Float32, ImmUntrackedOrigin],
    z: Pointer[Float32, ImmUntrackedOrigin],
    norm_w: Pointer[Float32, ImmUntrackedOrigin],
    dst: Pointer[Float32, MutUntrackedOrigin],
) abi("C"):
    """One-token gated delta rule with the gated RMSNorm folded into the output.

    The first sweep computes kvm and stages the decayed rows in per-worker
    VTCM; the second sweep reads them from VTCM, writes the updated state and
    accumulates the output.  dst = norm_w * rmsnorm(o) * silu(z)."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var vt = _vtcm_scratch(tid)
    if tid < GDN_H:
        var S0 = S.unsafe_offset(tid * GDN_D * GDN_D)
        _l2fetch_range(S0.unsafe_bitcast[UInt8](), GDN_D * GDN_D * 4)
    for h in range(tid, GDN_H, HVX_WORKERS):
        var nh = h + HVX_WORKERS
        if nh < GDN_H:
            var Sn = S.unsafe_offset(nh * GDN_D * GDN_D)
            _l2fetch_range(Sn.unsafe_bitcast[UInt8](), GDN_D * GDN_D * 4)
        # q/k have GDN_KH heads shared by GDN_H // GDN_KH value heads each (value head h reads q/k head h % GDN_KH).
        # GDN_KH is a multiple of HVX_WORKERS, so one worker owns every value head of a q/k head and visits the
        # first (h < GDN_KH) before the rest: it normalises the shared head in place once.
        var hk = h % GDN_KH
        var qp = qkv.unsafe_offset(hk * GDN_D)
        var kp = qkv.unsafe_offset(GDN_KH * GDN_D + hk * GDN_D)
        var vp = qkv.unsafe_offset(2 * GDN_KH * GDN_D + h * GDN_D)
        if h < GDN_KH:
            var qv = qp.unsafe_load[width=128](0)
            var kv = kp.unsafe_load[width=128](0)
            var qs = 1.0 / sqrt((qv * qv).reduce_add() + 1e-6) * GDN_SCALE
            var ks = 1.0 / sqrt((kv * kv).reduce_add() + 1e-6)
            qv = qv * SIMD[F, 128](qs)
            kv = kv * SIMD[F, 128](ks)
            qp.unsafe_store(0, qv)  # whole-vector stores only
            kp.unsafe_store(0, kv)
        var x = aa[unsafe_offset=h] + dt_bias[unsafe_offset=h]
        var sp = x
        if x <= 20.0:
            sp = log(1.0 + exp(x))
        var decay = SIMD[F, 128](exp(ssm_a[unsafe_offset=h] * sp))
        var beta = SIMD[F, 128](_sigmoid(bb[unsafe_offset=h]))
        var Sh = S.unsafe_offset(h * GDN_D * GDN_D)
        var kvm = SIMD[F, 128](0)
        for r in range(GDN_D):
            var row = Sh.unsafe_load[width=128](r * GDN_D) * decay
            vt.unsafe_store(r * GDN_D, row)
            kvm += row * SIMD[F, 128](kp[unsafe_offset=r])
        var delta = (vp.unsafe_load[width=128](0) - kvm) * beta
        var o = SIMD[F, 128](0)
        for r in range(GDN_D):
            var row = vt.unsafe_load[width=128](r * GDN_D) + SIMD[F, 128](kp[unsafe_offset=r]) * delta
            Sh.unsafe_store(r * GDN_D, row)
            o += row * SIMD[F, 128](qp[unsafe_offset=r])
        var oa = o.slice[64, offset=0]()
        var ob = o.slice[64, offset=64]()
        var inv = SIMD[F, 64](1.0 / sqrt((oa * oa + ob * ob).reduce_add() / Float32(GDN_D) + 1e-6))
        var z0 = z.unsafe_offset(h * GDN_D).unsafe_load[width=64](0)
        var z1 = z.unsafe_offset(h * GDN_D).unsafe_load[width=64](64)
        var w0 = norm_w.unsafe_load[width=64](0)
        var w1 = norm_w.unsafe_load[width=64](64)
        # silu(z) through the vector tanh: _vec_sigmoid's fp32 divide lowers to scalar
        # reciprocals (the same fix took 0.9 ms/token off the Qwen step and 1.6 ms
        # off Bonsai). 24 GDN layers x 32 heads x 2x64 lanes here.
        dst.unsafe_store(h * GDN_D, w0 * (oa * inv) * _silu_tanh(z0))
        dst.unsafe_store(h * GDN_D + 64, w1 * (ob * inv) * _silu_tanh(z1))


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_gdn_gatenorm_f32(
    y: Pointer[Float32, MutUntrackedOrigin],
    o: Pointer[Float32, ImmUntrackedOrigin],
    z: Pointer[Float32, ImmUntrackedOrigin],
    w: Pointer[Float32, ImmUntrackedOrigin],
) abi("C"):
    """RMSNormGated per head (GDN_D): y = w * (o * rsqrt(mean(o^2)+1e-6)) * silu(z).
    w is the plain ssm_norm weight."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    if tid == 0:   # o and z are the previous phase's output: hint them once for all heads
        _l2fetch_range(o.unsafe_bitcast[UInt8](), GDN_H * GDN_D * 4)
        _l2fetch_range(z.unsafe_bitcast[UInt8](), GDN_H * GDN_D * 4)
    for h in range(tid, GDN_H, HVX_WORKERS):
        var base = h * GDN_D
        var a0 = o.unsafe_load[width=64](base)
        var a1 = o.unsafe_load[width=64](base + 64)
        var inv = SIMD[F, 64](1.0 / sqrt((a0 * a0 + a1 * a1).reduce_add() / Float32(GDN_D) + 1e-6))
        var z0 = z.unsafe_load[width=64](base)
        var z1 = z.unsafe_load[width=64](base + 64)
        y.unsafe_store(base, w.unsafe_load[width=64](0) * (a0 * inv) * (z0 * _vec_sigmoid(z0)))
        y.unsafe_store(base + 64, w.unsafe_load[width=64](64) * (a1 * inv) * (z1 * _vec_sigmoid(z1)))


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_gdn_rows_f32(
    S: Pointer[Float32, MutUntrackedOrigin],
    qkv: Pointer[Float32, MutUntrackedOrigin],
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
    vt: Pointer[Float32, MutUntrackedOrigin],
) abi("C"):
    """maxmo_gdn_step_norm_f32 for m consecutive tokens (prefill), rows at strides ldq / ldab / ldz / ldd.

    A head's recurrence only reads its own state and its own row inputs, so a worker runs each of its heads through
    all m tokens before the next head, with the head's state in VTCM (`vt`: two 64 KiB buffers per worker, the
    state and the decayed rows) and one DDR read and write of the state per layer instead of per token. No barrier
    inside: the caller's conv for all m rows happened before, the barrier after publishes every output row. Per
    token the arithmetic is maxmo_gdn_step_norm_f32's, operation for operation. ab holds beta at 0, alpha at
    GDN_AB_PAD."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var st = vt.unsafe_offset(tid * 2 * GDN_D * GDN_D)
    var dec = st.unsafe_offset(GDN_D * GDN_D)
    for h in range(tid, GDN_H, HVX_WORKERS):
        var Sh = S.unsafe_offset(h * GDN_D * GDN_D)
        for r in range(GDN_D):
            st.unsafe_store(r * GDN_D, Sh.unsafe_load[width=128](r * GDN_D))
        var hk = h % GDN_KH
        for t in range(m):
            var row = qkv.unsafe_offset(t * ldq)
            var qp = row.unsafe_offset(hk * GDN_D)
            var kp = row.unsafe_offset(GDN_KH * GDN_D + hk * GDN_D)
            var vp = row.unsafe_offset(2 * GDN_KH * GDN_D + h * GDN_D)
            if h < GDN_KH:
                var qv = qp.unsafe_load[width=128](0)
                var kv = kp.unsafe_load[width=128](0)
                var qs = 1.0 / sqrt((qv * qv).reduce_add() + 1e-6) * GDN_SCALE
                var ks = 1.0 / sqrt((kv * kv).reduce_add() + 1e-6)
                qp.unsafe_store(0, qv * SIMD[F, 128](qs))
                kp.unsafe_store(0, kv * SIMD[F, 128](ks))
            var abr = ab.unsafe_offset(t * ldab)
            var x = abr[unsafe_offset=GDN_AB_PAD + h] + dt_bias[unsafe_offset=h]
            var sp = x
            if x <= 20.0:
                sp = log(1.0 + exp(x))
            var decay = SIMD[F, 128](exp(ssm_a[unsafe_offset=h] * sp))
            var beta = SIMD[F, 128](_sigmoid(abr[unsafe_offset=h]))
            comptime NA = PF_GDN_ACC
            comptime assert NA == 1 or NA == 2 or NA == 4, "PF_GDN_ACC is 1, 2 or 4"
            var ka = Array[SIMD[F, 128], NA](fill=SIMD[F, 128](0))
            for r0 in range(0, GDN_D, NA):
                comptime for j in range(NA):
                    var r = r0 + j
                    var srow = st.unsafe_load[width=128](r * GDN_D) * decay
                    dec.unsafe_store(r * GDN_D, srow)
                    ka[j] += srow * SIMD[F, 128](kp[unsafe_offset=r])
            var kvm = ka[0]
            comptime for j in range(1, NA):
                kvm += ka[j]
            var delta = (vp.unsafe_load[width=128](0) - kvm) * beta
            var oa_ = Array[SIMD[F, 128], NA](fill=SIMD[F, 128](0))
            for r0 in range(0, GDN_D, NA):
                comptime for j in range(NA):
                    var r = r0 + j
                    var srow = dec.unsafe_load[width=128](r * GDN_D) + SIMD[F, 128](kp[unsafe_offset=r]) * delta
                    st.unsafe_store(r * GDN_D, srow)
                    oa_[j] += srow * SIMD[F, 128](qp[unsafe_offset=r])
            var o = oa_[0]
            comptime for j in range(1, NA):
                o += oa_[j]
            var oa = o.slice[64, offset=0]()
            var ob = o.slice[64, offset=64]()
            var inv = SIMD[F, 64](1.0 / sqrt((oa * oa + ob * ob).reduce_add() / Float32(GDN_D) + 1e-6))
            var zr = z.unsafe_offset(t * ldz + h * GDN_D)
            var z0 = zr.unsafe_load[width=64](0)
            var z1 = zr.unsafe_load[width=64](64)
            var w0 = norm_w.unsafe_load[width=64](0)
            var w1 = norm_w.unsafe_load[width=64](64)
            var dr = dst.unsafe_offset(t * ldd + h * GDN_D)
            comptime if PF_GATE_TANH:
                dr.unsafe_store(0, w0 * (oa * inv) * _silu_tanh(z0))
                dr.unsafe_store(64, w1 * (ob * inv) * _silu_tanh(z1))
            else:
                dr.unsafe_store(0, w0 * (oa * inv) * (z0 * _vec_sigmoid(z0)))
                dr.unsafe_store(64, w1 * (ob * inv) * (z1 * _vec_sigmoid(z1)))
        for r in range(GDN_D):
            Sh.unsafe_store(r * GDN_D, st.unsafe_load[width=128](r * GDN_D))


@inline(.always)
def _conv_rows_rowmajor(dst: Pointer[Float32, MutUntrackedOrigin], ldd: Int, inp: Pointer[Float32, ImmUntrackedOrigin],
                        ldi: Int, state: Pointer[Float32, MutUntrackedOrigin],
                        convw: Pointer[Float32, ImmUntrackedOrigin], m: Int, c0: Int, nc: Int):
    """Channels [c0, c0 + nc) of the prefill conv, row-major: the taps of row r are input rows r - 3 .. r (the
    ring state for r < 3), so each row is one contiguous read of nc floats behind an L2 hint two rows ahead,
    instead of a 256-byte column walk down all m rows. SiLU by _silu_fast.

    Two adjacent 64-channel chunks per 128-lane SiLU: _sigmoid_fast's serial chain then carries four independent
    HVX vectors, so the pipeline is not stalled on one 64-lane chain.  The per-element arithmetic is unchanged;
    a chunk tail smaller than 128 keeps the original 64-lane path."""
    for r in range(m):
        if r + 2 < m:
            _l2fetch_range(inp.unsafe_offset((r + 2) * ldi + c0).unsafe_bitcast[UInt8](), nc * 4)
        var j = 0
        while j + 128 <= nc:
            var o = c0 + j
            var x0 = SIMD[F, 128](0)
            var x1 = SIMD[F, 128](0)
            var x2 = SIMD[F, 128](0)
            if r >= 3:                       # x[i] = input of row r - 3 + i, the ring state before it
                x0 = inp.unsafe_load[width=128]((r - 3) * ldi + o)
            else:
                x0 = state.unsafe_load[width=128](r * GDN_CH + o)
            if r >= 2:
                x1 = inp.unsafe_load[width=128]((r - 2) * ldi + o)
            else:
                x1 = state.unsafe_load[width=128]((r + 1) * GDN_CH + o)
            if r >= 1:
                x2 = inp.unsafe_load[width=128]((r - 1) * ldi + o)
            else:
                x2 = state.unsafe_load[width=128]((r + 2) * GDN_CH + o)
            var z = convw.unsafe_load[width=128](o) * x0 + convw.unsafe_load[width=128](GDN_CH + o) * x1
            z += convw.unsafe_load[width=128](2 * GDN_CH + o) * x2 + \
                convw.unsafe_load[width=128](3 * GDN_CH + o) * inp.unsafe_load[width=128](r * ldi + o)
            dst.unsafe_store(r * ldd + o, _silu_fast[128](z))
            j += 128
        for jt in range(j, nc, 64):          # a 64-channel tail when nc is not a multiple of 128
            var o = c0 + jt
            var x = Array[SIMD[F, 64], 3](fill=SIMD[F, 64](0))
            comptime for i in range(3):
                var rr = r - 3 + i
                if rr >= 0:
                    x[i] = inp.unsafe_load[width=64](rr * ldi + o)
                else:
                    x[i] = state.unsafe_load[width=64]((rr + 3) * GDN_CH + o)
            var z = convw.unsafe_load[width=64](o) * x[0] + convw.unsafe_load[width=64](GDN_CH + o) * x[1]
            z += convw.unsafe_load[width=64](2 * GDN_CH + o) * x[2] + \
                convw.unsafe_load[width=64](3 * GDN_CH + o) * inp.unsafe_load[width=64](r * ldi + o)
            dst.unsafe_store(r * ldd + o, _silu_fast[64](z))
    # the ring after the m rows: the last three inputs (older ring entries first when m < 3)
    for j in range(0, nc, 64):
        var o = c0 + j
        var x = Array[SIMD[F, 64], 3](fill=SIMD[F, 64](0))
        comptime for i in range(3):
            var rr = m - 3 + i
            if rr >= 0:
                x[i] = inp.unsafe_load[width=64](rr * ldi + o)
            else:
                x[i] = state.unsafe_load[width=64]((rr + 3) * GDN_CH + o)
        comptime for i in range(3):
            state.unsafe_store(i * GDN_CH + o, x[i])


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_gdn_conv_rows_f32(
    dst: Pointer[Float32, MutUntrackedOrigin],
    ldd: Int,
    inp: Pointer[Float32, ImmUntrackedOrigin],
    ldi: Int,
    state: Pointer[Float32, MutUntrackedOrigin],
    convw: Pointer[Float32, ImmUntrackedOrigin],
    m: Int,
) abi("C"):
    """maxmo_gdn_conv_f32 for m consecutive tokens (prefill). A channel's conv only reads its own history, so a
    worker carries its channels' three previous inputs in registers across the m rows and writes the ring back once.
    Same contiguous channel ranges as the one-token kernel, same arithmetic per element; no barrier inside."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var per = (GDN_CH // 64) // HVX_WORKERS
    comptime if PF_CONV_ROWS:
        _conv_rows_rowmajor(dst, ldd, inp, ldi, state, convw, m, tid * per * 64, per * 64)
        return
    for c in range(tid * per, tid * per + per):
        var o = c * 64
        var s0 = state.unsafe_load[width=64](o)
        var s1 = state.unsafe_load[width=64](GDN_CH + o)
        var s2 = state.unsafe_load[width=64](2 * GDN_CH + o)
        var w0 = convw.unsafe_load[width=64](o)
        var w1 = convw.unsafe_load[width=64](GDN_CH + o)
        var w2 = convw.unsafe_load[width=64](2 * GDN_CH + o)
        var w3 = convw.unsafe_load[width=64](3 * GDN_CH + o)
        for r in range(m):
            var cur = inp.unsafe_load[width=64](r * ldi + o)
            var z = w0 * s0 + w1 * s1
            z += w2 * s2 + w3 * cur
            comptime if PF_CONV_TANH:
                dst.unsafe_store(r * ldd + o, _silu_tanh(z))
            else:
                dst.unsafe_store(r * ldd + o, z * _vec_sigmoid(z))
            s0 = s1
            s1 = s2
            s2 = cur
        state.unsafe_store(o, s0)
        state.unsafe_store(GDN_CH + o, s1)
        state.unsafe_store(2 * GDN_CH + o, s2)
