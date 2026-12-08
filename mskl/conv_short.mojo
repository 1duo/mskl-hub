"""LFM3 gated short convolution (decode, one token)."""

from qaic_std.target import npu_thread_idx
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from model_gen import HIDDEN, HVX_WORKERS, LFM_CONV_TAPS
from prim_hvx import F, _l2fetch_range


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_lfm_shortconv_f32(
    dst: Pointer[Float32, MutUntrackedOrigin],
    inp: Pointer[Float32, ImmUntrackedOrigin],
    state: Pointer[Float32, MutUntrackedOrigin],
    weight: Pointer[Float32, ImmUntrackedOrigin],
) abi("C"):
    """LFM gated depthwise short conv, one token. inp = in_proj(x) [3H]: B|C|X.
    state = [taps-1][H] previous gated values (oldest first); weight = [taps][H].
    dst = C * (Σ weight[k] * history[k]), then state shifts in B*X."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    comptime per = (HIDDEN // 64) // HVX_WORKERS
    for c in range(tid * per, tid * per + per):
        var o = c * 64
        var b = inp.unsafe_load[width=64](o)
        var c_ = inp.unsafe_load[width=64](HIDDEN + o)
        var x = inp.unsafe_load[width=64](2 * HIDDEN + o)
        var g = b * x
        var acc = SIMD[F, 64](0)
        comptime for k in range(LFM_CONV_TAPS - 1):
            acc += weight.unsafe_load[width=64](k * HIDDEN + o) * state.unsafe_load[width=64](k * HIDDEN + o)
        acc += weight.unsafe_load[width=64]((LFM_CONV_TAPS - 1) * HIDDEN + o) * g
        dst.unsafe_store(o, c_ * acc)
        comptime for k in range(LFM_CONV_TAPS - 2):
            state.unsafe_store(k * HIDDEN + o, state.unsafe_load[width=64]((k + 1) * HIDDEN + o))
        state.unsafe_store((LFM_CONV_TAPS - 2) * HIDDEN + o, g)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_lfm_shortconv_rows_f32(
    dst: Pointer[Float32, MutUntrackedOrigin],
    ldd: Int,
    inp: Pointer[Float32, ImmUntrackedOrigin],
    ldi: Int,
    state: Pointer[Float32, MutUntrackedOrigin],
    weight: Pointer[Float32, ImmUntrackedOrigin],
    m: Int,
) abi("C"):
    """maxmo_lfm_shortconv_f32 for m consecutive rows (prefill): row r of inp is in_proj(x_r) = B|C|X. With
    g_t = B_t * X_t (g_t for t < 0 from the state ring, oldest first), dst_r = C_r * (sum_k weight[k] g_{r-6+k}),
    then the ring holds the last TAPS - 1 g. Row-major (each row one contiguous read behind an L2 hint), the g of the
    earlier rows recomputed from their B and X; a worker owns the same channel range as the one-token kernel."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    comptime T = LFM_CONV_TAPS
    comptime per = (HIDDEN // 64) // HVX_WORKERS
    var c0 = tid * per * 64
    for r in range(m):
        if r + 2 < m:
            _l2fetch_range(inp.unsafe_offset((r + 2) * ldi + c0).unsafe_bitcast[UInt8](), per * 64 * 4)
            _l2fetch_range(inp.unsafe_offset((r + 2) * ldi + 2 * HIDDEN + c0).unsafe_bitcast[UInt8](), per * 64 * 4)
            _l2fetch_range(inp.unsafe_offset((r + 2) * ldi + HIDDEN + c0).unsafe_bitcast[UInt8](), per * 64 * 4)
        for j in range(per):
            var o = c0 + j * 64
            var acc = SIMD[F, 64](0)
            comptime for k in range(T):
                var t = r - (T - 1) + k
                var g: SIMD[F, 64]
                if t >= 0:
                    g = inp.unsafe_load[width=64](t * ldi + o) * inp.unsafe_load[width=64](t * ldi + 2 * HIDDEN + o)
                else:
                    g = state.unsafe_load[width=64]((t + T - 1) * HIDDEN + o)
                acc += weight.unsafe_load[width=64](k * HIDDEN + o) * g
            dst.unsafe_store(r * ldd + o, inp.unsafe_load[width=64](r * ldi + HIDDEN + o) * acc)
    # the ring after the m rows: g of rows m - T + 1 .. m - 1 (older ring entries first when m < T - 1)
    for j in range(per):
        var o = c0 + j * 64
        var ring = Array[SIMD[F, 64], T - 1](fill=SIMD[F, 64](0))
        comptime for k in range(T - 1):
            var t = m - (T - 1) + k
            if t >= 0:
                ring[k] = inp.unsafe_load[width=64](t * ldi + o) * inp.unsafe_load[width=64](t * ldi + 2 * HIDDEN + o)
            else:
                ring[k] = state.unsafe_load[width=64]((t + T - 1) * HIDDEN + o)
        comptime for k in range(T - 1):
            state.unsafe_store(k * HIDDEN + o, ring[k])
