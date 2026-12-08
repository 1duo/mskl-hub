"""Rotary position embedding (RoPE) for one decode token."""

from qaic_std.target import npu_thread_idx
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from model_gen import HVX_WORKERS, ROPE_HALF
from prim_hvx import F


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_rope_f32(
    x: Pointer[Float32, MutUntrackedOrigin],
    cos: Pointer[Float32, ImmUntrackedOrigin],
    sin: Pointer[Float32, ImmUntrackedOrigin],
    n_heads: Int,
    stride: Int,
) abi("C"):
    """Partial rotate-half RoPE on the first ROPE_DIM of each head's dims (head h starts at h*stride):
    x1=x[0:half], x2=x[half:2*half]; out1 = x1*cos - x2*sin; out2 = x2*cos + x1*sin. cos/sin are the
    [half] row for this position. One 32-lane f32 vector per load/store."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    comptime NR = ROPE_HALF // 32
    var cs = Array[SIMD[F, 32], NR](fill=SIMD[F, 32](0))
    var sn = Array[SIMD[F, 32], NR](fill=SIMD[F, 32](0))
    comptime for j in range(NR):
        cs[j] = cos.unsafe_load[width=32](j * 32)
        sn[j] = sin.unsafe_load[width=32](j * 32)
    for h in range(tid, n_heads, HVX_WORKERS):
        var hp = x.unsafe_offset(h * stride)
        for j in range(NR):
            var x1 = hp.unsafe_load[width=32](j * 32)
            var x2 = hp.unsafe_load[width=32](ROPE_HALF + j * 32)
            hp.unsafe_store(j * 32, x1 * cs[j] - x2 * sn[j])
            hp.unsafe_store(ROPE_HALF + j * 32, x2 * cs[j] + x1 * sn[j])
