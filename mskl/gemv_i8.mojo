"""Quantized GEMV with int8 activations (vrmpybus) for q4_0, q4_1, q8_0, q5_K and q6c weights.

One SIMD lane per OUTPUT ROW: a kernel keeps 64 rows' partial sums in one f32x64 accumulator and walks K,
broadcasting x[k]; the 64 rows' quantized values for one element position are one contiguous vector load. No
horizontal reductions, and every output store is a whole 256-byte vector (half-vector stores are lost
intermittently on this DSP). Layouts and the numpy twin: maxmo/scripts/pack_i8.py.

Variants: plain, residual-add, two projections in one stream, and the attention q/k/v group."""

from prim_assert import device_assert
from qaic_std.target import npu_thread_idx
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from model_gen import (
    FMT_Q4_0_BYTES, FMT_Q4_1_BYTES, FMT_Q5_K_BYTES, FMT_Q6C_BYTES, FMT_Q6C_ELEMS, FMT_Q6_K_BYTES,
    FMT_Q6_K_ELEMS, FMT_Q8_0_BYTES, HVX_WORKERS, KIND_Q4_0, KIND_Q4_1, KIND_Q5_K, KIND_Q6C, KIND_Q6_K, KIND_Q8_0,
)
from formats import Q4_0, Q4_1, Q5_K, Q6C, Q6_K, Q8_0, WeightFormat
from prim_tile import PF_AHEAD, PF_AHEAD_LONG, PREFETCH, gemv_tile
from prim_dma import DMA_SLOT, _dma_buf, _dma_start, _dma_wait
from prim_hvx import _l2fetch


@inline(.always)
def gemv[Fmt: WeightFormat, npass: Int](
    y: Pointer[Float32, MutUntrackedOrigin],
    act: Pointer[UInt8, ImmUntrackedOrigin],
    w: Pointer[UInt8, ImmUntrackedOrigin],
    k: Int,
    n: Int,
    kind_bits: Int,
    reps: Int,
):
    """Compile-time-format GEMV loop: one instantiation per (format, pass count), no tile dispatch."""
    var tid = Int(npu_thread_idx())
    var nth = (reps >> 16) & 0xFF   # benchmarking: reps = repeat | (threads << 16); 0 = all workers
    var group = (reps >> 24) & 0xFF # tiles per DMA descriptor: one large contiguous copy instead of per-tile starts
    var reps_n = reps & 0xFFFF
    if nth == 0:
        nth = HVX_WORKERS
    if tid >= nth:
        return
    var tiles = (n + 31) // 32
    var dma = (kind_bits & 16) != 0
    var tb = (k // Fmt.BLOCK_ELEMS) * Fmt.BLOCK_BYTES
    device_assert(k > 0 and k % 128 == 0, "gemv: k must be a positive multiple of 128")
    device_assert(n > 0, "gemv: n must be positive")
    device_assert(tb > 0, "gemv: unsupported weight format")
    device_assert(reps_n >= 1, "gemv: reps must be positive")
    if group < 1:
        group = 1
    var maxg = DMA_SLOT // tb
    if maxg < 1:
        # A tile larger than a DMA slot is read directly from DDR; never let `group` become zero.
        dma = False
        maxg = 1
    if group > maxg:
        group = maxg
    for _ in range(reps_n):
        if dma:
            # Each worker owns whole contiguous groups of `group` tiles. One DMA descriptor
            # copies the whole group into VTCM, so the fixed per-descriptor cost is amortized.
            var ngroups = (tiles + group - 1) // group
            var buf = 0
            var pending = (kind_bits & 32) != 0   # bit 5: the caller already started this worker's first group in slot 0
            var gi = tid
            while gi < ngroups:
                var t0 = gi * group
                var cnt = min(group, tiles - t0)
                if not pending:
                    _dma_start(tid, buf, w.unsafe_offset(t0 * tb), cnt * tb)
                _ = _dma_wait()
                var gn = gi + nth
                if gn < ngroups:
                    var tn = gn * group
                    var cn = min(group, tiles - tn)
                    _dma_start(tid, buf ^ 1, w.unsafe_offset(tn * tb), cn * tb)
                var base = _dma_buf(tid, buf)
                for j in range(cnt):
                    var out = gemv_tile[Fmt, npass](act, base.unsafe_offset(j * tb), t0 + j, n, k)
                    y.unsafe_store[width=32, alignment=128]((t0 + j) * 32, out)
                buf ^= 1
                pending = True
                gi += nth
        else:
            for t in range(tid, tiles, nth):
                comptime if PREFETCH:
                    # keep the tile PF_AHEAD iterations ahead of the one being computed in flight
                    var tf = t + nth * (PF_AHEAD_LONG if tiles >= 1024 else PF_AHEAD)
                    if tf < tiles:
                        var np_ = w.unsafe_offset(tf * tb)
                        var off = 0
                        while off < tb:
                            _l2fetch(np_.unsafe_offset(off), min(tb - off, 65280))
                            off += 65280
                var out = gemv_tile[Fmt, npass](act, w.unsafe_offset(t * tb), t, n, k)
                y.unsafe_store[width=32, alignment=128](t * 32, out)



@inline(.always)
def gemv_batch[Fmt: WeightFormat, npass: Int](
    y: Pointer[Float32, MutUntrackedOrigin],
    ldy: Int,
    act: Pointer[UInt8, ImmUntrackedOrigin],
    lda: Int,
    w: Pointer[UInt8, ImmUntrackedOrigin],
    m: Int,
    k: Int,
    n: Int,
    kind_bits: Int,
    reps: Int,
):
    """m-row GEMV: one DDR weight pass serves m activation rows.

    The tile arithmetic is gemv_tile unchanged. The difference from gemv is
    that a tile group staged in VTCM is consumed by every row before the next
    group is fetched, so the DDR bytes per token drop by m and the extra work
    is the rows' dot products, which the HVX ALU has headroom for."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var group = (reps >> 24) & 0xFF
    var reps_n = reps & 0xFFFF
    var tiles = (n + 31) // 32
    var tb = (k // Fmt.BLOCK_ELEMS) * Fmt.BLOCK_BYTES
    device_assert(m > 0 and k > 0 and n > 0, "gemv_batch: empty shape")
    device_assert(k % 128 == 0, "gemv_batch: k must be a positive multiple of 128")
    device_assert(n % 32 == 0, "gemv_batch: n must be a multiple of 32")
    device_assert(ldy % 32 == 0 and ldy >= n, "gemv_batch: output stride must be tile aligned")
    device_assert(lda % 128 == 0, "gemv_batch: activation stride must be 128-byte aligned")
    device_assert(tb > 0, "gemv_batch: unsupported weight format")
    if reps_n < 1:
        reps_n = 1
    if group < 1:
        group = 1
    var maxg = DMA_SLOT // tb
    if group > maxg:
        group = maxg
    var ngroups = (tiles + group - 1) // group
    var dma = (kind_bits & 16) != 0
    for _ in range(reps_n):
        if not dma:
            for t in range(tid, tiles, HVX_WORKERS):
                for r in range(m):
                    var out = gemv_tile[Fmt, npass](act.unsafe_offset(r * lda), w.unsafe_offset(t * tb), t, n, k)
                    y.unsafe_store[width=32, alignment=128](r * ldy + t * 32, out)
            continue
        var buf = 0
        var pending = False
        var gi = tid
        while gi < ngroups:
            var t0 = gi * group
            var cnt = min(group, tiles - t0)
            if not pending:
                _dma_start(tid, buf, w.unsafe_offset(t0 * tb), cnt * tb)
            _ = _dma_wait()
            var gn = gi + HVX_WORKERS
            if gn < ngroups:
                var tn = gn * group
                var cn = min(group, tiles - tn)
                _dma_start(tid, buf ^ 1, w.unsafe_offset(tn * tb), cn * tb)
            var base = _dma_buf(tid, buf)
            for j in range(cnt):
                var tile = t0 + j
                var tp = base.unsafe_offset(j * tb)
                for r in range(m):
                    var out = gemv_tile[Fmt, npass](act.unsafe_offset(r * lda), tp, tile, n, k)
                    y.unsafe_store[width=32, alignment=128](r * ldy + tile * 32, out)
            pending = True
            buf ^= 1
            gi += HVX_WORKERS


@inline(.always)
def maxmo_gemv_batch[npass: Int](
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
):
    """Resolve the runtime kind once, then run the compile-time-format batch loop."""
    if (kind & 7) == KIND_Q4_1:
        gemv_batch[Q4_1, npass](y, ldy, act, lda, w, m, k, n, kind, reps)
    elif (kind & 7) == KIND_Q8_0:
        gemv_batch[Q8_0, npass](y, ldy, act, lda, w, m, k, n, kind, reps)
    elif (kind & 7) == KIND_Q5_K:
        gemv_batch[Q5_K, npass](y, ldy, act, lda, w, m, k, n, kind, reps)
    elif (kind & 7) == KIND_Q6_K:
        gemv_batch[Q6_K, npass](y, ldy, act, lda, w, m, k, n, kind, reps)
    elif (kind & 7) == KIND_Q6C:
        gemv_batch[Q6C, npass](y, ldy, act, lda, w, m, k, n, kind, reps)
    else:
        gemv_batch[Q4_0, npass](y, ldy, act, lda, w, m, k, n, kind, reps)


@inline(.always)
def _gemv_legacy_kind[npass: Int](
    y: Pointer[Float32, MutUntrackedOrigin],
    act: Pointer[UInt8, ImmUntrackedOrigin],
    w: Pointer[UInt8, ImmUntrackedOrigin],
    k: Int,
    n: Int,
    kind: Int,
    reps: Int,
):
    """Resolve the OP_GEMV runtime kind once, then run the compile-time-format loop."""
    if (kind & 7) == KIND_Q4_1:
        gemv[Q4_1, npass](y, act, w, k, n, kind, reps)
    elif (kind & 7) == KIND_Q8_0:
        gemv[Q8_0, npass](y, act, w, k, n, kind, reps)
    elif (kind & 7) == KIND_Q5_K:
        gemv[Q5_K, npass](y, act, w, k, n, kind, reps)
    elif (kind & 7) == KIND_Q6_K:
        gemv[Q6_K, npass](y, act, w, k, n, kind, reps)
    elif (kind & 7) == KIND_Q6C:
        gemv[Q6C, npass](y, act, w, k, n, kind, reps)
    else:
        gemv[Q4_0, npass](y, act, w, k, n, kind, reps)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_gemv_i8(
    y: Pointer[Float32, MutUntrackedOrigin],
    act: Pointer[UInt8, ImmUntrackedOrigin],
    w: Pointer[UInt8, ImmUntrackedOrigin],
    k: Int,
    n: Int,
    kind_: Int,
    reps: Int,
) abi("C"):
    """Test/benchmark entry (OP_GEMV): y[ceil(n/32)*32] = W[n,k] @ x for a runtime kind.

    Production decode never calls this: every projection instantiates ``gemv[Fmt, npass]`` with the format
    from the generated spec. Kept because the runtime op measures one kernel by symbol.
    """
    if (kind_ & 8) != 0:
        _gemv_legacy_kind[2](y, act, w, k, n, kind_, reps)
    else:
        _gemv_legacy_kind[1](y, act, w, k, n, kind_, reps)



@inline(.always)
def gemv_add[Fmt: WeightFormat](
    y: Pointer[Float32, MutUntrackedOrigin],
    act: Pointer[UInt8, ImmUntrackedOrigin],
    w: Pointer[UInt8, ImmUntrackedOrigin],
    x: Pointer[Float32, MutUntrackedOrigin],
    k: Int,
    n: Int,
    kind_bits: Int,
    reps: Int,
):
    """Compile-time-format GEMV with the residual add fused into each output tile."""
    var tid = Int(npu_thread_idx())
    var nth = (reps >> 16) & 0xFF   # benchmarking: reps = repeat | (threads << 16); 0 = all workers
    var group = (reps >> 24) & 0xFF # tiles per DMA descriptor: one large contiguous copy instead of per-tile starts
    var reps_n = reps & 0xFFFF
    if nth == 0:
        nth = HVX_WORKERS
    if tid >= nth:
        return
    var tiles = (n + 31) // 32
    var dma = (kind_bits & 16) != 0
    var tb = (k // Fmt.BLOCK_ELEMS) * Fmt.BLOCK_BYTES
    device_assert(k > 0 and k % 128 == 0, "gemv: k must be a positive multiple of 128")
    device_assert(n > 0, "gemv: n must be positive")
    device_assert(tb > 0, "gemv: unsupported weight format")
    device_assert(reps_n >= 1, "gemv: reps must be positive")
    if group < 1:
        group = 1
    var maxg = DMA_SLOT // tb
    if maxg < 1:
        # A tile larger than a DMA slot is read directly from DDR; never let `group` become zero.
        dma = False
        maxg = 1
    if group > maxg:
        group = maxg
    for _ in range(reps_n):
        if dma:
            # Each worker owns whole contiguous groups of `group` tiles. One DMA descriptor
            # copies the whole group into VTCM, so the fixed per-descriptor cost is amortized.
            var ngroups = (tiles + group - 1) // group
            var buf = 0
            var pending = (kind_bits & 32) != 0   # bit 5: the caller already started this worker's first group in slot 0
            var gi = tid
            while gi < ngroups:
                var t0 = gi * group
                var cnt = min(group, tiles - t0)
                if not pending:
                    _dma_start(tid, buf, w.unsafe_offset(t0 * tb), cnt * tb)
                _ = _dma_wait()
                var gn = gi + nth
                if gn < ngroups:
                    var tn = gn * group
                    var cn = min(group, tiles - tn)
                    _dma_start(tid, buf ^ 1, w.unsafe_offset(tn * tb), cn * tb)
                var base = _dma_buf(tid, buf)
                for j in range(cnt):
                    var out = gemv_tile[Fmt, 1](act, base.unsafe_offset(j * tb), t0 + j, n, k)
                    y.unsafe_store[width=32, alignment=128]((t0 + j) * 32, out)
                    var xv = x.unsafe_load[width=32, alignment=128]((t0 + j) * 32)
                    x.unsafe_store[width=32, alignment=128]((t0 + j) * 32, xv + out)
                buf ^= 1
                pending = True
                gi += nth
        else:
            for t in range(tid, tiles, nth):
                comptime if PREFETCH:
                    # keep the tile PF_AHEAD iterations ahead of the one being computed in flight
                    var tf = t + nth * (PF_AHEAD_LONG if tiles >= 1024 else PF_AHEAD)
                    if tf < tiles:
                        var np_ = w.unsafe_offset(tf * tb)
                        var off = 0
                        while off < tb:
                            _l2fetch(np_.unsafe_offset(off), min(tb - off, 65280))
                            off += 65280
                var out = gemv_tile[Fmt, 1](act, w.unsafe_offset(t * tb), t, n, k)
                y.unsafe_store[width=32, alignment=128](t * 32, out)
                var xv = x.unsafe_load[width=32, alignment=128](t * 32)
                x.unsafe_store[width=32, alignment=128](t * 32, xv + out)

@inline(.always)
def gemv_two[Fmt: WeightFormat](
    y0: Pointer[Float32, MutUntrackedOrigin],
    y1: Pointer[Float32, MutUntrackedOrigin],
    act: Pointer[UInt8, ImmUntrackedOrigin],
    w0: Pointer[UInt8, ImmUntrackedOrigin],
    w1: Pointer[UInt8, ImmUntrackedOrigin],
    k: Int,
    n0: Int,
    n1: Int,
):
    """Two GEMVs in one compile-time format through one DMA ring."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var nth = HVX_WORKERS
    var nt0 = (n0 + 31) // 32
    var nt1 = (n1 + 31) // 32
    var tb = (k // Fmt.BLOCK_ELEMS) * Fmt.BLOCK_BYTES
    var q0 = 0
    var q1 = 0
    if tid < nt0:
        q0 = (nt0 - tid + nth - 1) // nth
    if tid < nt1:
        q1 = (nt1 - tid + nth - 1) // nth
    var total = q0 + q1
    var buf = 0
    var pending = False
    for s in range(total):
        var gi = tid + s * nth
        var src = w0.unsafe_offset(gi * tb)
        var yp = y0
        var nn = n0
        if s >= q0:
            gi = tid + (s - q0) * nth
            src = w1.unsafe_offset(gi * tb)
            yp = y1
            nn = n1
        if not pending:
            _dma_start(tid, buf, src, tb)
        _ = _dma_wait()
        var sn = s + 1
        if sn < total:
            var gni = tid + sn * nth
            var nsrc = w0.unsafe_offset(gni * tb)
            if sn >= q0:
                gni = tid + (sn - q0) * nth
                nsrc = w1.unsafe_offset(gni * tb)
            _dma_start(tid, buf ^ 1, nsrc, tb)
        var out = gemv_tile[Fmt, 1](act, _dma_buf(tid, buf), gi, nn, k)
        yp.unsafe_store[width=32, alignment=128](gi * 32, out)
        buf ^= 1
        pending = True

@inline(.always)
def gemv_attn[Fmt: WeightFormat](
    y0: Pointer[Float32, MutUntrackedOrigin],
    y1: Pointer[Float32, MutUntrackedOrigin],
    y2: Pointer[Float32, MutUntrackedOrigin],
    y3: Pointer[Float32, MutUntrackedOrigin],
    act: Pointer[UInt8, ImmUntrackedOrigin],
    w: Pointer[UInt8, ImmUntrackedOrigin],
    k: Int,
    n0: Int,
    n1: Int,
    n2: Int,
    n3: Int,
):
    """Four GEMVs over one packed stream in one compile-time format."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var nth = HVX_WORKERS
    var nt0 = (n0 + 31) // 32
    var nt1 = (n1 + 31) // 32
    var nt2 = (n2 + 31) // 32
    var nt3 = (n3 + 31) // 32
    var e0 = nt0
    var e1 = nt0 + nt1
    var e2 = nt0 + nt1 + nt2
    var total = e2 + nt3
    var tb = (k // Fmt.BLOCK_ELEMS) * Fmt.BLOCK_BYTES
    var steps = 0
    if tid < total:
        steps = (total - tid + nth - 1) // nth
    var buf = 0
    var pending = False
    for s in range(steps):
        var gi = tid + s * nth
        if not pending:
            _dma_start(tid, buf, w.unsafe_offset(gi * tb), tb)
        _ = _dma_wait()
        var sn = s + 1
        if sn < steps:
            _dma_start(tid, buf ^ 1, w.unsafe_offset((tid + sn * nth) * tb), tb)
        var yp = y0
        var nn = n0
        var lt = gi
        if gi >= e0:
            if gi >= e1:
                if gi >= e2:
                    yp = y3
                    nn = n3
                    lt = gi - e2
                else:
                    yp = y2
                    nn = n2
                    lt = gi - e1
            else:
                yp = y1
                nn = n1
                lt = gi - e0
        var out = gemv_tile[Fmt, 1](act, _dma_buf(tid, buf), lt, nn, k)
        yp.unsafe_store[width=32, alignment=128](lt * 32, out)
        buf ^= 1
        pending = True
