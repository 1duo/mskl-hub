"""Fused FFN gate/up GEMV with SiLU and re-quantization of the product for the down projection.

Several schedules of the same computation (single stream, DMA ring, paired tiles, split ring); the generated
tuning (GATEUP_*) selects which one a model uses."""

from qaic_std.target import npu_thread_idx
from std.memory import bitcast
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from model_gen import ACT_STRIDE, HVX_WORKERS
from prim_tile import _q4_0_tile_bytes
from tune import GATEUP_GROUP
from formats import Q4_0
from prim_tile import PF_AHEAD, _q4_contrib_masked, gemv_tile
from prim_dma import DMA_SLOT, _dma_buf, _dma_start, _dma_start2, _dma_start_pairs, _dma_wait
from prim_assert import device_assert
from prim_hvx import F, I32x32, _add_qf, _l2fetch, _qf_to_sf, _sf_to_w, _vec_sigmoid32, _vec_silu, _vec_silu32, _wvec
from prim_quant import _quant_block_act


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_gemv_up_silu_quant(
    act8: Pointer[UInt8, MutUntrackedOrigin],
    gate: Pointer[Float32, ImmUntrackedOrigin],
    xa: Pointer[UInt8, ImmUntrackedOrigin],
    w: Pointer[UInt8, ImmUntrackedOrigin],
    k: Int,
    n: Int,
    two: Int,
) abi("C"):
    """Up projection (q4_0, DMA ring) with the SiLU(gate) * up + activation quantization fused into each 32-row
    tile's epilogue. `gate` is the completed gate GEMV output (a barrier separates the two); writes the same
    codes/scales/sums as maxmo_silu_quant_f32, so the up fp32 vector is never stored and the separate SiLU pass
    and its barrier disappear."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var tiles = (n + 31) // 32
    var tb = _q4_0_tile_bytes(k)
    var codes = act8.unsafe_bitcast[Int8]()
    var asc = act8.unsafe_offset(n).unsafe_bitcast[Float32]()
    var s16 = act8.unsafe_offset(n + 4 * (n // 32)).unsafe_bitcast[Int32]()
    var buf = 0
    var pending = (two & 2) != 0   # bit 1: the caller already started tile `tid` in slot 0
    var t = tid
    while t < tiles:
        if not pending:
            _dma_start(tid, buf, w.unsafe_offset(t * tb), tb)
        _ = _dma_wait()
        if t + HVX_WORKERS < tiles:
            _dma_start(tid, buf ^ 1, w.unsafe_offset((t + HVX_WORKERS) * tb), tb)
        var u = gemv_tile[Q4_0, 1](xa, _dma_buf(tid, buf), t, n, k)
        var g = gate.unsafe_load[width=32, alignment=128](t * 32)
        _silu_quant_store(g, u, codes, asc, s16, t)
        buf ^= 1
        pending = True
        t += HVX_WORKERS


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_silu_quant_f32(
    act: Pointer[UInt8, MutUntrackedOrigin],
    gate: Pointer[Float32, ImmUntrackedOrigin],
    up: Pointer[Float32, ImmUntrackedOrigin],
    n: Int,
    two: Int,
) abi("C"):
    """act = quantize(silu(gate) * up) for the split gate/up pair.

    Reads the two fp32 projection outputs and writes the same activation
    codes/scales/sums that maxmo_gemv_silu_quant_dma produced in one pass. The
    two GEMVs each stream one weight tensor at the single-stream DMA rate,
    which measured ~40 GB/s versus ~26 GB/s for the dual-stream fused kernel."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    for c in range(tid, n // 64, HVX_WORKERS):
        var g = gate.unsafe_load[width=64](c * 64)
        var u = up.unsafe_load[width=64](c * 64)
        var v = _vec_silu(g) * u
        _quant_block_act(act, v.slice[32, offset=0](), 2 * c, n, two, 0)
        _quant_block_act(act, v.slice[32, offset=32](), 2 * c + 1, n, two, 0)


@inline(.always)
def _q4_tile_sf(
    w: Pointer[UInt8, ImmUntrackedOrigin],
    act: Pointer[UInt8, ImmUntrackedOrigin],
    nb32: Int,
    tile: Int,
    two: Bool,
) -> SIMD[F, 32]:
    """One 32-row q4_0 tile (both activation stages when `two`) as fp32, same arithmetic as maxmo_gemv_i8."""
    var codes1 = act.unsafe_offset(0).unsafe_bitcast[Int32]()
    var asc1 = act.unsafe_offset(nb32 * 32).unsafe_bitcast[Float32]()
    var s16a = act.unsafe_offset(nb32 * 32 + 4 * nb32).unsafe_bitcast[Int32]()
    var codes2 = act.unsafe_offset(ACT_STRIDE).unsafe_bitcast[Int32]()
    var asc2 = act.unsafe_offset(ACT_STRIDE + nb32 * 32).unsafe_bitcast[Float32]()
    var s16b = act.unsafe_offset(ACT_STRIDE + nb32 * 32 + 4 * nb32).unsafe_bitcast[Int32]()
    var tp = w.unsafe_offset(tile * _q4_0_tile_bytes(nb32 * 32))
    var sp = tp.unsafe_offset(nb32 * 512)
    var total = I32x32(0)
    var total2 = I32x32(0)
    var m_lo = I32x32(0x0F0F0F0F)
    var m_hi = I32x32(-0x0F0F0F0F10)  # 0xF0F0F0F0
    for b in range(nb32):
        var bp = tp.unsafe_offset(b * 512)
        var p0 = _wvec(bp, 0)
        var p1 = _wvec(bp, 128)
        var p2 = _wvec(bp, 256)
        var p3 = _wvec(bp, 384)
        var wsc = bitcast[DType.int32, 32](sp.unsafe_offset(b * 64).unsafe_bitcast[Float16]().unsafe_load[width=32, alignment=64](0).cast[DType.float32]())
        var l0 = p0 & m_lo
        var l1 = p1 & m_lo
        var l2 = p2 & m_lo
        var l3 = p3 & m_lo
        var h0 = p0 & m_hi
        var h1 = p1 & m_hi
        var h2 = p2 & m_hi
        var h3 = p3 & m_hi
        total = _add_qf(total, _q4_contrib_masked(l0, l1, l2, l3, h0, h1, h2, h3, wsc, codes1, asc1, s16a, b))
        if two:
            total2 = _add_qf(total2, _q4_contrib_masked(l0, l1, l2, l3, h0, h1, h2, h3, wsc, codes2, asc2, s16b, b))
    if two:
        total = _add_qf(total, total2)
    return bitcast[DType.float32, 32](_qf_to_sf(total))


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_gemv_silu_quant(
    act8: Pointer[UInt8, MutUntrackedOrigin],
    gate: Pointer[UInt8, ImmUntrackedOrigin],
    up: Pointer[UInt8, ImmUntrackedOrigin],
    xa: Pointer[UInt8, ImmUntrackedOrigin],
    k: Int,
    n: Int,
    two: Int,
) abi("C"):
    """Fused MLP front half: act8 = quantize(silu(Wg@x) * (Wu@x)) without materializing gate/up or the fp32 act.
    Both weights are q4_0 tiles; `two` selects the two-stage activation. Writes codes[n], scale f32[n/32] and
    sum16 i32[n/16] exactly as maxmo_quant_act would after maxmo_silu_mul_f32 (bit-identical result)."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var nb32 = k // 32
    var tiles = (n + 31) // 32
    var codes = act8.unsafe_bitcast[Int8]()
    var asc = act8.unsafe_offset(n).unsafe_bitcast[Float32]()
    var s16 = act8.unsafe_offset(n + 4 * (n // 32)).unsafe_bitcast[Int32]()
    for t in range(tid, tiles, HVX_WORKERS):
        var tf = t + HVX_WORKERS * PF_AHEAD
        if tf < tiles:
            _l2fetch(gate.unsafe_offset(tf * _q4_0_tile_bytes(k)), _q4_0_tile_bytes(k))
            _l2fetch(up.unsafe_offset(tf * _q4_0_tile_bytes(k)), _q4_0_tile_bytes(k))
        var g = _q4_tile_sf(gate, xa, nb32, t, two != 0)
        var u = _q4_tile_sf(up, xa, nb32, t, two != 0)
        var v = g * _vec_sigmoid32(g) * u
        var amax = abs(v).reduce_max()
        var inv = Float32(0)
        if amax > 0:
            inv = 127.0 / amax
        var r = v * SIMD[F, 32](inv)
        var ci = _sf_to_w(r + r.lt(SIMD[F, 32](0)).select(SIMD[F, 32](-0.5), SIMD[F, 32](0.5)))
        codes.unsafe_store(t * 32, ci.cast[DType.int8]())
        asc[unsafe_offset=t] = amax / 127.0
        s16[unsafe_offset=2 * t] = ci.slice[16, offset=0]().reduce_add()
        s16[unsafe_offset=2 * t + 1] = ci.slice[16, offset=16]().reduce_add()


@inline(.always)
def _silu_quant_store(
    g: SIMD[F, 32],
    u: SIMD[F, 32],
    codes: Pointer[Int8, MutUntrackedOrigin],
    asc: Pointer[Float32, MutUntrackedOrigin],
    s16: Pointer[Int32, MutUntrackedOrigin],
    t: Int,
):
    var v = _vec_silu32(g) * u
    var amax = abs(v).reduce_max()
    var inv = Float32(0)
    if amax > 0:
        inv = 127.0 / amax
    var r = v * SIMD[F, 32](inv)
    var ci = _sf_to_w(r + r.lt(SIMD[F, 32](0)).select(SIMD[F, 32](-0.5), SIMD[F, 32](0.5)))
    codes.unsafe_store(t * 32, ci.cast[DType.int8]())
    asc[unsafe_offset=t] = amax / 127.0
    s16[unsafe_offset=2 * t] = ci.slice[16, offset=0]().reduce_add()
    s16[unsafe_offset=2 * t + 1] = ci.slice[16, offset=16]().reduce_add()


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_gemv_silu_quant_dma(
    act8: Pointer[UInt8, MutUntrackedOrigin],
    gate: Pointer[UInt8, ImmUntrackedOrigin],
    up: Pointer[UInt8, ImmUntrackedOrigin],
    xa: Pointer[UInt8, ImmUntrackedOrigin],
    k: Int,
    n: Int,
    two: Int,
) abi("C"):
    """DMA-streamed MLP front half. Gate and up tiles are fetched as groups of
    contiguous tiles through the dummy-tail dmlink ring; the next group is in
    flight while the current group is consumed."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var nb32 = k // 32
    var tiles = (n + 31) // 32
    var tb = _q4_0_tile_bytes(k)
    var codes = act8.unsafe_bitcast[Int8]()
    var asc = act8.unsafe_offset(n).unsafe_bitcast[Float32]()
    var s16 = act8.unsafe_offset(n + 4 * (n // 32)).unsafe_bitcast[Int32]()
    var group = GATEUP_GROUP
    var maxg = DMA_SLOT // tb
    if maxg < 1:
        device_assert(False, "gemv gate/up: tile exceeds the DMA slot")
        return
    if group > maxg:
        group = maxg
    if group < 1:
        group = 1
    var ngroups = (tiles + group - 1) // group
    var buf = 0
    var pending = False
    var gi = tid
    while gi < ngroups:
        var t0 = gi * group
        var cnt = min(group, tiles - t0)
        if not pending:
            _dma_start2(tid, buf, buf + 1, gate.unsafe_offset(t0 * tb), up.unsafe_offset(t0 * tb), cnt * tb)
        _ = _dma_wait()
        var gn = gi + HVX_WORKERS
        if gn < ngroups:
            var tn = gn * group
            var cn = min(group, tiles - tn)
            _dma_start2(tid, buf ^ 2, (buf ^ 2) + 1, gate.unsafe_offset(tn * tb), up.unsafe_offset(tn * tb), cn * tb)
        var gp = _dma_buf(tid, buf)
        var upp = _dma_buf(tid, buf + 1)
        for j in range(cnt):
            var t = t0 + j
            var g = _q4_tile_sf(gp.unsafe_offset(j * tb), xa, nb32, 0, two != 0)
            var u = _q4_tile_sf(upp.unsafe_offset(j * tb), xa, nb32, 0, two != 0)
            _silu_quant_store(g, u, codes, asc, s16, t)
        buf ^= 2
        pending = True
        gi += HVX_WORKERS


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_gemv_silu_quant_pair(
    act8: Pointer[UInt8, MutUntrackedOrigin],
    w: Pointer[UInt8, ImmUntrackedOrigin],
    xa: Pointer[UInt8, ImmUntrackedOrigin],
    k: Int,
    n: Int,
    two: Int,
) abi("C"):
    """Gate/up tile pairs packed adjacently.

    Pair t is [gate tile t][up tile t], so one DMA descriptor streams a group of
    whole pairs. This removes the second concurrent stream that limited the
    dual-pointer fused kernel to ~26 GB/s."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var nb32 = k // 32
    var tiles = (n + 31) // 32
    var tb = _q4_0_tile_bytes(k)
    var pair = 2 * tb
    var codes = act8.unsafe_bitcast[Int8]()
    var asc = act8.unsafe_offset(n).unsafe_bitcast[Float32]()
    var s16 = act8.unsafe_offset(n + 4 * (n // 32)).unsafe_bitcast[Int32]()
    var group = 4
    var maxg = DMA_SLOT // pair
    if maxg < 1:
        device_assert(False, "gemv gate/up: paired tile exceeds the DMA slot")
        return
    if group > maxg:
        group = maxg
    if group < 1:
        group = 1
    var ngroups = (tiles + group - 1) // group
    var buf = 0
    var pending = False
    var gi = tid
    while gi < ngroups:
        var t0 = gi * group
        var cnt = min(group, tiles - t0)
        if not pending:
            _dma_start(tid, buf, w.unsafe_offset(t0 * pair), cnt * pair)
        _ = _dma_wait()
        var gn = gi + HVX_WORKERS
        if gn < ngroups:
            var tn = gn * group
            var cn = min(group, tiles - tn)
            _dma_start(tid, buf ^ 1, w.unsafe_offset(tn * pair), cn * pair)
        var base = _dma_buf(tid, buf)
        for j in range(cnt):
            var t = t0 + j
            var gp = base.unsafe_offset(j * pair)
            var g = _q4_tile_sf(gp, xa, nb32, 0, two != 0)
            var u = _q4_tile_sf(gp.unsafe_offset(tb), xa, nb32, 0, two != 0)
            _silu_quant_store(g, u, codes, asc, s16, t)
        buf ^= 1
        pending = True
        gi += HVX_WORKERS


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_gemv_silu_quant_dma2(
    act8: Pointer[UInt8, MutUntrackedOrigin],
    gate: Pointer[UInt8, ImmUntrackedOrigin],
    up: Pointer[UInt8, ImmUntrackedOrigin],
    xa: Pointer[UInt8, ImmUntrackedOrigin],
    k: Int,
    n: Int,
    two: Int,
) abi("C"):
    """Grouped-DMA MLP front half: one 4-descriptor chain fetches two
    gate/up tile pairs, and the next two-pair group is in flight while the
    current group is consumed."""
    var tid = Int(npu_thread_idx())
    if tid >= HVX_WORKERS:
        return
    var nb32 = k // 32
    var tiles = (n + 31) // 32
    var tb = _q4_0_tile_bytes(k)
    var codes = act8.unsafe_bitcast[Int8]()
    var asc = act8.unsafe_offset(n).unsafe_bitcast[Float32]()
    var s16 = act8.unsafe_offset(n + 4 * (n // 32)).unsafe_bitcast[Int32]()
    var step = HVX_WORKERS * 2
    var cur = 0
    var pending = False
    for t in range(tid, tiles, step):
        var t2 = t + HVX_WORKERS
        var pairs = 2 if t2 < tiles else 1
        if not pending:
            var g1p = gate.unsafe_offset(t2 * tb) if pairs == 2 else gate
            var u1p = up.unsafe_offset(t2 * tb) if pairs == 2 else up
            _dma_start_pairs(tid, cur, gate.unsafe_offset(t * tb), up.unsafe_offset(t * tb), g1p, u1p, pairs, tb)
        _ = _dma_wait()
        var nt = t + step
        var nt2 = nt + HVX_WORKERS
        var npairs = 2 if nt2 < tiles else (1 if nt < tiles else 0)
        if npairs > 0:
            var g1p = gate.unsafe_offset(nt2 * tb) if npairs == 2 else gate
            var u1p = up.unsafe_offset(nt2 * tb) if npairs == 2 else up
            _dma_start_pairs(tid, 4 - cur, gate.unsafe_offset(nt * tb), up.unsafe_offset(nt * tb), g1p, u1p, npairs, tb)
        var g0 = _q4_tile_sf(_dma_buf(tid, cur), xa, nb32, 0, two != 0)
        var u0 = _q4_tile_sf(_dma_buf(tid, cur + 1), xa, nb32, 0, two != 0)
        _silu_quant_store(g0, u0, codes, asc, s16, t)
        if pairs == 2:
            var g1 = _q4_tile_sf(_dma_buf(tid, cur + 2), xa, nb32, 0, two != 0)
            var u1 = _q4_tile_sf(_dma_buf(tid, cur + 3), xa, nb32, 0, two != 0)
            _silu_quant_store(g1, u1, codes, asc, s16, t2)
        cur = 4 - cur
        pending = True
