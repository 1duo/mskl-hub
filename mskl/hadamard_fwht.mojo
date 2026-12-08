"""Normalized Sylvester Walsh-Hadamard on the activation stream (blockwise).

Matches ``maxmo/model/fwht.py`` and the fork's graph exactly:

    embedding lookup   h = s * (H z)        (sign after the transform)
    folded projection  h = H (s * x)        (sign before the transform)

Widths are the projection input widths (hidden, inter); the block size comes from
``prism.hadamard.block_size`` (512 for the 2B, 4096 for the 9B) and the sign
vector from ``prism.hadamard.sign_*``.  Both are compile-time constants, so this
module instantiates only the shapes the generated model selects.
"""

from qaic_std.target import npu_thread_idx
from std.ffi import external_call
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from model_gen import HADAMARD_BLOCK, HVX_WORKERS
from prim_hvx import _l2fetch_range, _sf_to_w


comptime F = DType.float32


comptime V = 64


comptime LANES = 32                          # one HVX vector of fp32


# The transform is a fixed four-chunk butterfly (H_block = H4 (x) H_chunk), run by the first four workers whatever
# the team size: a v81 team of eight leaves four idle for this short step, and the result is bit-identical to v73's.
comptime FWHT_WORKERS = 4
comptime CHUNK = HADAMARD_BLOCK // FWHT_WORKERS   # elements each transform worker handles on its own


comptime ROWS = CHUNK // LANES               # vectors per chunk


@inline(.always)
def _row_wht(v: SIMD[F, LANES]) -> SIMD[F, LANES]:
    """Natural-order WHT of one vector: log2(LANES) constant-geometry passes, y = interleave(a + c, a - c)
    with a/c the low/high halves.  Needs no cross-vector data, so every row is independent."""
    var y = v
    comptime for _ in range(5):
        var a = y.slice[LANES // 2, offset=0]()
        var c = y.slice[LANES // 2, offset=LANES // 2]()
        y = (a + c).interleave(a - c)
    return y


@inline(.always)
def _fwht_block_row(
    base: Pointer[Float32, MutUntrackedOrigin],
    signs: Pointer[Float32, ImmUntrackedOrigin],
    sign_first: Int,
    inv_sqrt_block: Float32,
):
    """One HADAMARD_BLOCK-wide block of one row, in place: the same four-chunk butterfly as the parallel
    single-row kernel, with its four stage-A chunks and its stage-B slice run one after another."""
    for c in range(FWHT_WORKERS):
        var xb = base.unsafe_offset(c * CHUNK)
        var sg = signs.unsafe_offset(c * CHUNK)
        for r in range(ROWS):
            var v = xb.unsafe_load[width=LANES, alignment=128](r * LANES)
            if sign_first != 0:
                v = v * sg.unsafe_load[width=LANES, alignment=128](r * LANES)
            xb.unsafe_store[alignment=128](r * LANES, _row_wht(v))
        var stride = 1
        while stride < ROWS:
            var i = 0
            while i < ROWS:
                for j in range(stride):
                    var p = xb.unsafe_offset((i + j) * LANES)
                    var q = xb.unsafe_offset((i + j + stride) * LANES)
                    var lo = p.unsafe_load[width=LANES, alignment=128](0)
                    var hi = q.unsafe_load[width=LANES, alignment=128](0)
                    p.unsafe_store[alignment=128](0, lo + hi)
                    q.unsafe_store[alignment=128](0, lo - hi)
                i += 2 * stride
            stride *= 2
    var inv = SIMD[F, LANES](inv_sqrt_block)
    for e in range(0, CHUNK, LANES):
        var v0 = base.unsafe_load[width=LANES, alignment=128](e)
        var v1 = base.unsafe_load[width=LANES, alignment=128](e + CHUNK)
        var v2 = base.unsafe_load[width=LANES, alignment=128](e + 2 * CHUNK)
        var v3 = base.unsafe_load[width=LANES, alignment=128](e + 3 * CHUNK)
        var s0 = v0 + v1
        var d0 = v0 - v1
        var s1 = v2 + v3
        var d1 = v2 - v3
        var o0 = (s0 + s1) * inv
        var o1 = (d0 + d1) * inv
        var o2 = (s0 - s1) * inv
        var o3 = (d0 - d1) * inv
        if sign_first == 0:
            o0 = o0 * signs.unsafe_load[width=LANES, alignment=128](e)
            o1 = o1 * signs.unsafe_load[width=LANES, alignment=128](e + CHUNK)
            o2 = o2 * signs.unsafe_load[width=LANES, alignment=128](e + 2 * CHUNK)
            o3 = o3 * signs.unsafe_load[width=LANES, alignment=128](e + 3 * CHUNK)
        base.unsafe_store[alignment=128](e, o0)
        base.unsafe_store[alignment=128](e + CHUNK, o1)
        base.unsafe_store[alignment=128](e + 2 * CHUNK, o2)
        base.unsafe_store[alignment=128](e + 3 * CHUNK, o3)


@inline(.always)
def _wht4(a: SIMD[F, LANES], b: SIMD[F, LANES], c: SIMD[F, LANES],
          d: SIMD[F, LANES]) -> Tuple[SIMD[F, LANES], SIMD[F, LANES], SIMD[F, LANES], SIMD[F, LANES]]:
    """Four independent 32-point WHTs, written as one interleaved chain so the scheduler can overlap their
    dependency stalls (the transform is latency-bound, not issue-bound)."""
    var y0 = a
    var y1 = b
    var y2 = c
    var y3 = d
    comptime for _ in range(5):
        var a0 = y0.slice[16, offset=0]()
        var c0 = y0.slice[16, offset=16]()
        var a1 = y1.slice[16, offset=0]()
        var c1 = y1.slice[16, offset=16]()
        var a2 = y2.slice[16, offset=0]()
        var c2 = y2.slice[16, offset=16]()
        var a3 = y3.slice[16, offset=0]()
        var c3 = y3.slice[16, offset=16]()
        y0 = (a0 + c0).interleave(a0 - c0)
        y1 = (a1 + c1).interleave(a1 - c1)
        y2 = (a2 + c2).interleave(a2 - c2)
        y3 = (a3 + c3).interleave(a3 - c3)
    return (y0, y1, y2, y3)


@inline(.always)
def _fwht_block_row4(b0: Pointer[Float32, MutUntrackedOrigin], b1: Pointer[Float32, MutUntrackedOrigin],
                     b2: Pointer[Float32, MutUntrackedOrigin], b3: Pointer[Float32, MutUntrackedOrigin],
                     signs: Pointer[Float32, ImmUntrackedOrigin], sign_first: Int, inv_sqrt_block: Float32):
    """HADAMARD_BLOCK-wide block of four rows, four independent chains through every stage.

    A single row is a serial dependency chain (~9 cycles per vector op) and leaves the HVX pipeline half
    idle; four rows in flight fill it.  This is the same arithmetic as `_fwht_block_row`, which stays for
    the 1-3 row tail.
    """
    for c in range(FWHT_WORKERS):
        var sg = signs.unsafe_offset(c * CHUNK)
        var p0 = b0.unsafe_offset(c * CHUNK)
        var p1 = b1.unsafe_offset(c * CHUNK)
        var p2 = b2.unsafe_offset(c * CHUNK)
        var p3 = b3.unsafe_offset(c * CHUNK)
        for r in range(ROWS):
            var v0 = p0.unsafe_load[width=LANES, alignment=128](r * LANES)
            var v1 = p1.unsafe_load[width=LANES, alignment=128](r * LANES)
            var v2 = p2.unsafe_load[width=LANES, alignment=128](r * LANES)
            var v3 = p3.unsafe_load[width=LANES, alignment=128](r * LANES)
            if sign_first != 0:
                var s = sg.unsafe_load[width=LANES, alignment=128](r * LANES)
                v0 = v0 * s
                v1 = v1 * s
                v2 = v2 * s
                v3 = v3 * s
            var w = _wht4(v0, v1, v2, v3)
            p0.unsafe_store[alignment=128](r * LANES, w[0])
            p1.unsafe_store[alignment=128](r * LANES, w[1])
            p2.unsafe_store[alignment=128](r * LANES, w[2])
            p3.unsafe_store[alignment=128](r * LANES, w[3])
        var stride = 1
        while stride < ROWS:
            var i = 0
            while i < ROWS:
                for j in range(stride):
                    var q0 = p0.unsafe_offset((i + j) * LANES)
                    var q1 = p1.unsafe_offset((i + j) * LANES)
                    var q2 = p2.unsafe_offset((i + j) * LANES)
                    var q3 = p3.unsafe_offset((i + j) * LANES)
                    var t0 = p0.unsafe_offset((i + j + stride) * LANES)
                    var t1 = p1.unsafe_offset((i + j + stride) * LANES)
                    var t2 = p2.unsafe_offset((i + j + stride) * LANES)
                    var t3 = p3.unsafe_offset((i + j + stride) * LANES)
                    var lo0 = q0.unsafe_load[width=LANES, alignment=128](0)
                    var lo1 = q1.unsafe_load[width=LANES, alignment=128](0)
                    var lo2 = q2.unsafe_load[width=LANES, alignment=128](0)
                    var lo3 = q3.unsafe_load[width=LANES, alignment=128](0)
                    var hi0 = t0.unsafe_load[width=LANES, alignment=128](0)
                    var hi1 = t1.unsafe_load[width=LANES, alignment=128](0)
                    var hi2 = t2.unsafe_load[width=LANES, alignment=128](0)
                    var hi3 = t3.unsafe_load[width=LANES, alignment=128](0)
                    q0.unsafe_store[alignment=128](0, lo0 + hi0)
                    q1.unsafe_store[alignment=128](0, lo1 + hi1)
                    q2.unsafe_store[alignment=128](0, lo2 + hi2)
                    q3.unsafe_store[alignment=128](0, lo3 + hi3)
                    t0.unsafe_store[alignment=128](0, lo0 - hi0)
                    t1.unsafe_store[alignment=128](0, lo1 - hi1)
                    t2.unsafe_store[alignment=128](0, lo2 - hi2)
                    t3.unsafe_store[alignment=128](0, lo3 - hi3)
                i += 2 * stride
            stride *= 2
    var inv = SIMD[F, LANES](inv_sqrt_block)
    for e in range(0, CHUNK, LANES):
        var v0 = b0.unsafe_load[width=LANES, alignment=128](e)
        var v1 = b0.unsafe_load[width=LANES, alignment=128](e + CHUNK)
        var v2 = b0.unsafe_load[width=LANES, alignment=128](e + 2 * CHUNK)
        var v3 = b0.unsafe_load[width=LANES, alignment=128](e + 3 * CHUNK)
        var u0 = b1.unsafe_load[width=LANES, alignment=128](e)
        var u1 = b1.unsafe_load[width=LANES, alignment=128](e + CHUNK)
        var u2 = b1.unsafe_load[width=LANES, alignment=128](e + 2 * CHUNK)
        var u3 = b1.unsafe_load[width=LANES, alignment=128](e + 3 * CHUNK)
        var x0 = b2.unsafe_load[width=LANES, alignment=128](e)
        var x1 = b2.unsafe_load[width=LANES, alignment=128](e + CHUNK)
        var x2 = b2.unsafe_load[width=LANES, alignment=128](e + 2 * CHUNK)
        var x3 = b2.unsafe_load[width=LANES, alignment=128](e + 3 * CHUNK)
        var y0 = b3.unsafe_load[width=LANES, alignment=128](e)
        var y1 = b3.unsafe_load[width=LANES, alignment=128](e + CHUNK)
        var y2 = b3.unsafe_load[width=LANES, alignment=128](e + 2 * CHUNK)
        var y3 = b3.unsafe_load[width=LANES, alignment=128](e + 3 * CHUNK)
        var o = _h4(v0, v1, v2, v3, inv)
        var p = _h4(u0, u1, u2, u3, inv)
        var q = _h4(x0, x1, x2, x3, inv)
        var r_ = _h4(y0, y1, y2, y3, inv)
        if sign_first == 0:
            var s0 = signs.unsafe_load[width=LANES, alignment=128](e)
            var s1 = signs.unsafe_load[width=LANES, alignment=128](e + CHUNK)
            var s2 = signs.unsafe_load[width=LANES, alignment=128](e + 2 * CHUNK)
            var s3 = signs.unsafe_load[width=LANES, alignment=128](e + 3 * CHUNK)
            o = (o[0] * s0, o[1] * s1, o[2] * s2, o[3] * s3)
            p = (p[0] * s0, p[1] * s1, p[2] * s2, p[3] * s3)
            q = (q[0] * s0, q[1] * s1, q[2] * s2, q[3] * s3)
            r_ = (r_[0] * s0, r_[1] * s1, r_[2] * s2, r_[3] * s3)
        b0.unsafe_store[alignment=128](e, o[0])
        b0.unsafe_store[alignment=128](e + CHUNK, o[1])
        b0.unsafe_store[alignment=128](e + 2 * CHUNK, o[2])
        b0.unsafe_store[alignment=128](e + 3 * CHUNK, o[3])
        b1.unsafe_store[alignment=128](e, p[0])
        b1.unsafe_store[alignment=128](e + CHUNK, p[1])
        b1.unsafe_store[alignment=128](e + 2 * CHUNK, p[2])
        b1.unsafe_store[alignment=128](e + 3 * CHUNK, p[3])
        b2.unsafe_store[alignment=128](e, q[0])
        b2.unsafe_store[alignment=128](e + CHUNK, q[1])
        b2.unsafe_store[alignment=128](e + 2 * CHUNK, q[2])
        b2.unsafe_store[alignment=128](e + 3 * CHUNK, q[3])
        b3.unsafe_store[alignment=128](e, r_[0])
        b3.unsafe_store[alignment=128](e + CHUNK, r_[1])
        b3.unsafe_store[alignment=128](e + 2 * CHUNK, r_[2])
        b3.unsafe_store[alignment=128](e + 3 * CHUNK, r_[3])


@inline(.always)
def _h4(v0: SIMD[F, LANES], v1: SIMD[F, LANES], v2: SIMD[F, LANES], v3: SIMD[F, LANES],
        inv: SIMD[F, LANES]) -> Tuple[SIMD[F, LANES], SIMD[F, LANES], SIMD[F, LANES], SIMD[F, LANES]]:
    """The radix-4 stage across the four chunks: H4 rows 0..3, scaled."""
    var s0 = v0 + v1
    var d0 = v0 - v1
    var s1 = v2 + v3
    var d1 = v2 - v3
    return ((s0 + s1) * inv, (d0 + d1) * inv, (s0 - s1) * inv, (d0 - d1) * inv)


@inline(.always)
def _stage_a(base: Pointer[Float32, MutUntrackedOrigin], sg: Pointer[Float32, ImmUntrackedOrigin],
             sign_first: Int):
    """Stage A of H_block on one chunk: sign fold, in-vector WHT, vector passes.

    One worker owns the chunk, so this stage needs no communication. Shared by
    the single-row kernel (four workers, one chunk each) and the batched
    rotation (one worker, all four chunks), so the arithmetic has one home.
    """
    for r in range(ROWS):
        var v = base.unsafe_load[width=LANES, alignment=128](r * LANES)
        if sign_first != 0:
            v = v * sg.unsafe_load[width=LANES, alignment=128](r * LANES)
        base.unsafe_store[alignment=128](r * LANES, _row_wht(v))
    var stride = 1
    while stride < ROWS:
        var i = 0
        while i < ROWS:
            for j in range(stride):
                var p = base.unsafe_offset((i + j) * LANES)
                var q = base.unsafe_offset((i + j + stride) * LANES)
                var lo = p.unsafe_load[width=LANES, alignment=128](0)
                var hi = q.unsafe_load[width=LANES, alignment=128](0)
                p.unsafe_store[alignment=128](0, lo + hi)
                q.unsafe_store[alignment=128](0, lo - hi)
            i += 2 * stride
        stride *= 2


@inline(.always)
def _stage_b(blk: Pointer[Float32, MutUntrackedOrigin], sgb: Pointer[Float32, ImmUntrackedOrigin],
             lo: Int, hi: Int, inv: SIMD[F, LANES], sign_first: Int):
    """Stage B of H_block: the radix-4 butterfly across the four chunks for
    elements [lo, hi), with the scale and the sign-after multiply folded in."""
    for e in range(lo, hi, LANES):
        var v0 = blk.unsafe_load[width=LANES, alignment=128](e)
        var v1 = blk.unsafe_load[width=LANES, alignment=128](e + CHUNK)
        var v2 = blk.unsafe_load[width=LANES, alignment=128](e + 2 * CHUNK)
        var v3 = blk.unsafe_load[width=LANES, alignment=128](e + 3 * CHUNK)
        var s0 = v0 + v1
        var d0 = v0 - v1
        var s1 = v2 + v3
        var d1 = v2 - v3
        var o0 = (s0 + s1) * inv
        var o1 = (d0 + d1) * inv
        var o2 = (s0 - s1) * inv
        var o3 = (d0 - d1) * inv
        if sign_first == 0:
            o0 = o0 * sgb.unsafe_load[width=LANES, alignment=128](e)
            o1 = o1 * sgb.unsafe_load[width=LANES, alignment=128](e + CHUNK)
            o2 = o2 * sgb.unsafe_load[width=LANES, alignment=128](e + 2 * CHUNK)
            o3 = o3 * sgb.unsafe_load[width=LANES, alignment=128](e + 3 * CHUNK)
        blk.unsafe_store[alignment=128](e, o0)
        blk.unsafe_store[alignment=128](e + CHUNK, o1)
        blk.unsafe_store[alignment=128](e + 2 * CHUNK, o2)
        blk.unsafe_store[alignment=128](e + 3 * CHUNK, o3)


@inline(.always)
def _row_rot(x: Pointer[Float32, MutUntrackedOrigin], signs: Pointer[Float32, ImmUntrackedOrigin],
             width: Int, sign_first: Int, inv_sqrt_block: Float32):
    """In-place R or R^T on one row, the whole row on this worker.

    `maxmo_fwht_sign_f32` splits a row's four chunks over four workers, so it
    needs a barrier between its two stages. Here one worker runs both stages
    back to back over all four chunks and the rows stay independent, which makes
    the batched rotation barrier-free. Both stages are the single-row kernel's.
    """
    comptime assert CHUNK % (4 * LANES) == 0 and (ROWS & (ROWS - 1)) == 0, "chunk must be 4 * 2^k vectors"
    var nblocks = width // HADAMARD_BLOCK
    var b = 0
    while b < nblocks:
        var blk = x.unsafe_offset(b * HADAMARD_BLOCK)
        var sgb = signs.unsafe_offset(b * HADAMARD_BLOCK)
        var c = 0
        while c < FWHT_WORKERS:
            _stage_a(blk.unsafe_offset(c * CHUNK), sgb.unsafe_offset(c * CHUNK), sign_first)
            c += 1
        _stage_b(blk, sgb, 0, CHUNK, SIMD[F, LANES](inv_sqrt_block), sign_first)
        b += 1


def maxmo_fwht_sign_rows_f32(
    x: Pointer[Float32, MutUntrackedOrigin],
    ldx: Int,
    signs: Pointer[Float32, ImmUntrackedOrigin],
    m: Int,
    width: Int,
    sign_first: Int,
    inv_sqrt_block: Float32,
) abi("C"):
    """Rotates `m` rows, one whole row per worker, with no barrier.

    The four-row vector form miscompiles on v73 (a hardware loop whose exit the
    backend emits as `jump .`); see docs/records/2026-11-21-windows-max-launch.md.
    Each worker still owns whole rows here, like that kernel, but the body is
    plain 32-lane vector code, so it compiles. The caller must publish with its
    own barrier.

    Deliberately not `@export`: exporting it makes the KGEN split fail with
    `Can't find kgen.offload.kernelid`, so it stays an in-module device function.
    """
    var tid = Int(npu_thread_idx())
    if tid < FWHT_WORKERS:
        var row_bytes = width * 4
        # Deliberate `while`: a `for r in range(m)` is inlined into the prefill,
        # and the inlined form faults on v73 (the same backend defect). The rows
        # are read before they are written, so keep the next one in L2: without
        # the hint each worker stalls on DDR latency for most of the pass.
        var r = tid
        if r < m:
            _l2fetch_range(x.unsafe_offset(r * ldx).unsafe_bitcast[UInt8](), row_bytes)
        while r < m:
            var nxt = r + FWHT_WORKERS
            if nxt < m:
                _l2fetch_range(x.unsafe_offset(nxt * ldx).unsafe_bitcast[UInt8](), row_bytes)
            _row_rot(x.unsafe_offset(r * ldx), signs, width, sign_first, inv_sqrt_block)
            r = nxt


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_fwht_probe(
    x: Pointer[Float32, MutUntrackedOrigin],
    signs: Pointer[Float32, ImmUntrackedOrigin],
    width: Int,
    sign_first: Int,
    inv_sqrt_block: Float32,
) abi("C"):
    """Keeps maxmo_fwht_sign_f32 in the module.

    Mojo only emits functions reachable from the compiled unit; nothing in the
    ternary decode path calls the transform yet (the weights are consumed folded),
    so without a reference from here the whole fwht module is dropped and its
    symbol never reaches the skel.
    """
    maxmo_fwht_sign_f32(x, signs, width, sign_first, inv_sqrt_block)


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_fwht_sign_f32(
    x: Pointer[Float32, MutUntrackedOrigin],
    signs: Pointer[Float32, ImmUntrackedOrigin],
    width: Int,
    sign_first: Int,
    inv_sqrt_block: Float32,
) abi("C"):
    """In-place R or R^T on `width` floats for one activation row.

    sign_first = 1: h = H (s * x)   -- folded projection inputs (the head included)
    sign_first = 0: h = s * (H x)   -- the Hadamard-latent embedding lookup

    `inv_sqrt_block` is 1/sqrt(block_size); the caller passes it so the kernel has
    no model constant baked in beyond the generated block size.
    """
    comptime assert HVX_WORKERS >= FWHT_WORKERS, "the four-chunk butterfly needs four workers"
    comptime assert CHUNK % (4 * LANES) == 0 and (ROWS & (ROWS - 1)) == 0, "chunk must be 4 * 2^k vectors"
    var tid = Int(npu_thread_idx())
    var nblocks = width // HADAMARD_BLOCK
    # H_block = H4 (x) H_chunk.  Stage A: each worker transforms its own contiguous chunk of every block (sign
    # first, in-vector WHT, then the vector-to-vector passes) with no communication.  Stage B (after one barrier):
    # the remaining radix-4 butterfly across the four chunks, split over the chunk's elements, with the scale and
    # the sign-after multiply folded in.  Every element is touched by one worker per stage.
    if tid < FWHT_WORKERS:
        for b in range(nblocks):
            _stage_a(x.unsafe_offset(b * HADAMARD_BLOCK + tid * CHUNK),
                     signs.unsafe_offset(b * HADAMARD_BLOCK + tid * CHUNK), sign_first)
    external_call["npu_barrier", NoneType]()
    if tid < FWHT_WORKERS:
        var inv = SIMD[F, LANES](inv_sqrt_block)
        for b in range(nblocks):
            _stage_b(x.unsafe_offset(b * HADAMARD_BLOCK), signs.unsafe_offset(b * HADAMARD_BLOCK),
                     tid * (CHUNK // 4), (tid + 1) * (CHUNK // 4), inv, sign_first)


@inline(.always)
def _quant_block(
    act: Pointer[UInt8, MutUntrackedOrigin],
    k: Int,
    blk: Int,
    v: SIMD[F, LANES],
):
    """Quantize one 32-element block into the int8 packet exactly as quant_act.maxmo_quant_act does with perm=1
    and no second stage: scale = amax/127, code = round-half-away(v*127/amax), codes in compact-q6_k word order."""
    var codes = act.unsafe_bitcast[Int8]()
    var asc = act.unsafe_offset(k).unsafe_bitcast[Float32]()
    var s16 = act.unsafe_offset(k + 4 * (k // 32)).unsafe_bitcast[Int32]()
    var amax = abs(v).reduce_max()
    var inv = Float32(0)
    if amax > 0:
        inv = 127.0 / amax
    var r = v * SIMD[F, LANES](inv)
    var ci = _sf_to_w(r + r.lt(SIMD[F, LANES](0)).select(SIMD[F, LANES](-0.5), SIMD[F, LANES](0.5)))
    for s in range(2):
        for g in range(4):
            for j in range(4):
                codes[unsafe_offset=blk * 32 + s * 16 + 4 * g + j] = Int8(ci[s * 16 + 4 * j + g])
    asc[unsafe_offset=blk] = amax / 127.0
    s16[unsafe_offset=2 * blk] = ci.slice[16, offset=0]().reduce_add()
    s16[unsafe_offset=2 * blk + 1] = ci.slice[16, offset=16]().reduce_add()


@export
@__llvm_metadata(`llvm.hexagon_hvx`)
def maxmo_fwht_quant_f32(
    x: Pointer[Float32, MutUntrackedOrigin],
    signs: Pointer[Float32, ImmUntrackedOrigin],
    act: Pointer[UInt8, MutUntrackedOrigin],
    width: Int,
    inv_sqrt_block: Float32,
) abi("C"):
    """H (s * x) in place, then the int8 activation packet of the result, in one call.

    The radix-4 stage produces whole 32-lane vectors, which are exactly the quantizer's blocks, so each worker
    quantizes what it just computed instead of a later pass re-reading x behind another barrier.  The caller still
    needs a barrier before a GEMV reads `act`.  sign_first only (projection inputs); one stage, perm=1."""
    comptime assert HVX_WORKERS >= FWHT_WORKERS, "the four-chunk butterfly needs four workers"
    comptime assert CHUNK % (4 * LANES) == 0 and (ROWS & (ROWS - 1)) == 0, "chunk must be 4 * 2^k vectors"
    var tid = Int(npu_thread_idx())
    var nblocks = width // HADAMARD_BLOCK
    if tid < FWHT_WORKERS:
        for b in range(nblocks):
            var base = x.unsafe_offset(b * HADAMARD_BLOCK + tid * CHUNK)
            var sg = signs.unsafe_offset(b * HADAMARD_BLOCK + tid * CHUNK)
            for r in range(ROWS):
                var v = base.unsafe_load[width=LANES, alignment=128](r * LANES) * sg.unsafe_load[width=LANES, alignment=128](r * LANES)
                base.unsafe_store[alignment=128](r * LANES, _row_wht(v))
            var stride = 1
            while stride < ROWS:
                var i = 0
                while i < ROWS:
                    for j in range(stride):
                        var p = base.unsafe_offset((i + j) * LANES)
                        var q = base.unsafe_offset((i + j + stride) * LANES)
                        var lo = p.unsafe_load[width=LANES, alignment=128](0)
                        var hi = q.unsafe_load[width=LANES, alignment=128](0)
                        p.unsafe_store[alignment=128](0, lo + hi)
                        q.unsafe_store[alignment=128](0, lo - hi)
                    i += 2 * stride
                stride *= 2
    external_call["npu_barrier", NoneType]()
    if tid < FWHT_WORKERS:
        var inv = SIMD[F, LANES](inv_sqrt_block)
        for b in range(nblocks):
            var blk = x.unsafe_offset(b * HADAMARD_BLOCK)
            for e in range(tid * (CHUNK // 4), (tid + 1) * (CHUNK // 4), LANES):
                var v0 = blk.unsafe_load[width=LANES, alignment=128](e)
                var v1 = blk.unsafe_load[width=LANES, alignment=128](e + CHUNK)
                var v2 = blk.unsafe_load[width=LANES, alignment=128](e + 2 * CHUNK)
                var v3 = blk.unsafe_load[width=LANES, alignment=128](e + 3 * CHUNK)
                var s0 = v0 + v1
                var d0 = v0 - v1
                var s1 = v2 + v3
                var d1 = v2 - v3
                var o0 = (s0 + s1) * inv
                var o1 = (d0 + d1) * inv
                var o2 = (s0 - s1) * inv
                var o3 = (d0 - d1) * inv
                var g0 = (b * HADAMARD_BLOCK + e) // 32
                _quant_block(act, width, g0, o0)
                _quant_block(act, width, g0 + CHUNK // 32, o1)
                _quant_block(act, width, g0 + 2 * (CHUNK // 32), o2)
                _quant_block(act, width, g0 + 3 * (CHUNK // 32), o3)
