"""VTCM DMA primitives: the per-worker slot size and the descriptor start/wait calls that every streaming
GEMV and attention kernel uses."""

from std.ffi import external_call
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from model_gen import DMA_SLOT_KIB


# Per-worker DMA slot size. It comes from the derived Build (build.derive) through model_gen.mojo, and the C
# runtime reads the same value from model_gen.h, so the two cannot disagree. 256 KiB slots (5 threads) measured
# neutral on the 0.8B/LFM3 heads, so those keep 160 KiB x 8; Qwen3-4B uses 240 so its K=9728 down tiles fit.
comptime DMA_SLOT = DMA_SLOT_KIB * 1024


@inline(.always)
def _dma_start(tid: Int, buf: Int, src: Pointer[UInt8, ImmUntrackedOrigin], nbytes: Int):
    """Start an asynchronous DDR->VTCM copy into one of the worker's two slots."""
    external_call["maxmo_dma_start", NoneType](
        Int32(tid), Int32(buf), UInt32(Int(src)), Int32(nbytes)
    )


@inline(.always)
def _dma_start2(
    tid: Int,
    b0: Int,
    b1: Int,
    src0: Pointer[UInt8, ImmUntrackedOrigin],
    src1: Pointer[UInt8, ImmUntrackedOrigin],
    nbytes: Int,
):
    """Start one chained DMA for the two gate/up tiles."""
    external_call["maxmo_dma_start2", NoneType](
        Int32(tid), Int32(b0), Int32(b1), UInt32(Int(src0)), UInt32(Int(src1)), Int32(nbytes)
    )


@inline(.always)
def _dma_start_pairs(
    tid: Int,
    base: Int,
    g0: Pointer[UInt8, ImmUntrackedOrigin],
    u0: Pointer[UInt8, ImmUntrackedOrigin],
    g1: Pointer[UInt8, ImmUntrackedOrigin],
    u1: Pointer[UInt8, ImmUntrackedOrigin],
    pairs: Int,
    nbytes: Int,
):
    """Start one DMA chain for one or two gate/up tile pairs."""
    external_call["maxmo_dma_start_pairs", NoneType](
        Int32(tid), Int32(base), UInt32(Int(g0)), UInt32(Int(u0)),
        UInt32(Int(g1)), UInt32(Int(u1)), Int32(pairs), Int32(nbytes)
    )


@inline(.always)
def _dma_to(tid: Int, buf: Int, src: Pointer[UInt8, ImmUntrackedOrigin], dst: Pointer[UInt8, MutUntrackedOrigin],
            nbytes: Int):
    """Start an asynchronous DDR -> VTCM copy to an arbitrary VTCM address (descriptor slot `buf` of `tid`)."""
    external_call["maxmo_dma_to", NoneType](Int32(tid), Int32(buf), UInt32(Int(src)), UInt32(Int(dst)), Int32(nbytes))


@inline(.always)
def _dma_wait() -> UInt32:
    """Block until every DMA issued by this thread is complete."""
    return external_call["maxmo_dma_wait", UInt32]()


@inline(.always)
def _dma_buf(tid: Int, buf: Int) -> Pointer[UInt8, MutUntrackedOrigin]:
    var addr = external_call["maxmo_dma_buf_addr", UInt32](Int32(tid), Int32(buf))
    return Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(addr))
