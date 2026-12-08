"""Typed access to externally owned state, after the C runtime validates it.

Origins here are deliberately untracked: C owns the arena, and DMA/other QuRT
workers are outside Mojo's origin checker. This does not prove lifetime or
race safety. StateSlot carries dtype, extent and table index together; raw
SIMD accesses remain audited unsafe operations after extracting the pointer.
"""

from std.sys import size_of
from prim_assert import device_assert

@fieldwise_init
struct StateSlot[dtype: DType, nbytes: Int, index: Int](TrivialRegisterPassable):
    """Zero-sized descriptor; instances are generated from spec.state."""
    pass


@fieldwise_init
struct StateView(TrivialRegisterPassable):
    var base: Pointer[UInt8, MutUntrackedOrigin]
    var table: Pointer[UInt32, ImmUntrackedOrigin]
    var nbytes: Int

    @inline(.always)
    def get[dtype: DType, nbytes: Int, index: Int](
        self, slot: StateSlot[dtype, nbytes, index]
    ) -> Span[Scalar[dtype], MutUntrackedOrigin]:
        comptime assert 0 < index < 24, "state slot is outside the fixed ABI"
        comptime assert nbytes >= 0 and nbytes % size_of[Scalar[dtype]]() == 0, "invalid state extent"
        _ = slot
        var off = self.table[unsafe_offset=index]
        device_assert(off % 128 == 0, "state: unaligned offset")
        device_assert(UInt64(off) + UInt64(nbytes) <= UInt64(self.nbytes), "state: out of bounds")
        return Span[Scalar[dtype], MutUntrackedOrigin](
            unsafe_ptr=self.base.unsafe_offset(Int(off)).unsafe_bitcast[Scalar[dtype]](),
            length=nbytes // size_of[Scalar[dtype]](),
        )
