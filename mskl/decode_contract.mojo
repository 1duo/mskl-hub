"""Compile-time contract for the generated model and the kernel ABI.

The C runtime validates every command offset/size before a worker starts
(the native FastRPC entry is not carried; the MAX skel shim is
kernels/src/shim/max_runtime.c).  This module carries the *shape* half of that contract
into the Mojo compilation unit: constants that must agree with the packer,
maxmo/layout.py and the generated C header are asserted at build time, so drift fails
the build instead of producing a wrong token.

Keep this module dependency-free except for model_gen; both decode.mojo and the
GEMV modules import it.
"""

from formats import DOWN_FORMATS_OK, T2_BLOCK_BYTES as BLOCK_BYTES, T2_SCALE_BYTES as SCALE_BYTES, T2_SLOT_BYTES as SLOT_BYTES
from std.sys.defines import get_defined_string
from prim_tile import check_tile_formats
from model_gen import (
    ACT_STRIDE,
    CTX,
    EMBED_TILE_BYTES,
    GDN_CH,
    GDN_D,
    GDN_H,
    GDN_KH,
    HIDDEN,
    HVX_WORKERS,
    INTER,
    LAYERS,
    LAYER_COUNT,
    PER_LAYER,
    ROPE_HALF,
    ROPE_TABLE_ELEMS,
    STATE_COUNT,
    T_LAYER0,
    T_PLAN0,
    TABLE_WORDS,
    VOCAB,
    VOCAB_PAD,
    check_spec,
)

comptime ALIGN = 128
comptime ABI_REQUESTED = get_defined_string["MSKL_KERNEL_ABI", "4"]()


def check_contract() -> None:
    """Fail the build if a generated constant violates a kernel assumption."""
    comptime assert ABI_REQUESTED == "4", (
        "MSKL_KERNEL_ABI mismatch: this kernel tree implements ABI 4")
    check_spec()
    check_tile_formats()
    comptime assert HIDDEN > 0 and HIDDEN % 128 == 0, "HIDDEN must be a multiple of 128"
    comptime assert INTER > 0 and INTER % 128 == 0, "INTER must be a multiple of 128"
    comptime assert VOCAB > 0 and VOCAB <= VOCAB_PAD, "VOCAB must fit the padded head"
    comptime assert VOCAB_PAD % 32 == 0, "VOCAB_PAD must be a multiple of 32"
    comptime assert CTX > 0, "CTX must be positive"
    comptime assert LAYERS > 0, "LAYERS must be positive"
    comptime assert LAYER_COUNT == LAYERS, "generated layer plan count drift"
    comptime assert STATE_COUNT == 23, "the fixed state map has 23 slots"
    comptime assert PER_LAYER == 16, "the layer table stride is part of the ABI"
    comptime assert T_LAYER0 == 34, "the layer table starts after the fixed slots"
    comptime assert T_PLAN0 == T_LAYER0 + LAYERS * PER_LAYER, "layer table extent drift"
    comptime assert T_PLAN0 + LAYERS == TABLE_WORDS, "the plan table must end at TABLE_WORDS"
    comptime assert ACT_STRIDE % ALIGN == 0, "the second activation stage must be 128B aligned"
    comptime assert EMBED_TILE_BYTES % ALIGN == 0, "embedding tiles must be 128B aligned"
    comptime assert ROPE_TABLE_ELEMS == 2 * CTX * ROPE_HALF, "RoPE table size drift"
    comptime assert GDN_CH == (2 * GDN_KH + GDN_H) * GDN_D, "GDN channel count drift"
    comptime assert GDN_KH == 0 or GDN_KH % HVX_WORKERS == 0, "GDN_KH must be a multiple of HVX_WORKERS"
    comptime assert GDN_H % GDN_KH == 0, "value heads must be a multiple of the q/k heads"
    comptime assert BLOCK_BYTES == SLOT_BYTES + SCALE_BYTES, "the t2 block geometry drifted from maxmo/formats"
    comptime assert DOWN_FORMATS_OK == 1, (
        "the FFN down projection instantiates q4_0/q4_1 only; add the format to _g_down first")
