# MSKL kernel ABI

This is the contract between the shared kernel library and its consumers. It is
versioned independently of the consumers and of the generated model files.

## ABI version

```text
MSKL_KERNEL_ABI = 4
```

A consumer that compiles MSKL must provide the generated modules listed below
with the names and semantics of this contract. `decode_contract.mojo` asserts
the shape half of the contract at compile time. A breaking change to any of
these items bumps `MSKL_KERNEL_ABI` and requires a compatibility window.

## Generated modules

MSKL imports these as flat modules. They are produced by each consumer's
generator; MSKL does not ship a model instance.

| Module | Required names |
|---|---|
| `model_gen` | shapes (including `VOCAB_PAD`), layer plans, state map, offset-table words, thread counts, `KIND_*` (including `KIND_F16`), the weight-family facts (`TERNARY_WEIGHTS`, `NVFP4_WEIGHTS`), `check_spec()` |
| `formats` | `WeightFormat` structs and the format-kind table |
| `tune` | every tuning knob declared by `tune_defaults.mojo.in` |

`prim_state.mojo` is shipped by MSKL, not generated: `model_gen` imports
`StateSlot` from it, and a consumer must not shadow it.

`VOCAB_PAD` is a required generated fact (the head writes a multiple of 32
rows). MSKL asserts `VOCAB <= VOCAB_PAD` and `VOCAB_PAD % 32 == 0`; it never
derives the padding from `VOCAB`.

## Entry points

| Entry | Symbol | Contract |
|---|---|---|
| token decode | `mskl_decode_step` | one fused token; see signature below |
| batched decode | `mskl_decode_steps` | up to 32 greedy steps in one launch |
| prefill | `mskl_prefill` | batched HMX prefill, optional |

The C prototypes live in `abi/mskl_kernel_abi.h`; that header is the single
source of truth for every consumer adapter. MSKL ships **one exported entry per
object** and no link-time alias in Mojo: the DSP loader rejects an image with two
exported HVX functions where one calls the other. A consumer that needs a
different C name writes a C wrapper (C calling Mojo is fine) or updates its call
site.

The token signature is the MaxMo ABI:

```text
mskl_decode_step(
    weights, weights1, weights2, table, state,
    kv, gdn, conv, rope,
    token, position, layer_lo, n_layers, run_head,
    logits_out, next_out,
)
```

`weights1`/`weights2` are the split arena segments; an unsplit consumer passes
`weights` for all three. `logits_out` and `next_out` are explicit output
pointers; a consumer that keeps logits in its state arena passes the state
address. This removes the hidden state-slot dependency.

## Pointer and scalar contract

- Scalar arguments are passed by value in the declared C order; buffer
  arguments are pointers. The consumer documents every buffer's element type,
  byte extent, layout and **alignment**; arena views are 128-byte aligned and
  HMX tile operands 2048-byte aligned.
- Inputs are `ImmUntrackedOrigin`; outputs are `MutUntrackedOrigin`. A mutable
  input is only for an explicitly in-place buffer, never for a read-only one.
- Every argument is meaningful on every target. A flag that only a subset of
  kernels honors is asserted or split into a separate entry.
- The ABI is a C boundary, so untracked origins are the escape hatch; internal
  helpers narrow that surface to the smallest possible region.
- `KIND_*` ids are generated per consumer; `KIND_F16` is imported, never
  inferred from `KIND_F32`. `gemm_hmx_proj` asserts the two do not alias at
  build time.

## Sana shared entries

The pipeline kernels are shared with the Sana consumers through their
adapters. They use the same generated `KIND_*`/`FMT_*` facts and the pointer
contract above.

| Entry | Contract |
|---|---|
| `maxmo_hmx_proj` | HMX projection; `kind` selects q4_0/q4_1/q8_0/q5_k/t2/f32/f16 |
| `maxmo_sana_block` | 28-block Sana stack; arena, offset table, per-block adaLN/depthwise rows, work area |
| `maxmo_hmx_conv3_*` | 3x3 Sana strip/ring/tap convolution over f16 tiles |
| `maxmo_sana_dw` / `dw_gate` / `epi_rows` | depthwise, gated GLUMB and bias/SiLU epilogues |

## Device symbols provided by the consumer

The complete list is `port/mskl_port.h`; it is a contract, not documentation.
`tests/test_port.py` fails when a kernel imports a symbol the header does not
declare, or the header declares one no kernel imports.

| Symbol | Meaning |
|---|---|
| `npu_barrier` | team barrier; the runtime/shim owns its width |
| `qshimQuery` | worker id, team size, VTCM base/size (lowered to by `npu_thread_idx`) |
| `maxmo_qtimer` | device cycle counter |
| `maxmo_dc_clean` | cache clean for DMA |
| `maxmo_dma_*`, `maxmo_vtcm_*` | DMA and VTCM services |

The names are historical during the extraction; the compatibility aliases are
in each consumer's shim. A consumer must not change the semantics of these
symbols without a contract bump.

## Build-time switches

| Switch | Meaning |
|---|---|
| `MSKL_ASSERT=all` | enable allocation-free device assertions |
| `MSKL_KERNEL_ABI` | expected contract version; a mismatch fails the build |

`MSKL_ASSERT` is implemented in `prim_assert.mojo`;
`MSKL_KERNEL_ABI` is asserted by `decode_contract.mojo` and the shared
projection. `HEXMO_ASSERT` and `MAXMO_ASSERT` are accepted as compatibility
aliases during the extraction and are removed in v1.0.

## Allowed build transforms

A consumer may rewrite imports and package paths, strip standalone `@export`
roots required by a compiler, and inline a kernel body into an adapter when the
compiler cannot resolve a cross-module call. A consumer must not rewrite kernel
arithmetic, tile layouts, schedules or symbol bodies. Every transform is listed
in the consumer's build tool and covered by the extension-package hash check.

## Versioning

- Patch releases fix code without changing the ABI.
- Minor releases add optional kernels/features.
- Major releases bump the ABI and provide an N-1 compatibility window.
- Consumers pin tags, never `main`.

## Correctness and performance gates

A kernel change is done only when:

1. both consumer toolchains compile it;
2. the consumer's e2e stream matches the frozen reference;
3. first-token logits cosine is at least 0.999;
4. same-device A/B is within the A/A spread for the affected phase.

The exact commands are in the consumer repositories and in `README.md`.
