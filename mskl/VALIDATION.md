# Validation record: v0.1.5 - v0.1.11

The kernel ABI stays at 2 across these tags. The changes are consumer-fact
fixes, contract enforcement and dead-code cleanup; all were validated on the
X Elite with maxmo and hexmo, Qwen and Sana.

## v0.1.5 / v0.1.6: `KIND_F16` is a generated fact

`gemm_hmx_proj` imports `KIND_F16` from `model_gen` instead of inferring it
from `KIND_F32`, and asserts `KIND_F16 != KIND_F32` at compile time. Every
kernel that uses the id imports it directly from `model_gen`; re-exporting it
through the projection module is rejected by `tests/test_imports.py`.

| consumer | `KIND_F32` | `KIND_F16` |
|---|---:|---:|
| maxmo (qwen/aion/bonsai/sana) | 7 | 8 |
| hexmo (qwen/sana) | 8 | 7 |

| path | result |
|---|---|
| maxmo Sana | latent cos `0.999929697`, pooled cos `0.999850381`, gates PASS |
| hexmo Sana | latent cos `0.999987814`, pooled cos `0.999965028` |
| maxmo Qwen | stream 8/8, logits cos `0.999639`, hidden cos `0.999827` |
| hexmo Qwen | `decode.o` `3b3d47f8...`, byte-identical |

## v0.1.8: dead tuning branch and warning cleanup

The `PF_PROJ_PF` guard moved to the right of its `and` chain, the unused
`mt_row` local is gone, and `w_dma` is a boolean expression. Compiled Sana
block/proj/conv3 images are byte-identical to v0.1.6 in **every allocatable
section**; Qwen prefill/decode `.text` is identical.

## v0.1.9 / v0.1.10: the ABI contract becomes executable

- `MSKL_ASSERT=all` now enables `device_assert`; `MAXMO_ASSERT`/`HEXMO_ASSERT`
  remain aliases. Probe on the hexmo toolchain: `all` emits the trap, `none`
  fails the check.
- `MSKL_KERNEL_ABI` is asserted by `decode_contract` and the shared projection.
  Probe: `=2` passes, `=1` fails with *"this kernel tree implements ABI 2"*.
- An unknown weight kind is rejected in assert builds by the projection and
  conv3 entries instead of silently reading the q5_k layout.
- `KERNEL_ABI.md` is corrected: `VOCAB_PAD` is required (not derived), and
  `prim_state` is shipped by MSKL (not generated).
- Static ratchets: local imports resolve; manifest entries define their
  symbols; the documented switches exist; `VOCAB_PAD` is required; no `KIND_*`
  is defined in MSKL. The stale `baseline_source.json` is removed.

## v0.1.11: the prefill entry runs the shape contract

`maxmo_prefill` calls `check_contract()`, so a prefill-only build enforces the
same table/state/shape facts as decode. The call is compile-time only.

| path | result |
|---|---|
| maxmo Qwen prefill | logits cos `0.999639`, hidden cos `0.999827`, stream 8/8, 43.5 ms DSP |
| hexmo Qwen | `decode.o` unchanged (prefill is not in the token object) |
| hexmo Sana A/B | block `3.257/3.261` s vs `3.257/3.257` s (v0.1.8), no regression |

## Deferred, with reasons

- **Pointer indexing in `sana_block`**: `unsafe_offset=` is current, but the
  migration raises hexmo's reviewed hygiene baseline (a Verifier path) and
  needs its own review commit.
- **`h0..h3` initializers in `_t2_half`**: the zero values are dead, but the
  fix touches the cold T2 path; no consumer exercises it. Keep the image
  stable until that path has a dedicated test.
- **Vector-load alignment**: the q4_0 GEMV hot loop already loads with
  `alignment=128` and asserts 128-byte offsets. The remaining unaligned sites
  are cold; each needs an address proof and a device A/B.
- **`match`/`EnumLike` kind dispatch**: `_block_bytes`/`_dequant_*` still use
  `if/elif`. The unknown-kind guard now fails loudly in assert builds; a
  `match` rewrite is stylistic until the golden kernel tests exist.
- **Per-kernel golden tests**: tile-straddling (`63/64/65`) numerics tests are
  still missing; they belong with a device kernel harness, not a source test.

## All-model audit, 2026-11-25

Consumer mains: maxmo `f203b3f`, hexmo `42f0237`, MSKL `v0.1.11`.

**G0** (generated files current for every model, static checks, host tests):
maxmo all four models (qwen3_5_0_8b, aion_1_0_instruct_2_3b, bonsai_2_9b,
sana) tree `9462dc808cbd`; hexmo all seven (six token models and Sana) tree
`22b72746da78`, 560 host tests.

**G1** (hexmo, v0.1.8 vs v0.1.11 `decode.o` byte-identical):

| model | `decode.o` SHA-256 |
|---|---|
| qwen3_5_0_8b | `3b3d47f8...6e8b1b6` |
| lfm3_1_7b | `ab34ff7b...ecd37aa9` |
| qwen3_4b_instruct_2507 | `7e928106...9c1206e7` |
| bonsai_2_2b | `a6f15585...852bddc9` |
| bonsai_2_9b | `ace5c884...4863aa43` |
| bonsai_27b | `dbfaf93a...bf45a6e` |

**G4 device, hexmo, skels rebuilt from v0.1.11** (frozen greedy + first-token
logits):

| model | logits cos | decode ms/token |
|---|---:|---:|
| qwen3_5_0_8b | 0.999825571 | 14.89 |
| lfm3_1_7b | 0.999534055 | 24.99 |
| qwen3_4b_instruct_2507 | 0.999617056 | 44.59 |
| bonsai_2_2b | 0.999879622 | 16.10 |
| bonsai_2_9b | 0.999927970 | 53.09 |
| bonsai_27b | 0.999940361 | 363.55 |

All six printed `expect PASS`. Sana: maxmo latent/pooled
`0.999929697 / 0.999850381`; hexmo `0.999987814 / 0.999965028`. Maxmo Qwen:
stream 8/8, logits `0.999639`, hidden `0.999827`, prefill 43.5 ms DSP.

**Gap, stated explicitly**: the maxmo Aion device gate was not rerun because
its recorded split/reference pack is not in this workspace; maxmo Bonsai 2.9B
was not rebuilt as a MAX skel, but its arena SHA-256 (`15ee0572...`) is
byte-identical to the hexmo Bonsai arena that passed G4 above, and both
maxmo models pass G0. Their shared kernel code is covered by the six-model G1
matrix and the maxmo Qwen image comparison.

The maxmo G0 flake seen during this audit was a test bug, not a kernel issue:
`test_gatelog` rewrote a 3-byte file with another 3-byte value and could keep
git's stat cache. Fixed in maxmo PR #19; G0 then passed 3/3 consecutive runs.

## v0.1.13: final kernel correctness review

High-confidence fixes from a module-by-module review:

- **Staged F32 weights**: the whole-tile DMA path routed every non-q4_0/t2
  format to `_dequant_other`, which had no F32 case and fell through to q5_k.
  F32 tiles now skip DMA staging and use the existing direct F32 path.
- **Oversized DMA tiles**: when one tile (or a gate/up pair) exceeds
  `DMA_SLOT`, `maxg` could be zero (`group=0` division) or the copy could
  overrun the slot. The GEMV paths now disable DMA and read directly; the
  gate/up DMA entries reject the shape.
- **GEMV priming**: the start condition used `tid * 32 < n`, but grouped DMA
  needs `tid < ceil(tiles / group)`. A grouped prime could issue a negative
  length. The group bound is now used.
- **Cross-attention stack row**: `nkp` is capped at the 1024-float stack row;
  a larger key count is rejected instead of overflowing it.
- **Sana channel tails**: `sana_dw` requires `c % 64 == 0` and `dw_gate`
  requires `c % 128 == 0`; both silently dropped a tail before.
- **Unsupported flag combinations** now fail at build time: prefill requires
  `ATTN_QK_NORM` and `ATTN_GATE_MODE=2` requires `PF_ATTN_HMX`; the GDN chunk
  requires `PF_GDN_VNORM` when `PF_GDN_IO` is on; `GDN_KH` must be a multiple
  of `HVX_WORKERS`.
- **Kind distinctness**: `KIND_F16`/`KIND_F32` are asserted distinct from
  every block format, including `KIND_Q6_K`/`KIND_Q6C`, not only from each
  other.

Validation: 15 MSKL tests; maxmo Qwen stream 8/8, logits `0.999639`, hidden
`0.999827`, prefill 43.4 ms; maxmo Sana `0.999929697 / 0.999850381`; hexmo
Sana `0.999987814 / 0.999965028`; all six hexmo token models rebuilt from
v0.1.13 and pass `expect` with unchanged cosines. Interleaved Qwen A/B:
v0.1.13 `14.95 / 14.91` ms vs v0.1.11 `14.91 / 14.93` ms.

The guard code changes `decode.o`, so the G1 byte-identity check no longer
applies to this tag; the six-model device matrix is the functional gate.

## Notes for the next change

- `PF_MIXED_MIN` is not dead: the C runtime uses it to choose the prefill
  chunk size (`hexmo/device/runtime.c`), so it stays in the template.
- `KIND_*`, `VOCAB_PAD`, `PF_KINDS` and `PF_ROW_FLOATS` are generated facts;
  do not infer any of them in a kernel.
