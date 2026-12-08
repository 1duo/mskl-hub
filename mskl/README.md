# MSKL — Mojo Snapdragon Kernel Library

MSKL is the shared device kernel library for Mojo code on Qualcomm
Snapdragon. It is consumed as a git submodule by:

- **hexmo** — the direct FastRPC runtime, `hexmo/kernels`
- **maxmo** — the MAX runtime, `maxmo/kernels`
- **qnnmo** — the QNN HTP custom-op runtime, `kernels/mskl`

The library is deliberately neutral about the accelerator: the kernels target
HVX/HMX today, and the contract does not name an NPU, DSP or GPU. A later
`mskl.gpu` tree can sit beside `mskl.kernels` without renaming anything.

## What lives here

| Path | Contents |
|---|---|
| `*.mojo` | flat kernel modules; `decode.mojo` is the token entry point |
| `abi/mskl_kernel_abi.h` | canonical C prototypes for `mskl_decode_step`, `mskl_decode_steps`, `mskl_prefill` |
| `port/mskl_port.h` | the complete device-symbol port every consumer implements |
| `tools/layout.py` | reader/writer for the arena `layout.bin` (format only, no packing policy) |
| `tune_defaults.mojo.in` | the tuning template consumers generate from |
| `KERNEL_ABI.md` | the kernel-facing contract and symbol/ABI rules |
| `AUTHORING.md` | generated-fact, memory, dispatch and validation rules for kernels |
| `manifest.toml` | modules, entry points and optional features |
| `compat_*` | toolchain shims, when a pin lacks a required primitive |
| `decode_contract.mojo` | compile-time assertion of the generated-module contract |
| `tests/` | static import/manifest/contract tests |
| `tools/parity.py` | source and artifact hashing for no-regression claims |
| `ci/` | toolchain matrix and build entry points |

## What does not live here

- the C runtime, host ABI, IDL, MAX adapter or device shim (they implement `port/`)
- model specs, packers, weight files or generated `gen/<model>` instances
  (the layout *codec* lives here; the packing policy does not)
- the MAX patch series

Those stay in the consumers. MSKL is source, contract and toolchain shims.

## Consumers

### hexmo

```sh
python scripts/bootstrap.py          # initialises the MSKL submodule too
python -m hexmo.model.gen --model qwen3_5_0_8b
bash hexmo/scripts/build_skel.sh <out>
python hexmo/scripts/run_model.py --model qwen3_5_0_8b --expect --logits
```

### maxmo

```sh
python scripts/bootstrap_modular.py
python tools/make_ext.py --model qwen3_5_0_8b --out build/maxmo_ext
# compile the MEF inside the patched MAX tree, then:
python tools/e2e_win.py ... --compare ref.npz
```

## Compatibility

MSKL must compile with both consumer toolchains. The pins and the per-file
compatibility status are in `ci/toolchains.toml`; a kernel change is not done
until both compile and the consumers' e2e gates pass. See `KERNEL_ABI.md` for
the versioning rules.

## Provenance

The initial extraction preserves the source history of both kernel trees.
See `provenance.json` and the `v0.0.1` tag.
