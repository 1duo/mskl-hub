# Design: MSKL as a Hub kernel

This document is the argument for the shape of the package: which Hub concepts
MSKL maps onto, which ones it must not, and what the resulting contract is.

## 1. What the Hub's kernel contract actually constrains

From <https://huggingface.co/docs/kernels/en/kernel-requirements>:

1. A kernel repository contains `build/` with one directory per build variant.
2. A variant directory contains `__init__.py` and `metadata.json`.
3. `metadata.json` carries `id`, `name`, `version`, `license`, `backend`,
   `digest`.
4. The public API is the `__all__` of the variant's `__init__.py`.
5. Python code is Python 3.9+, uses only stdlib/Torch/relative imports.
6. Versions are major integers on `v<version>` branches; adding a public symbol
   requires a bump.
7. Variant strings are `<framework><version>-<backend>-<arch>-<os>`; the
   `kernels` loader matches them against the host.

The contract is about *portable, uniquely loadable, versioned artifacts*. It is
not about Torch specifically — `sdk` variants exist for kernels with no
framework at all, and `backend` is an open dict whose `type` string is not
validated against a closed set (verified: `kernels._rust.Metadata` accepts
`{"type": "cdsp"}`).

## 2. The mapping

| Hub concept | MSKL |
|---|---|
| framework | none — `sdk` (MSKL has no Torch ABI; it is a device library) |
| backend | `cdsp` (Hexagon Compute DSP), noarch |
| arch | Hexagon `v73`, `v81`, `v85` in `metadata.backend.archs` |
| os | host-agnostic; the `.so` is loaded by the FastRPC daemon, not the host CPU |
| `__init__.py` | `mskl_hub`: model planner, session, device transport, CLI |
| payload | `libmskl_skel.so` + its Windows catalog, per arch |
| `digest` | per-variant sha256 of every shipped file, base64-encoded |

### Why `sdk` and not `torch-noarch`

`torch-noarch` variants are matched only when Torch is importable and the
requested backend matches. MSKL runs on a Snapdragon laptop with no CUDA device
and often no Torch at all. `sdk` variants are accepted on every host — verified
by driving `kernels._internals.variants.resolve_variant` on this machine
(`platform.machine() == "AMD64"`, `platform.system() == "Windows"`):
`SdkVariant` is `VariantAccepted`, an `ArchVariant` for `x86_64-windows` is not.

### Why `sdk-cdsp` beside `sdk`

`get_kernel()` with no `backend=` must never silently hand back a device binary
for the wrong accelerator. The universal `sdk` variant is a *shim*: it has the
same public API, and every entry point raises a typed error that names the
correct call. The real payload lives in `sdk-cdsp`, which the loader resolves
when the caller says `backend="cdsp"` — the same explicit opt-in HF requires for
CUDA-only kernels on a CUDA machine.

## 3. What stays outside the Hub

- **Weights.** A Hub kernel is code. Qwen3.5-0.8B weights stay in the model
  repository/arena file; `mskl_hub.model` describes the *plan* (shapes, layer
  schedule, formats) and the weights path is a parameter.
- **The model spec generator.** `plan()` reads a small declarative spec and the
  packed manifest. It does not reimplement hexmo's code generator; it consumes
  the same generated facts (`model_gen.json`) that the skel was compiled with,
  and refuses a mismatch. This is the "spec hash" check the device runtime
  already performs, lifted to Python so it fails before a 600 MB upload.
- **Cross-compilation.** Building a skel needs the Modular Bazel toolchain, the
  Hexagon SDK and `qaic`. That is a build-host concern; the Hub repository ships
  the *result*. `builds/build.py` is the driver and is reproducible from the
  pinned submodule + `BUILD.json`.

## 4. The composition layer

`mskl_hub` is deliberately small and has no third-party dependencies beyond
`kernels`/`huggingface_hub`:

```
mskl_hub/
  __init__.py        public API: get_mskl, plan, Session, __version__
  _kernel.py         resolves the variant the loader handed us; verifies arch
  model.py           ModelPlan: shapes/schedule/formats/state, arena layout
  weights.py         manifest → arena image (mmap + hash check)
  runtime/           FastRPC transport (ctypes), skel preflight + signing check
  device.py          arch/VTCM/HVX discovery through the driver
  generate.py        tokenizer-free greedy loop + detokenize hook
  cli.py             `python -m mskl_hub run …` / `info` / `bench`
```

Everything above `runtime/` is transport-agnostic: the same `Session` drives a
USB-connected `iq9075` over `libcdsprpc.so` and an X Elite over
`libcdsprpc.dll`.

## 5. Versioning

`mskl-hub` versions track the **kernel ABI**, not the model list:

- bump the major when `MSKL_KERNEL_ABI` changes or a public symbol changes
  meaning;
- adding a model spec is *not* an API change (the spec is data), so it rides a
  minor;
- a rebuild with identical sources is a new `build_key` but the same version.

The variant directory name carries `v73`; the `metadata.json` carries the
kernel version and the kernel ABI. A consumer that needs two Hexagon
architectures installs two variants of the same repository version, which is
exactly what the Hub's per-variant resolution is for.
