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

### What the loader will *not* accept

Measured against `kernels` 0.19.1, on this machine:

| Variant name | Result |
|---|---|
| `sdk` | parses; `VariantAccepted` on any host |
| `sdk-cdsp` | parses, but rejected unless the caller passes `backend="cdsp"`, which a CPU host cannot |
| `sdk-cdsp-cpython-3.12-abi3-aarch64-windows` | `ValueError: Unknown backend variant parts` — logged and skipped |
| `torch211-cpu-aarch64-windows` | parses, then `CPU (aarch64) does not match system CPU (x86_64)` |

Hence a single `build/sdk/` directory, with the Hexagon target in metadata. This
is not a workaround dress-up: the Hub's own contract says a *variant* is the
thing the loader can select on the host, and everything else about compatibility
belongs in `metadata.json`.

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

## 4. The application layer

`mskl_hub` is deliberately small and needs only NumPy at runtime (the `kernels`
package is needed only for the Hub path):

```
mskl_hub/
  __init__.py        public API: get_mskl, ModelPlan, Session, load_plan
  kernel.py          resolve a variant, verify its target, import it
  model.py           ModelPlan: shapes/schedule/formats/state, arena layout codec
  session.py         open a session, upload, decode, generate
  runtime.py         FastRPC transport (ctypes), deployment preflight
  cli.py             `info`, `verify`, `plan`, `run`, `bench`, `compose`
```

Everything above `runtime.py` is transport agnostic: the same `Session` drives an
`iq9075` over `libcdsprpc.so` and an X Elite over `libcdsprpc.dll`.

Two applications compose it, and they are the point of the exercise:

| App | What it demonstrates |
|---|---|
| `app/chat.py` | the minimum viable consumer: prompt → tokenizer → `Session.generate` → stream |
| `app/serve.py` | one kernel artifact serving several plans, with per-model accounting |

Neither knows about HVX, arenas, spec hashes or FastRPC URIs. That is the test of
whether the packaging boundary is in the right place.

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
