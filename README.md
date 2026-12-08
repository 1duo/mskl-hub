# mskl-hub

**MSKL, packaged the way Hugging Face Kernels packages kernels.**

MSKL (the *Mojo Snapdragon Kernel Library*) is the fused Hexagon/HVX/HMX kernel
library behind hexmo, maxmo and qnnmo: one kernel that executes a whole decoder
token on a Qualcomm DSP. It has only ever been distributed as a git submodule
that each consumer cross-compiles on a Linux build host and ships inside its own
application.

This repository keeps the kernels and replaces the *distribution* with the Hub's
kernel contract, then adds an application layer that imports and composes it:

```
                 before                                   after
  consumer ── git submodule ──> mskl sources     consumer ── get_kernel() ──> build/sdk-v73/
           ── generate gen/<model>                          ── ModelPlan (shipped with the build)
           ── cross-compile on a build host                 ── Session: map, upload, decode
           ── sign + deploy .so                             (the artifact is the library)
```

```python
from kernels import get_kernel

mskl = get_kernel("yuduow/mskl-hub", version=1)     # the kernel, as an import
with mskl.Session(mskl.get_mskl(local="build/sdk-v73"),
                  weights="weights.hexmo.bin", manifest="manifest.json") as s:
    print(s.generate([760, 6511, 314, 9338, 369], max_tokens=32))
```

## What is in this repository

| Path | What it is |
|---|---|
| `build.toml` | the kernel manifest: name, version, backend, Hexagon targets |
| `mskl/` | the MSKL kernel sources, vendored at a pinned commit with a tree hash |
| `device/` | the C runtime that implements `mskl_port.h` and the OpenFastRPC IDL |
| `mskl_hub/` | the Python package shipped inside every build variant |
| `builds/` | the build driver: sources → `build/<variant>/`, plus packaging |
| `app/` | the application layer that imports and composes the kernel |
| `scripts/` | staging helpers for a variant built elsewhere |
| `tools/` | `vendor_mskl`, `check_mskl`, `publish` |
| `docs/` | the design: variant layout, rebuild rules, measurements |
| `tests/` | contract tests (no device) and device tests (`-m device`) |

## Why `sdk-v73` and not `torch…-cuda…`

The Hub's variant grammar is `<framework><version>-<backend>-<arch>-<os>`, and
the `kernels` loader only matches variants against the *host* CPU/OS and a
Torch/CUDA/ROCm/XPU/Metal backend. A Hexagon DSP kernel is none of those: it is
host-CPU agnostic (an x86_64 Linux build host and an aarch64 Windows laptop drive
the same image), it has no Torch ABI, and its real compatibility axis is the
Hexagon ISA. The repository therefore publishes the framework-agnostic `sdk`
variant — accepted by the loader everywhere — and puts the Hexagon target in
`metadata.mskl`, where a consumer can read it before downloading 600 MiB.
[docs/HUB_LAYOUT.md](docs/HUB_LAYOUT.md) has the detail, including why
`backend.type` is `cpu`.

## Quick start (device)

```powershell
# 1. what is this variant, and is it intact
python -m mskl_hub.cli info   build/sdk-v73
python -m mskl_hub.cli verify build/sdk-v73

# 2. run it (32 tokens, against the frozen reference)
python -m mskl_hub.cli run  build/sdk-v73 --weights <arena> --manifest <manifest> `
                            --prompt 760,6511,314,9338,369 --max-tokens 32 `
                            --expect 11751,13,198,760,6511,314,9338,369

# 3. measure it
python -m mskl_hub.cli bench build/sdk-v73 --weights <arena> --manifest <manifest> --tokens 64

# 4. text in, text out
python -m app.chat "The capital of France is" --kernel build/sdk-v73 `
       --weights <arena> --manifest <manifest> --tokenizer <tokenizer.json>
```

`examples/e2e.sh` runs all of the above in order.

## Publishing

```powershell
python builds/build.py    --model qwen3_5_0_8b --target v73 --out build/sdk-v73   # on the build host
python builds/package.py  --variant build/sdk-v73 --name mskl-hub --version 1
python tools/publish.py   --repo yuduow/mskl-hub --variant build/sdk-v73 --version 1
```

`package` produces the Hub layout: `build/sdk-v73/{__init__.py, mskl_hub/,
metadata.json, CARD.md, libmskl_skel.so, mskl_gen/}`, with a sha256 digest over
every shipped file. `publish` refuses an unpinned toolchain, a missing signed
catalog, or a digest that does not match.

The source lives on the same enterprise host as the rest of the family, with a
public mirror:

```sh
git remote -v
# qualcomm  https://github.qualcomm.com/yuduow/mskl-hub.git   (primary)
# origin    https://github.com/1duo/mskl-hub.git              (public mirror)
git push qualcomm main && git push origin main
```

## Status

Prototype, validated on a Snapdragon X Elite (X1E78100, Hexagon v73) with
Qwen3.5-0.8B Q4_0 at parity with the submodule build:

```
get_kernel -> _mskl_hub  (1.0.0)
greedy      -> MATCH (32/32)
decode      -> 16.72 ms/token, 59.8 tok/s     (submodule: 16.68 ms/token, 59.9 tok/s)
```

See [docs/VALIDATION.md](docs/VALIDATION.md) for the evidence and
[docs/PERFORMANCE.md](docs/PERFORMANCE.md) for the method.

## Known limits

* **The Mojo cross-compile needs a Linux build host.** `builds/build.py` drives
  it; this machine has the Hexagon SDK but not the Modular Bazel toolchain, so
  the shipped variant was staged from an image built on that host. The C half of
  the build *was* validated locally ([docs/VALIDATION.md](docs/VALIDATION.md) §5).
* **The primary repository is `github.qualcomm.com/yuduow/mskl-hub`.** That is the
  namespace the objective names, and it is where `mskl`, `hexmo`, `maxmo` and
  `qnnmo` already live. A public mirror is kept at
  `github.com/1duo/mskl-hub`; both carry the same commits. Nothing in the code
  depends on the namespace — `get_mskl(repo_id=...)` and
  `publish.py --repo ...` take it as a parameter.
* **Uploading to the HF Hub is untested** because this environment has no HF
  token. `tools/publish.py --dry-run` validates everything up to the HTTP call.
