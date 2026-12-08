# The MSKL kernel repository

This repository is the **source** of the `yuduow/mskl-hub` Hub kernel. It follows
the Hub's kernel-repository contract (a `build/` tree of variants, each with
`__init__.py`, `metadata.json`, and a content digest) with one substantive
difference: the payload is a **Hexagon DSP** object, not a host CPU/GPU Torch
extension. [docs/DESIGN.md](docs/DESIGN.md) argues that mapping in detail; the
short version is:

| Hub concept | MSKL |
|---|---|
| framework | none — `sdk` (no Torch ABI exists for a DSP skel) |
| backend | `cdsp` |
| arch | Hexagon `v73` / `v81` / `v85`, in `metadata.backend.archs` |
| os | host-agnostic; the FastRPC daemon loads the image, not the host CPU |
| payload | `libmskl_skel.so` (+ `libmskl.cat` on Windows) |

## Layout

```
mskl-hub/
├── README.md                  this file
├── build.toml                 what to build, for which targets
├── mskl/                      kernel sources (git submodule -> the MSKL tree)
├── device/                    the C runtime that implements mskl_port.h + the IDL
├── skel/                      generated per-(model, device) facts (gen/<model>)
├── mskl_hub/                  the Python package shipped in every variant
├── builds/
│   ├── build.py               source -> build/sdk-<arch>/
│   ├── package.py             digest + metadata + compat dir -> publishable tree
│   └── sign.py                Windows catalog (Inf2Cat + Authenticode)
├── tools/
│   └── mskl_hub_cli.py        `info`, `run`, `bench`, `verify`, `publish`
├── docs/                      DESIGN, REBUILD, PERFORMANCE, HUB_LAYOUT
└── tests/                     unit + on-device tests, loaded via get_kernel
```

## Quick start (device)

```powershell
# 1. install into the local Hub cache (no network): a repo directory is enough
python -m mskl_hub.cli verify  build/sdk-v73
python -m mskl_hub.cli run     build/sdk-v73 --weights <weights.hexmo.bin> --manifest <manifest.json> `
                              --prompt 760,6511,314,9338,369 --max-tokens 16
# 2. or from the Hub, exactly as an application would
python -m mskl_hub.cli run     --hub --weights ... --manifest ...
```

## Publishing

```powershell
python builds/build.py   --target v73 --model qwen3_5_0_8b     # cross-compile on the build host
python builds/package.py --variant build/sdk-v73 --name mskl-hub --version 1
python tools/publish.py  --repo yuduow/mskl-hub --variant build/sdk-v73 --version 1
```

`publish` refuses an unpinned toolchain, a dirty kernel tree, a missing signed
catalog on Windows, or a variant whose `metadata.json` digest does not cover
every shipped file.
