# Vendoring MSKL

`mskl/` holds the kernel sources. They are **not** edited here: this repository is
the distribution, and the kernel library keeps its own history.

## Why a vendored tree and not a git submodule

The canonical MSKL repository lives on an internal GitHub Enterprise host
(`github.qualcomm.com/yuduow/mskl`), which is not reachable from the public
`yuduow` namespace. A `git submodule` pointing at it would make every clone of
`mskl-hub` fail to initialise. The tree is therefore vendored at a pinned commit
and its identity is recorded in `mskl/VENDORED.json` (distinct from MSKL's own
`provenance.json`, which describes the library's extraction history):

```json
{
  "upstream": "https://github.qualcomm.com/yuduow/mskl.git",
  "commit": "07a46a8...",
  "commit_subject": "Import v73 HMX packets from qaic_std.hmx_isa_v73",
  "abi": 4,
  "files": 47,
  "sha256": "…"           // over the sorted (path, sha256) list of the sources
}
```

`tools/check_mskl.py` recomputes that hash and fails if the tree drifts, so a
kernel change shows up as a diff in two places: the sources and the record.

## Refreshing it

```sh
python tools/vendor_mskl.py --repo /path/to/mskl --commit <sha>
```

That copies the flat `*.mojo` modules, `abi/`, `port/`, `manifest.toml`,
`tune_defaults.mojo.in`, the contract documents and the static tests, and
rewrites `PROVENANCE.json`. Consumer-specific trees (`tests/` that need a
device, `records/`, CI pins for other repos) are not copied.

## What MSKL is, in one paragraph

One fused Mojo kernel that executes a whole decoder token on a Hexagon DSP: a
token embedding, the layer schedule (gated DeltaNet, sliding/full attention,
short conv), the projections through HVX `gemv` and HMX `gemm`, norm/RoPE/SiLU
epilogues, and the LM head with an on-device argmax. It is written against
`port/mskl_port.h` — threads, barriers, VTCM, DMA, cache maintenance — which the
consumer implements. `KERNEL_ABI.md` is the contract; `manifest.toml` lists the
modules.
