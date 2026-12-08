# What a MSKL build variant is

A Hub kernel repository contains a `build/` directory with one subdirectory per
build variant. For a Torch kernel a variant is `<torch><ver>-<cxx>-<cuda>-<arch>-<os>`.
For MSKL the compile-time axes are different, and inventing Torch-shaped axes
would produce variants that can never match a real host.

## The axes that actually exist

| Axis | Values | Why |
|---|---|---|
| Hexagon architecture | `v73`, `v81`, `v85` | the skel's ISA target; a v73 image runs on v81+ unchanged |
| device profile | `x_elite`, `x2_elite`, `sm8975`, `iq9075` | worker count, VTCM, DMA slot, tuning (compile-time constants) |
| model | `qwen3_5_0_8b`, … | shapes and schedule are compiled in |
| kernel ABI | integer | the C prototype set |

The host CPU and OS are *not* axes: the same `libmskl_skel.so` is driven by an
x86_64 Linux build host and an aarch64 Windows laptop, because the FastRPC
daemon loads it, not the host loader.

## The variant string

The `kernels` loader only resolves variants whose string its grammar parses, and
only matches them against the *host*. The grammar gives us `sdk` (framework
agnostic, matched everywhere) and `sdk-<backend>` (a noarch backend name). It
does **not** accept `sdk-cdsp-cpython-3.12-abi3-aarch64-windows`: the versioned
backend list is closed (`cpu`, `cuda`, `metal`, `neuron`, `rocm`, `tpu`, `xpu`,
`cann`) and an unknown name raises during parsing, which the loader logs and
skips.

So the repository uses exactly one variant directory name:

```
build/sdk/
```

and puts the real selection data where the loader and the Hub expect metadata to
live:

```jsonc
{
  "name": "mskl-hub",
  "id": "_mskl_hub",
  "version": 1,
  "license": "Apache-2.0",
  "backend": { "type": "cpu" },     // the loader's own enum; see below
  "mskl": {
    "kernel_abi": 4,
    "target": "v73",
    "targets": {
      "v73": { "skel": "libmskl_skel.so", "catalog": "libmskl.cat", "device": "x_elite" },
      "v81": { "skel": "libmskl_v81.so", "device": "x2_elite" }
    },
    "hexagon": { "vtcm_mb": 8, "hvx_128b": 4 }
  },
  "digest": { "algorithm": "sha256", "files": { … } }
}
```

### Why `backend.type = "cpu"`

`metadata.backend.type` is validated by the Rust parser against a closed enum;
`cdsp` survives as `Unknown`, which the loader tolerates but the Hub UI and the
`ArchValidator` do not understand. `cpu` is the accurate statement at the level
the field is read: *no accelerator library is linked into this Python process*.
The Hexagon target is carried by `mskl.target`/`mskl.targets`, and `mskl_hub`
refuses to run a variant whose `target` does not match what the driver reports.

`archs` is deliberately absent. The loader's `ArchValidator` checks `archs`
against `torch.cuda`/`torch.version.hip`; with no `archs` it returns
immediately, and on a machine with Torch installed but no CUDA device it
returns before touching anything. Declaring `["aarch64"]` there would make an
x86_64 build host reject a perfectly good variant.

## Contents of a variant directory

```
build/sdk/
  __init__.py            re-exports mskl_hub (the public API)
  mskl_hub/              the package, verbatim (compat dir required by the Hub)
  metadata.json          identity + digest + mskl facts
  libmskl_skel.so        the DSP image (v73, runs on v81/v85)
  libmskl.cat            its Windows catalog (signed)
  mskl_gen/
    model_gen.json       the plan the skel was compiled against
    model_gen.h          same, for a C consumer
  BUILD.json             sources, toolchain, tuning, hashes
  CARD.md                generated kernel card
```

The image filename is not cosmetic: the FastRPC interface name is the skel's
basename (`libmskl_skel.so` → `mskl`), and on Windows the catalog covers that
exact name. `builds/build.py --iface mskl` builds the runtime under that
interface (`-DHEXMO_IFACE=mskl`), so a Hub variant can coexist with a `hexmo`
skel loaded in the same DSP process. A variant staged from an earlier build
ships *that* build's name and catalog instead — renaming a signed pair without
re-signing is `AEE_EUNABLETOLOAD` at open time — and `mskl_hub` derives the
interface from whatever the image is called. `metadata.mskl.targets.<arch>.skel`
records it, so the name is data, not a convention.

A second architecture is a second artifact, not a second variant: it is listed
in `mskl.targets` and shipped as another `.so` in the same directory, because the
loader would reject a second variant string it cannot parse. `mskl_hub` picks
the target the driver reports.
