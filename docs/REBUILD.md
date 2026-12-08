# Rebuilding a variant

A variant is reproducible from four pinned inputs. Nothing else is allowed to
influence the bytes.

## Inputs

| Input | Where | Pinned by |
|---|---|---|
| MSKL kernel sources | `mskl/` (submodule) | `git rev-parse HEAD` |
| Modular toolchain | `third_party/modular-mirror` | commit + `patches/modular-mirror/000*.patch` |
| generated model facts | `mskl_gen/` (from the consumer's generator) | `spec_hash` in `model_gen.json` |
| Hexagon SDK | SDK 6.5.0.0 (Linux build host) or 6.7.0.0 (Windows) | `BUILD.json.hexagon_clang` |

## Build host

The Mojo → Hexagon path needs the Modular Bazel build (a `mojo` binary plus the
`libmojo-compiler-plugin.so` that lowers to CDSP). That is a Linux x86_64
workflow; on Windows the same commands work inside WSL or on a Linux box.
`qaic` and `hexagon-clang` are available for Windows too, which is why the C
half of the build can be validated locally (see `docs/VALIDATION.md`).

```sh
python -m scripts.bootstrap                       # from the consumer tree
python builds/build.py --model qwen3_5_0_8b --target v73 --out build/sdk-v73
python builds/package.py --variant build/sdk-v73 --target v73
```

`build.py` writes `BUILD.json` with:

* `toolchain_commit`, `kernel_commit`, `hexagon_clang` — the three versions that
  determine the code;
* `outputs` — sha256 of the `.so`, of the fused kernel object, and of the plan;
* `inputs` — sha256 of every generated fact and the two C sources;
* `assert` — `none` for a shipping build, `all` for a debug one.

## The rule that cost a day

**Regenerate the arena table from the same spec revision that built the skel.**

The device runtime refuses a command whose `spec_hash` differs from the one it
was compiled with:

```
REFUSE_SPEC_HASH_MISMATCH (2)   stats[13] = 2
```

A `layout.bin` written by a *newer* generator and a skel built by an *older*
toolchain is exactly that failure, and it presents as `AEE_EBADPARM` on the
first invoke with no further explanation. `mskl_hub` avoids the whole class:

* the plan travels inside the variant (`mskl_gen/model_gen.json`);
* `Session.open` builds the offset table in Python at load time from that plan,
  so there is no side file to go stale;
* `ModelPlan.check_against` prints both hashes when they disagree.

## Why `mskl_gen/model_gen.json` carries `sizes.pf_row_floats`

The layout header's last word is the prefill work-area width. It is a *generated
fact* equal to the runtime's `PF_ROW_FLOATS`. Two spec revisions computed it
differently, so `builds/build.py` copies it out of `model_gen.h` into the
shipped `model_gen.json` and `mskl_hub.model` refuses to guess if it is absent.
Rebuilding with a different formula is a silent 2 KB-per-row overrun.
