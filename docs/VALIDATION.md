# Validation on a Snapdragon X Elite

Everything below was produced on the machine this repository was developed on:
Snapdragon X Elite (X1E78100, Hexagon **v73**, 8 MiB VTCM, 4 HVX 128B units),
Windows ARM64, `libcdsprpc.dll` from the `qcnspmcdm` driver store.

The point of the exercise is *parity*: a Hub-delivered kernel must not cost
anything against the submodule build it replaces.

## 1. The Hub loader resolves the variant

```
get_kernel -> _mskl_hub  (1.0.0)
public API  -> 16 symbols: Kernel, KernelNotFound, Variant, find_variant,
               get_mskl, ArenaLayout ...
```

`get_local_kernel(<variant dir>)` is the Hub's own import path (`kernel-builder
devshell` uses it). It ran the real `DigestValidator`, `DependencyValidator`,
`MinverValidator` and `DirtyValidator`, then imported the variant. Two contract
violations it caught during development, both now fixed:

| Failure | Cause | Fix |
|---|---|---|
| `Unknown file: CARD.md` | a shipped file not covered by `metadata.digest.files` | the card is written before the digest |
| `Missing file: __pycache__/...pyc` | interpreter byproduct hashed into the digest | `clean_bytecode()` before digesting |

## 2. The plan reproduces the compiled layout byte-for-byte

`mskl_hub.model` builds the arena map in Python instead of reading a
`layout.bin` side file. Checked against the layout the *deployed* build
produced, at the deployed build's own geometry:

```
HEADER BYTE-EXACT: True     (27 words)
TABLE BYTE-EXACT:  True     (442 words)
ROPE BYTE-EXACT:   True     (524288 bytes)
arena total 605698176 == 605698176
```

## 3. End to end on the DSP, through `get_kernel`

Qwen3.5-0.8B Q4_0, prompt `760,6511,314,9338,369`, greedy, 32 tokens:

```
tokens      -> [11751, 13, 198, 760, 6511, 314, 9338, 369, 11751, 13, 198, 760,
                6511, 314, 9338, 369, 11751, 13, 198, 760, 6511, 314, 9338, 369,
                11751, 13, 198, 760, 6511, 314, 9338, 369]
reference   -> (identical)
greedy      -> MATCH (32/32)
prefill     -> 13.83 ms/token
decode      -> 16.84 ms/token, 59.4 tok/s
```

## 4. Parity with the submodule build

Same model, same weights, same prompt, same device, measured back to back:

| Path | decode | ms/token |
|---|---:|---:|
| MSKL submodule (`hexmo/scripts/run_model.py` client) | 59.9 tok/s | 16.68 |
| **Hub variant (`get_kernel` → `mskl_hub.Session`)** | **59.4–59.9 tok/s** | **16.69–16.84** |

The difference is inside run-to-run noise on this part (the same submodule client
measures 59.9 and 59.4 on consecutive runs). The transport is a deliberate
behaviour-preserving port of the reference client — same invoke shape, same
command encoding, same mapped-arena contract — so there is no wrapper overhead
between the two: one `remote_handle64_invoke` per token in both.

## 5. The C half of the build links with the local toolchain

Hexagon SDK 6.7.0.0 / HEXAGON_Tools 21.0.04 on Windows, `qaic` + `hexagon-clang`:

```
qaic -mdll hexmo.idl         -> hexmo_skel.c, hexmo.h
hexagon-clang runtime.c      -> runtime.o   (65920 bytes)
hexagon-clang dma.c          -> dma.o
hexagon-clang hexmo_skel.c   -> hexmo_skel.o
hexagon-clang -shared ...    -> libmskl_skel.so (56496 bytes, stub kernel)
  exported: mskl_decode_step
  undefined: qurt_*, compute_resource_*, maxmo_*   (the Mojo kernel entry points)
```

The undefined set is the proof the split is right: the C runtime resolves
everything from QuRT/HAP except the kernel functions, which the Mojo objects
provide. The Mojo half needs the Modular Bazel toolchain and is built on the
Linux build host (docs/REBUILD.md).

## 6. What is *not* validated here

* **The Mojo cross-compile** from this Windows machine: the Modular Bazel
  `mojo` binary and `libmojo-compiler-plugin.so` are not present, so
  `builds/build.py` stops at its toolchain preflight. The staged variant reuses
  an image built on the Linux build host by the same source tree.
* **Upload / download from the Hub.** The repository has no HF credentials in
  this environment, so the variant was resolved from disk with the Hub's own
  loader. The packaging, digest, metadata and import contract are the real ones;
  only the HTTP transfer is untested. `tools/publish.py` performs it.
* **An HF-format `libmskl_skel.so`.** The staged image is the deployed
  `hexmo`-interface build, shipped under its signed name; `mskl_hub` derives the
  interface from the filename. `builds/build.py --iface mskl` produces the
  `mskl`-interface image, and the runtime already parameterises the name with
  `-DHEXMO_IFACE`.
