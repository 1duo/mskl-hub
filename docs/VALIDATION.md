# Validation on a Snapdragon X Elite

Everything below was produced on the machine this repository was developed on:
Snapdragon X Elite (X1E78100, Hexagon **v73**, 8 MiB VTCM, 4 HVX 128B units),
Windows ARM64, `libcdsprpc.dll` from the `qcnspmcdm` driver store.

The point of the exercise is *parity*: a Hub-delivered kernel must not cost
anything against the submodule build it replaces.

## 1. The Hub loader resolves the variant

The variant is loaded through the **published** entry point, not only the
devshell one:

```
resolved via get_kernel('yuduow/mskl-hub', version=1)
module       _mskl_hub 1.0.0  (16 public symbols)
plan         qwen3_5_0_8b spec ceb088ac (24 layers, ctx 2048, vocab 248320)
```

`get_kernel(repo_id, version=N)` is what an application calls. It runs version
resolution, the resolver chain, `DigestValidator`, `DependencyValidator`,
`MinverValidator`, `DirtyValidator` and a uniquely-named import. The bytes came
from `LOCAL_KERNELS` — the override `kernel-builder devshell` uses — so no
network was involved; everything after the resolver is the real path.

Two contract violations the real loader caught during development, both fixed:

| Failure | Cause | Fix |
|---|---|---|
| `Unknown file: CARD.md` | a shipped file not covered by `metadata.digest.files` | the card is written before the digest |
| `Missing file: __pycache__/...pyc` | interpreter byproduct hashed into the digest | `clean_bytecode()` before digesting |

And the digest is *enforced*, not merely recorded — appending one comment line to
`mskl_hub/session.py` and reloading:

```
REJECTED: RuntimeError
Kernel 'mskl-hub' variant 'sdk-v73': the files do not match the digest in the
metadata, so they may have been modified:
```

`tests/test_contract.py::test_get_kernel_rejects_a_tampered_variant` keeps that
true.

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
resolved via get_kernel('yuduow/mskl-hub', version=1)
tokens      -> [11751, 13, 198, 760, 6511, 314, 9338, 369, 11751, 13, 198, 760,
                6511, 314, 9338, 369, 11751, 13, 198, 760, 6511, 314, 9338, 369,
                11751, 13, 198, 760, 6511, 314, 9338, 369]
reference   -> (identical)
greedy      -> MATCH (32/32)
prefill     -> 13.76 ms/token
decode      -> 16.72 ms/token, 59.8 tok/s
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
* **The HTTP transfer to the Hub.** There is no Hugging Face token in this
  environment (`hf auth whoami` → `Not logged in`; no token file, no `HF_TOKEN`),
  so `tools/publish.py` was exercised only up to the upload call. Everything the
  upload would carry is validated: the digest, the metadata contract, the signed
  catalog, the build record. What is *not* proven is that
  `get_kernel("yuduow/mskl-hub", version=1)` over the network returns the same
  bytes that were tested — which is a statement about the transfer, not about
  the artifact.
* **The `yuduow` namespace — resolved.** The repository is published at
  `github.qualcomm.com/yuduow/mskl-hub` (private), alongside `yuduow/mskl`,
  `hexmo`, `maxmo` and `qnnmo`. The earlier blocker was a wrong assumption: the
  `yuduow` that owns MSKL is the GitHub Enterprise account, not the
  `github.com/yuduow` user. A public mirror is kept at
  `github.com/1duo/mskl-hub`, carrying the same commits. Nothing in the code
  depends on the namespace: `get_mskl(repo_id=...)` and `publish.py --repo ...`
  take it as a parameter, and the variant's own identity is `metadata.name`.
* **An HF-format `libmskl_skel.so`.** The staged image is the deployed
  `hexmo`-interface build, shipped under its signed name; `mskl_hub` derives the
  interface from the filename. `builds/build.py --iface mskl` produces the
  `mskl`-interface image, and the runtime already parameterises the name with
  `-DHEXMO_IFACE`.

## 7. What would close the remaining gap

Two credentials, neither of which is present:

```sh
# 1. the yuduow GitHub namespace (a user account, not an org)
gh auth login --hostname github.com --user yuduow
git remote set-url origin https://github.com/yuduow/mskl-hub.git
git push -u origin main

# 2. a Hugging Face token with write access
hf auth login --token "$HF_TOKEN"
python tools/publish.py --repo yuduow/mskl-hub --variant build/sdk-v73 --version 1
python tests/e2e_device.py --variant build/sdk-v73 --mode get_kernel ...
```

After that, `tests/e2e_device.py --mode get_kernel` becomes a network test
instead of a `LOCAL_KERNELS` one, with no code change: the resolver is already
the published one.

## 8. Corrected: batched prefill is not usable on this build

An intermediate result reported ``OP_PREFILL`` at 20-27x the per-token loop with
cosine 1.000000. That was an invalid A/B: both arms read logits produced by a loop
that had already run. Verified properly in fresh sessions:

```
fresh session, 32-token batched prefill        -> token 0, logits all zero
loop first, then prefill in the same session   -> logits identical to the loop
```

The op is accepted (``calls`` increments, no refusal, timings written) and yields
nothing usable. ``Session.prefill`` therefore runs the per-token loop, and
``prefill_batched()`` is an explicit opt-in. ``docs/PERFORMANCE.md`` carries the
retraction.
