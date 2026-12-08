# Performance

The question a packaging change has to answer: what did it cost?

Measured on Snapdragon X Elite (X1E78100), Windows ARM64, Qwen3.5-0.8B Q4_0,
prompt `760,6511,314,9338,369`, greedy, 32 tokens.

| Path | prefill | decode | tokens/s |
|---|---:|---:|---:|
| MSKL submodule (`hexmo/scripts/run_model.py`) | 13.8 ms/tok | 16.68 ms/tok | 59.9 |
| `get_kernel` → `mskl_hub.Session` (this repo) | 13.76 ms/tok | 16.72 ms/tok | 59.8 |
| `mskl_hub.cli bench` (same path + timing harness) | 13.9 ms/tok | 17.09 ms/tok | 58.5 |

Run-to-run spread on this part is ±0.4 ms/token, so the three are the same
number. That is the design goal: **a Hub kernel should be a distribution format,
not a runtime layer.**

## Why there is no overhead to remove

The hot path is one `remote_handle64_invoke` per token, with the token, position
and spec hash riding in the command words. `mskl_hub.runtime` is a
behaviour-preserving port of the reference client:

* the same mapped-arena contract (one `rpcmem` allocation, `fastrpc_mmap` once);
* the same command encoding (`[1, opcode, nbuf, nscalar, (off,size)…, scalars…]`);
* the same 3-in/1-out invoke shape and the same method ids;
* the same "command from an unregistered buffer" rule, because a mapped command
  buffer was observed to replay a previous header after a rejected call.

Nothing is copied per token, and nothing is re-derived: the offset table is built
once in `Session.open`, and `decode()` reads the token from `ctrl[8]` in the
already-mapped state slot.

## What the wrapper does add

`Session.open` is where the difference is, and it is all one-time:

| Step | Cost | Note |
|---|---|---|
| map the arena | ~10 ms | 578 MiB on this model |
| upload the weights | ~0.6 s | 509 MiB, 64 MiB chunks |
| build the offset table | ~4 ms | pure Python + NumPy |
| rope tables | ~2 ms | rebuilt, not read from a side file |

The reference client uploads the same blob; the only extra work is that
`mskl_hub` *recomputes* the table and RoPE instead of reading `layout.bin`. That
is deliberate: the side file is what goes stale, and a stale table is the failure
that presents as `AEE_EBADPARM` with no explanation. Four milliseconds at open
time buys the plan check that names both hashes.

## Comparison with the model's own ceiling

The kernel is bandwidth-bound on the weight stream: 509 MiB per token at
~30 GB/s effective DDR is ~17 ms, which is what it measures. A packaging change
cannot move that, and this one does not.

## Reproducing

```sh
python -m mskl_hub.cli bench build/sdk-v73 --weights <arena> --manifest <manifest> --tokens 64
```

`bench` warms up 3 tokens, then times N decode steps and reports
`ms_per_token` and `tokens_per_second` as JSON, so a comparison is a diff of two
numbers rather than a memory of a terminal.

## Retraction: the batched-prefill speedup

An earlier revision of this document claimed ``OP_PREFILL`` was 20x faster at 128
tokens and 27x at 512, with logits cosine 1.000000 against the per-token loop.
**That measurement was invalid and the claim is withdrawn.**

Both arms of the comparison read logits left behind by a per-token loop that had
already run in the same session, so the batched call was credited with a result
it never produced. Re-verified properly, in fresh sessions with the loop as the
reference:

```
fresh session, batched prefill of 32 tokens     -> token 0, logits all zero
session that already ran the loop, then prefill -> logits unchanged from the loop
```

``OP_PREFILL`` is accepted by the runtime — ``calls`` increments, ``stats[13]``
stays 0, the timing counters are written — and produces no usable residual on
this build. ``Session.prefill`` therefore stays on the per-token loop, which is
the path the frozen reference outputs were produced with and which matches them
32/32. ``prefill_batched()`` remains as an explicit opt-in for a build where the
op is known good.

The likely cause is on the runtime side (the prefill work area or its FFN
row-group derivation), not in the wrapper: the command sent is the same one the
reference harness sends, byte for byte.

## Capability negotiation, not blind wrapping

The skel's dynamic symbols are the source of truth for which ops a build carries:

```
probe: {'prefill': True, 'decode_steps': False, 'kv8': True}
caps : {'prefill': True, 'batched_prefill': True, 'prefill_max_m': 512,
        'decode_steps': False, 'kv8': True, 'hmx_threads': 1}
```

| Gap | Outcome |
|---|---|
| layouts above 2 GiB | implemented: `SplitArena` + `split_points` + `execute_split`, selected from `total > MAX_ARENA_BYTES` |
| windowed layouts | transport implemented (`WindowArena` + `execute_window`); the session refuses a windowed pack with a precise reason, because the per-window tables belong to the packer |
| `mskl_decode_steps` | absent from the deployed image; `decode_steps()` raises a clear error instead of faking it |
| `OP_KV8` | a 4-byte stub in this image; `kv8()` exists, gated on capability |
| batched prefill | op runs, output unusable; default path unchanged |
