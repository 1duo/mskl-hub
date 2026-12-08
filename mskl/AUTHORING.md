# MSKL kernel authoring rules

This is the review checklist for shared kernels. It distills the LLVM
Developers' Meeting 2026 Mojo/MAX workshop
([blog](https://www.modular.com/blog/modular-llvm-dev-meeting-2026) and
[slides](https://github.com/modular/devrel-extras/tree/main/slides/2026)) and
the official Mojo skills (`mojo-syntax`, `mojo-gpu-fundamentals`, and
`references/idiomatic-mojo.md`).

## 1. Generated facts, not inferred facts

- `KIND_*`, `FMT_*`, dimensions, thread counts and tuning flags are generated
  per consumer (`model_gen`). Import them; never infer one from another.
- The v0.1.4 `KIND_F16 = 7 if KIND_F32 == 8 else 8` inference is the cautionary
  example: two consumers numbered the formats differently, and a future table
  change would silently select the wrong branch.
- Assert the contract at compile time in the kernel body:
  `comptime assert KIND_F16 != KIND_F32, "..."`.

## 2. One ABI contract

- A C entry point has one signature: document the buffer order, scalar order,
  extents and **alignment** in `KERNEL_ABI.md`.
- Untracked origins are the C-ABI escape hatch. Inputs use
  `ImmUntrackedOrigin`; a mutable pointer is only for an output or a genuinely
  in-place buffer. Do not widen a read-only input to mutable.
- Never accept an argument that some target silently ignores. If a flag only
  applies to one path, assert it or split the entry.
- A new or changed ABI gets a static check; the runtime and host must not
  maintain parallel, hand-synced slot lists.

## 3. Compile-time specialization

- Use `comptime`, `comptime if`, `comptime for` and `comptime match` for fixed
  dispatch. A tuning flag or a known format is a parameter, not a runtime
  `if` in the hot loop.
- Prefer `match`/`EnumLike` over a chain of two or more `elif kind == ...`
  arms on one subject, and make the final arm a compile-time assertion.
- Keep vendor-specific code behind a small `comptime if`; keep a generic
  fallback. Do not gate a generic kernel to the device it was tuned on.
- Do not unroll a loop without a measured reason; code size is a real cost.

## 4. Memory and loads

- Pass the real alignment on vector loads/stores:
  `ptr.unsafe_load[width=N, alignment=...](off)`. The default is scalar
  alignment and can split an otherwise vector access. The address must
  actually satisfy it.
- Use the `prim_*` helpers and layout math; do not open-code
  `(x + a - 1) // a * a`, stride arithmetic or tile offsets.
- Prefer immutable pointer types and named origins. `rebind` is only for a
  compile-time type identity the compiler cannot prove, never a cast.
- Keep `unsafe_offset`/`unsafe_load` at the smallest possible surface; the
  ABI boundary and hardware tiles are the legitimate places.

## 5. Tuning

- `PF_*` flags are compile time. A branch such as
  `if s >= 2 and not (PF_PROJ_PF and ...)` must compile both settings; do not
  leave `if True`/unreachable warnings or dead tuning branches.
- Hardware facts come from `prim_hmx`/`prim_hvx` and the generated modules
  (`HMX_TILE`, `HMX_TILE_BYTES`, `HVX_WORKERS`, ...). Do not hard-code `32`,
  `128`, `2048` or the VTCM size.
- State shape/config assumptions with `comptime assert`; keep debug bounds
  checks. A magic constant in a new kernel is a review failure.

## 6. Validation

- A kernel change is not done until **both consumers** compile and pass their
  X Elite gates: maxmo Qwen + Sana and hexmo Qwen + Sana.
- Numerics-neutral changes keep `decode.o` function bytes identical
  (`tools/parity.py`); quote the hash. Performance claims use the consumer
  records, not ad-hoc timings.
- New kernels get a NumPy/device golden test, tile-straddling lengths
  (`63/64/65`), NaN/Inf sentinels where meaningful, and no tolerance changes.

## 7. Naming and hygiene

- Generic APIs do not name a device or vendor. The `maxmo_`/`hexmo_` prefixes
  are historical ABI aliases, not a license to branch on the consumer.
- A temporary hack carries a `TODO(<ticket>)` with a filed issue. Comments
  explain *why*, not what the code plainly shows; no design notes in source.
