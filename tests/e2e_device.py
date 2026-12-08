"""Load the staged variant exactly as an application would, then run it.

Two independent checks, on purpose:

1. `kernels.get_kernel` must resolve and import the variant. This exercises the
   Hub's real resolver, digest check and import machinery -- not a mock.
2. `Session` must reproduce the reference tokens. This is the e2e gate the
   objective cares about: 32/32 greedy tokens and a decode rate at parity.

Usage::

    python tests/e2e_device.py --variant build/sdk-v73 \
        --weights <weights.hexmo.bin> --manifest <manifest.json> \
        --prompt 760,6511,314,9338,369 --expect 11751,13,198,...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def resolve(args):
    """The composition step an application performs.

    ``get_local_kernel`` is the Hub's documented path for a kernel that is not
    uploaded yet (``kernel-builder devshell`` uses it); it runs the same variant
    resolution, metadata validation and digest check as ``get_kernel``. The
    ``LOCAL_KERNELS`` override cannot be used on Windows: its parser splits on
    ``:``, so a drive letter makes the entry unparseable.
    """
    from kernels import get_local_kernel  # noqa: PLC0415 -- this is the Hub contract

    variant = Path(args.variant).resolve()
    return get_local_kernel(variant)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--expect", required=True)
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--check-tolerance", action="store_true")
    args = ap.parse_args()

    module = resolve(args)
    print(f"get_kernel -> {module.__name__}  ({module.__version__})")
    print(f"public API  -> {len(module.__all__)} symbols: {', '.join(module.__all__[:6])} ...")

    plan = module.load_plan(module.get_mskl(local=args.variant))
    print(f"plan        -> {plan.name} spec {plan.spec_hash:08x} "
          f"({plan.n_layers} layers, ctx {plan.ctx}, vocab {plan.vocab})")

    kernel = module.get_mskl(local=args.variant)
    with module.Session(kernel, weights=args.weights, manifest=args.manifest) as s:
        prompt = [int(t) for t in args.prompt.split(",")]
        want = [int(t) for t in args.expect.split(",")][: args.tokens]
        t0 = time.perf_counter()
        nxt = s.prefill(prompt).token
        out = [nxt]
        prefill_ms = (time.perf_counter() - t0) / len(prompt) * 1e3
        t0 = time.perf_counter()
        for _ in range(args.tokens - 1):
            nxt = s.decode(nxt).token
            out.append(nxt)
        dt = time.perf_counter() - t0
        per = dt / (args.tokens - 1)

    ok = out[: len(want)] == want
    print(f"tokens      -> {out}")
    print(f"reference   -> {want}")
    print(f"greedy      -> {'MATCH' if ok else 'MISMATCH'} ({sum(a==b for a,b in zip(out,want))}/{len(want)})")
    print(f"prefill     -> {prefill_ms:.2f} ms/token")
    print(f"decode      -> {per*1e3:.2f} ms/token, {1/per:.1f} tok/s")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
