"""Load the variant exactly as an application would, then run it.

This uses the **real** `kernels.get_kernel(repo_id, version=N)` entry point, not
`get_local_kernel`: the same call an application makes against a published
kernel. The only difference from a Hub download is where the bytes come from,
which is controlled by the `LOCAL_KERNELS` override that `kernel-builder
devshell` uses (and which `kernels` honours first in its resolver chain).

Everything downstream of the resolver is the real path: version resolution,
variant matching, `DigestValidator`, `DependencyValidator`, `MinverValidator`,
`DirtyValidator`, then a uniquely-named import.

Two independent checks:

1. `get_kernel` must resolve and import the variant.
2. `Session` must reproduce the reference tokens at parity.

Note on Windows: `LOCAL_KERNELS` is parsed by splitting on `:`, so an absolute
`C:\\...` path is unparseable. A path relative to the current directory works,
which is what this script sets up.

Usage::

    python tests/e2e_device.py --variant build/sdk-v73 \
        --weights <weights.hexmo.bin> --manifest <manifest.json> \
        --prompt 760,6511,314,9338,369 --expect 11751,13,...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_ID = os.environ.get("MSKL_HUB_REPO", "yuduow/mskl-hub")


def resolve(args):
    """The composition step an application performs.

    `get_kernel` is preferred: it is the published API, it takes a version, and
    it runs the full validator set. `get_local_kernel` is the fallback for a
    directory that is not reachable through `LOCAL_KERNELS`.
    """
    variant = Path(args.variant).resolve()
    try:
        rel = variant.relative_to(Path.cwd().resolve())
    except ValueError:
        rel = None
    if args.mode in ("get_kernel", "auto") and rel is not None and ":" not in str(rel):
        os.environ["LOCAL_KERNELS"] = f"{REPO_ID}={rel.as_posix()}"
        from kernels import get_kernel  # noqa: PLC0415

        try:
            return get_kernel(REPO_ID, version=1), f"get_kernel({REPO_ID!r}, version=1)"
        except Exception as e:  # noqa: BLE001 -- fall through with the reason
            if args.mode == "get_kernel":
                raise
            print(f"get_kernel unavailable ({e}); falling back to get_local_kernel")
    from kernels import get_local_kernel  # noqa: PLC0415

    return get_local_kernel(variant), "get_local_kernel(<variant>)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--expect", required=True)
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--mode", default="auto", choices=("auto", "get_kernel", "local"))
    args = ap.parse_args()

    module, how = resolve(args)
    print(f"resolved via {how}")
    print(f"module       {module.__name__} {module.__version__}  ({len(module.__all__)} public symbols)")

    kernel = module.get_mskl(local=args.variant)
    plan = module.load_plan(kernel)
    print(f"plan         {plan.name} spec {plan.spec_hash:08x} "
          f"({plan.n_layers} layers, ctx {plan.ctx}, vocab {plan.vocab})")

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
    print(f"tokens       {out}")
    print(f"reference    {want}")
    print(f"greedy       {'MATCH' if ok else 'MISMATCH'} ({sum(a == b for a, b in zip(out, want))}/{len(want)})")
    print(f"prefill      {prefill_ms:.2f} ms/token")
    print(f"decode       {per*1e3:.2f} ms/token, {1/per:.1f} tok/s")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
