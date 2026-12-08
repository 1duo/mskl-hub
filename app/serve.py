"""Compose two kernels' worth of behaviour out of one MSKL session.

The Hub model is that a kernel is a *component*: something an application
imports and wires together. MSKL's natural composition unit is the plan, so this
example builds a service that:

* loads MSKL once,
* serves **two model plans** from it (a small one and a larger one), switching by
  request — the weights are the only per-model artifact, the kernel is shared;
* exposes a batched greedy API and a single-token API over the same session pool.

It demonstrates the two things a Hub kernel is supposed to make easy: reuse the
same compiled artifact across models, and keep the application free of transport
code.

Usage::

    python -m app.serve --plan small=<variant>:<weights>:<manifest> \
                        --plan big=<variant>:<weights>:<manifest>
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import mskl_hub


@dataclass
class ModelService:
    """One model: a kernel handle, a plan, and a live session."""

    name: str
    kernel_dir: str | None
    weights: str
    manifest: str
    session: mskl_hub.Session | None = None
    stats: dict = field(default_factory=lambda: {"requests": 0, "tokens": 0, "seconds": 0.0})
    _plan_name: str | None = None
    _spec_hash: str | None = None

    @classmethod
    def parse(cls, spec: str) -> "ModelService":
        """``name=variant|weights|manifest``.

        ``|`` rather than ``:`` because a Windows path contains a colon, and a
        spec grammar that breaks on the developer's own machine is not a grammar.
        """
        if "=" not in spec:
            raise SystemExit(f"--plan wants name=variant|weights|manifest, got {spec!r}")
        name, rest = spec.split("=", 1)
        parts = rest.split("|")
        if len(parts) != 3:
            raise SystemExit(f"--plan wants name=variant|weights|manifest, got {spec!r}")
        variant, weights, manifest = parts
        return cls(name=name, kernel_dir=variant or None, weights=weights, manifest=manifest)

    def open(self) -> "ModelService":
        kernel = mskl_hub.get_mskl(local=self.kernel_dir) if self.kernel_dir else mskl_hub.get_mskl()
        self.session = mskl_hub.Session(kernel, weights=self.weights, manifest=self.manifest).open()
        self._plan_name = self.session.plan.name
        self._spec_hash = f"{self.session.plan.spec_hash:08x}"
        return self

    @property
    def plan(self) -> mskl_hub.ModelPlan:
        assert self.session is not None
        return self.session.plan

    def generate(self, ids, max_tokens: int) -> list[int]:
        assert self.session is not None
        t0 = time.perf_counter()
        out = self.session.generate(ids, max_tokens=max_tokens)
        dt = time.perf_counter() - t0
        self.stats["requests"] += 1
        self.stats["tokens"] += len(out)
        self.stats["seconds"] += dt
        return out

    def close(self):
        if self.session is not None:
            self.session.close()
            self.session = None

    def report(self) -> dict:
        s = self.stats
        return {
            "model": self.name,
            "plan": self._plan_name,
            "spec_hash": self._spec_hash,
            "requests": s["requests"],
            "tokens": s["tokens"],
            "tok_per_s": round(s["tokens"] / s["seconds"], 2) if s["seconds"] else 0.0,
        }


class Router:
    """The application layer: pick a model, keep sessions warm, report."""

    def __init__(self, services: list[ModelService]):
        self.services = {s.name: s for s in services}

    def __enter__(self):
        for s in self.services.values():
            s.open()
        return self

    def __exit__(self, *exc):
        for s in self.services.values():
            s.close()
        return False

    def run(self, model: str, ids, max_tokens: int = 8) -> list[int]:
        try:
            svc = self.services[model]
        except KeyError:
            raise SystemExit(f"no plan {model!r}; have {', '.join(self.services)}") from None
        return svc.generate(ids, max_tokens)

    def report(self) -> list[dict]:
        return [s.report() for s in self.services.values()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="append", required=True,
                    help="name=variant:weights:manifest (variant empty => the Hub)")
    ap.add_argument("--prompt", default="760,6511,314,9338,369")
    ap.add_argument("--max-tokens", type=int, default=8)
    args = ap.parse_args(argv)

    services = [ModelService.parse(p) for p in args.plan]
    ids = [int(t) for t in args.prompt.split(",")]
    with Router(services) as router:
        for svc in services:
            out = router.run(svc.name, ids, args.max_tokens)
            print(f"{svc.name:12s} {svc.plan.name:18s} -> {out}")
    for row in router.report():
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
