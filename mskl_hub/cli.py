"""The `mskl_hub` command line: the standardized way to inspect and run a variant.

Commands mirror what a consumer needs in order, and each one is also an import:

    mskl_hub info    <repo|dir>     what this variant is, and whether it fits
    mskl_hub verify  <repo|dir>     digest, metadata contract, exported API
    mskl_hub plan    <repo|dir>     the model plan the skel was compiled against
    mskl_hub run     <repo|dir>     generate tokens (the e2e path)
    mskl_hub bench   <repo|dir>     ms/token and tok/s over N decode steps
    mskl_hub compose <repo|dir>     show the application-layer composition

`<repo|dir>` is either a Hub repo id (`yuduow/mskl-hub`) or a local variant
directory (`build/sdk-v73`). `--hub` forces the Hub path.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__
from .kernel import DEFAULT_REPO, DEFAULT_VERSION, get_mskl, find_variant
from .model import ModelPlan, PlanError, arena_layout, build_table
from .runtime import TransportError, dsp_info, host_target
from .session import Session, SessionError, load_plan


def _kernel(args):
    if args.hub:
        return get_mskl(args.target if args.target != str(DEFAULT_REPO) else args.repo,
                        version=args.version, arch=args.arch)
    p = Path(args.target)
    if p.is_dir():
        return get_mskl(local=p, arch=args.arch)
    return get_mskl(args.target, version=args.version, arch=args.arch)


def cmd_info(args) -> int:
    k = _kernel(args)
    v = k.variant
    print(f"name        {k.name}")
    print(f"version     {k.version}")
    print(f"kernel abi  {k.kernel_abi}")
    print(f"variant     {v.variant}")
    print(f"target      {k.target}   (archs: {', '.join(k.archs) or '-'})")
    print(f"repo        {k.repo_id}")
    print(f"dir         {k.skel_dir}")
    print(f"payload     {'yes' if k.has_payload else 'no (shim)'} -> {v.skel.name}")
    print(f"host        {host_target()}")
    mskl = v.metadata.get("mskl", {})
    if mskl.get("hexagon"):
        h = mskl["hexagon"]
        print(f"hexagon     VTCM {h.get('vtcm_mb', '?')} MiB, HVX {h.get('hvx_128b', '?')} x 128B")
    try:
        plan = load_plan(k)
        print(f"plan        {plan.name}: {plan.n_layers} layers ({plan.n_attn} attn, {plan.n_gdn} gdn),"
              f" ctx {plan.ctx}, vocab {plan.vocab}")
        print(f"spec hash   {plan.spec_hash:08x}")
    except SessionError as e:
        print(f"plan        unavailable: {e}")
    return 0


def cmd_verify(args) -> int:
    from builds.package import verify_digest  # noqa: PLC0415 -- repo tool, not shipped

    k = _kernel(args)
    meta = k.variant.metadata
    problems = verify_digest(k.skel_dir, meta)
    exported = getattr(__import__(k.variant.name if False else k._module.__name__), "__all__", ())
    if not exported:
        problems.append("the variant's module exports no __all__")
    try:
        load_plan(k)
    except SessionError as e:
        problems.append(str(e))
    if k.has_payload and not (k.skel_dir / "mskl_gen" / "model_gen.json").is_file():
        problems.append("payload without a shipped plan (mskl_gen/model_gen.json)")
    for p in problems:
        print(f"FAIL  {p}")
    if not problems:
        print(f"OK    {k.skel_dir.name}: digest covers {len(meta.get('digest', {}).get('files', {}))} files;"
              f" {len(exported)} public symbols")
    return 1 if problems else 0


def cmd_plan(args) -> int:
    k = _kernel(args)
    plan = load_plan(k)
    print(json.dumps({
        "name": plan.name,
        "spec_hash": f"{plan.spec_hash:08x}",
        "layers": plan.n_layers,
        "n_attn": plan.n_attn,
        "n_gdn": plan.n_gdn,
        "ctx": plan.ctx,
        "vocab": plan.vocab,
        "hidden": plan.hidden,
        "inter": plan.inter,
        "state_bytes": plan.state_bytes,
        "table_words": plan.table_words,
        "pf_row_floats": plan.pf_row_floats,
        "target": k.target,
    }, indent=2))
    return 0


def cmd_run(args) -> int:
    k = _kernel(args)
    s = Session(k, weights=args.weights, manifest=args.manifest,
                domain=args.domain, session_id=args.session_id)
    s.open()
    try:
        prompt = [int(t) for t in args.prompt.split(",")] if args.prompt else None
        if prompt is None:
            raise SystemExit("--prompt is required (comma-separated token ids)")
        out = s.generate(prompt, max_tokens=args.max_tokens, stop=set(args.stop or ()))
        print("prompt  ", prompt)
        print("generated", out)
        if args.expect:
            want = [int(t) for t in args.expect.split(",")]
            ok = out[: len(want)] == want
            print("match   ", ok, f"({len(want)} reference tokens)")
            return 0 if ok else 1
    finally:
        s.close()
    return 0


def cmd_bench(args) -> int:
    k = _kernel(args)
    s = Session(k, weights=args.weights, manifest=args.manifest,
                domain=args.domain, session_id=args.session_id)
    s.open()
    try:
        prompt = [int(t) for t in args.prompt.split(",")] if args.prompt else [760, 6511, 314, 9338, 369]
        t0 = time.perf_counter()
        tok = s.prefill(prompt).token
        prefill = time.perf_counter() - t0
        for _ in range(args.warmup):
            tok = s.decode(tok).token
        t0 = time.perf_counter()
        for _ in range(args.tokens):
            tok = s.decode(tok).token
        dt = time.perf_counter() - t0
        per = dt / args.tokens
        print(json.dumps({
            "model": s.plan.name,
            "target": k.target,
            "prompt_tokens": len(prompt),
            "prefill_ms": round(prefill / len(prompt) * 1e3, 3),
            "decode_tokens": args.tokens,
            "ms_per_token": round(per * 1e3, 3),
            "tokens_per_second": round(1 / per, 2),
        }, indent=2))
    finally:
        s.close()
    return 0


def cmd_compose(args) -> int:
    """Show the application layer: what a consumer composes, in order."""
    k = _kernel(args)
    plan = load_plan(k)
    print("1. resolve a kernel        %s v%d -> %r" % (k.repo_id, k.version, k))
    print("2. take its plan          %s  spec %08x  (%d layers)" % (plan.name, plan.spec_hash, plan.n_layers))
    print("3. pick a device target   %s  -> %s" % (k.target, k.skel))
    if args.manifest and args.weights:
        man = json.loads(Path(args.manifest).read_text())
        table, wbytes = build_table(plan, man)
        lay = arena_layout(plan, wbytes)
        print("4. build the arena        %.1f MiB total = %.1f MiB weights + %.1f MiB state"
              % (lay.total / 2**20, lay.weights_bytes / 2**20, (lay.total - lay.weights_bytes) / 2**20))
        print("5. run                    Session(...).generate(...)   -> next-token ids")
    else:
        print("4. build the arena        (pass --weights and --manifest to show the layout)")
    return 0


def cmd_variants(args) -> int:
    root = Path(args.target)
    v = find_variant(root, arch=args.arch)
    print(json.dumps({"selected": v.variant, "target": v.target, "archs": list(v.archs),
                      "metadata": {k: v.metadata[k] for k in ("name", "id", "version", "license")}}, indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mskl_hub", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"mskl_hub {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("target", nargs="?", default=str(DEFAULT_REPO),
                       help="a Hub repo id or a local variant directory")
        p.add_argument("--repo", default=DEFAULT_REPO)
        p.add_argument("--version", type=int, default=DEFAULT_VERSION, dest="version_",
                       help="kernel version on the Hub")
        p.add_argument("--hub", action="store_true", help="resolve through the Hub even if a path exists")
        p.add_argument("--arch", help="Hexagon target to require (v73, v81, v85)")

    p = sub.add_parser("info", help="what this variant is")
    common(p); p.set_defaults(func=cmd_info)
    p = sub.add_parser("verify", help="digest + metadata + API contract")
    common(p); p.set_defaults(func=cmd_verify)
    p = sub.add_parser("plan", help="the plan the skel was compiled against")
    common(p); p.set_defaults(func=cmd_plan)
    p = sub.add_parser("variants", help="which variant a directory resolves to")
    common(p); p.set_defaults(func=cmd_variants)
    p = sub.add_parser("run", help="generate tokens")
    common(p)
    p.add_argument("--weights", required=True, help="packed arena (weights.hexmo.bin)")
    p.add_argument("--manifest", required=True, help="packed weight manifest.json")
    p.add_argument("--prompt", help="comma-separated token ids")
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument("--expect", help="comma-separated reference token ids to compare")
    p.add_argument("--stop", type=int, nargs="*", default=())
    p.add_argument("--domain")
    p.add_argument("--session-id", type=int)
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("bench", help="ms/token over N decode steps")
    common(p)
    p.add_argument("--weights", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--prompt")
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--domain")
    p.add_argument("--session-id", type=int)
    p.set_defaults(func=cmd_bench)
    p = sub.add_parser("compose", help="show the composition steps")
    common(p)
    p.add_argument("--weights")
    p.add_argument("--manifest")
    p.set_defaults(func=cmd_compose)

    args = ap.parse_args(argv)
    # `--version` is both a global flag and a per-command option; keep the
    # subcommand's value when present.
    if getattr(args, "version_", None) is not None:
        args.version = args.version_
    try:
        return args.func(args)
    except (SessionError, PlanError, TransportError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
