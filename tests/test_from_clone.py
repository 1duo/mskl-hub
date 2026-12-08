"""End-to-end from a clean clone: the contract a user actually gets.

Run from a fresh checkout of the published repository. It does not use the
author's build directory: it stages a variant from the local device artifacts
(scripts/stage_variant.ps1), packages it, then loads it with the Hub's own
loader and runs the reference prompt.

This is the script to run when you want to know whether the repository is
self-sufficient, rather than whether one machine's build directory works.

usage: python tests/test_from_clone.py --hexmo <consumer tree> --models <deployed models root>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hexmo", required=True, help="consumer tree with hexmo/{gen,weights,ref}")
    ap.add_argument("--models", required=True, help="deployed models root (…/models)")
    ap.add_argument("--model", default="qwen3_5_0_8b")
    ap.add_argument("--tokens", type=int, default=16)
    args = ap.parse_args()

    hexmo, models, model = Path(args.hexmo), Path(args.models), args.model
    variant = ROOT / "build" / "sdk-v73"
    print(f"== stage {model} from {models / model / 'skel'}")
    subprocess.run(["pwsh", "-NoLogo", "-File", str(ROOT / "scripts" / "stage_variant.ps1"),
                    "-Out", str(variant), "-Hexmo", str(hexmo), "-Deployed", str(models / model / "skel"),
                    "-Weights", str(hexmo / "hexmo" / "weights" / model),
                    "-Gen", str(hexmo / "hexmo" / "gen" / model)], check=True, stdout=subprocess.DEVNULL)
    print(f"== package")
    subprocess.run([sys.executable, str(ROOT / "builds" / "package.py"), "--variant", str(variant),
                    "--skel", "libhexmo_skel.so", "--catalog", "libhexmo.cat"], check=True,
                   stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "stage_build_record.py"), str(variant), model,
                    str(hexmo), str(models / model / "skel")], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, str(ROOT / "builds" / "package.py"), "--variant", str(variant),
                    "--skel", "libhexmo_skel.so", "--catalog", "libhexmo.cat"], check=True,
                   stdout=subprocess.DEVNULL)

    print("== load with the Hub loader")
    sys.path.insert(0, str(ROOT))
    from kernels import get_local_kernel  # noqa: PLC0415

    module = get_local_kernel(variant.resolve())
    print(f"   {module.__name__} {module.__version__}  ({len(module.__all__)} symbols)")

    print("== run")
    kernel = module.get_mskl(local=variant)
    weights = hexmo / "hexmo" / "weights" / model / "weights.hexmo.bin"
    manifest = hexmo / "hexmo" / "weights" / model / "manifest.json"
    prompt = json.loads((hexmo / "hexmo" / "ref" / model / "prompt_ids.json").read_text())
    want = json.loads((hexmo / "hexmo" / "ref" / model / "greedy.json").read_text())[: args.tokens]
    with module.Session(kernel, weights=weights, manifest=manifest) as s:
        got = s.generate(prompt, max_tokens=args.tokens)
        plan = s.plan
    ok = got == want
    meta = kernel.variant.metadata["mskl"]
    print(f"   plan   abi {meta['kernel_abi']}, spec {plan.spec_hash:08x}, image {kernel.skel.name}")
    print(f"   tokens {got}")
    print(f"   want   {want}")
    print(f"   {'MATCH' if ok else 'MISMATCH'}  ({sum(a == b for a, b in zip(got, want))}/{len(want)})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
