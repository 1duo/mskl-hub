"""Write the source record for a staged variant.

A published kernel must name every input that determined its bytes. For a
*staged* variant the image was built by an earlier revision of the consumer
tree, so the record points at that revision and at the deployed artifact it was
copied from, and it states plainly that this is a staging path rather than a
fresh cross-compile.

usage: python scripts/stage_build_record.py <variant dir> <model> <hexmo tree> <deployed dir>
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(repo), *args], check=True,
                              capture_output=True, text=True).stdout.strip()
    except Exception:
        return "unknown"


def main(argv: list[str]) -> int:
    if len(argv) != 5:
        print(__doc__, file=sys.stderr)
        return 2
    variant, model, hexmo, deployed = Path(argv[1]), argv[2], Path(argv[3]), Path(argv[4])
    plan = json.loads((variant / "mskl_gen" / "model_gen.json").read_text())
    skel = next(iter(sorted(p for p in variant.glob("lib*_skel.so"))), None)
    if skel is None:
        raise SystemExit(f"{variant} has no skel")
    staged = plan.get("staged_from", {})
    record = {
        "model": model,
        "device": "x_elite",
        "target": "v73",
        "spec_hash": plan["spec_hash"],
        "build_kind": "staged",
        "note": (
            "The DSP image was produced by an earlier cross-compile and copied from the"
            " deployed directory below; builds/build.py reproduces it on a Linux build host."
            " The plan is the generator output of the same revision, verified to reproduce"
            " the deployed layout byte-for-byte (scripts/plan_from_revision.py)."
        ),
        "kernel_source": "hexmo/kernels (MSKL submodule)",
        "kernel_commit": git(hexmo, "rev-parse", "HEAD"),
        "toolchain_commit": staged.get("revision", "unknown"),
        "hexagon_clang": "QuIC LLVM Hexagon Clang version 19.0.07 (deployed image)",
        "deployed_from": str(deployed),
        "outputs": {skel.name: sha256(skel)},
        "inputs": {},
    }
    for rel in ("mskl_gen/model_gen.json", "mskl_gen/model_gen.h"):
        p = variant / rel
        if p.is_file():
            record["inputs"][rel] = sha256(p)
    (variant / "BUILD.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {variant / 'BUILD.json'} (toolchain {record['toolchain_commit'][:9]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
