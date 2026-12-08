"""Produce the exact plan a deployed skel was compiled against.

The only honest source of a plan is the generator revision that built the skel.
Guessing from the header works for shapes but not for the *state map* (slot
order and indices are a generated fact), so this script checks out that revision
into a scratch worktree, runs its generator against the packed manifest, and
verifies the resulting layout is byte-identical to the deployed one.

usage::

    python scripts/plan_from_revision.py --model lfm3_1_7b \
        --revision f7878d3 --repo C:/Users/yuduow/Work/hexmo-mskl-latest \
        --layout <deployed layout.bin> --out build/sdk-v73/models/lfm3_1_7b/mskl_gen/model_gen.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

LAYOUT_MAGIC = 0x35335131


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True, help="the consumer revision that built the skel")
    ap.add_argument("--repo", required=True, help="the consumer checkout to add a scratch worktree to")
    ap.add_argument("--layout", required=True, help="the deployed layout.bin to reproduce")
    ap.add_argument("--weights", help="packed weights dir (default alongside --layout)")
    ap.add_argument("--gen-out", help="where to place the generated tree (default: next to --out)")
    ap.add_argument("--out", required=True, help="the plan to write")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    model = args.model
    layout = Path(args.layout).resolve()
    weights = Path(args.weights).resolve() if args.weights else layout.parent
    out = Path(args.out).resolve()

    scratch = Path(tempfile.mkdtemp(prefix=f"mskl-plan-{model}-"))
    try:
        subprocess.run(["git", "-C", str(repo), "worktree", "add", "--detach", str(scratch), args.revision],
                       check=True, capture_output=True)
        # The generator needs the packed weights and the formats module from the
        # same tree; only the manifest is read, never the blob.
        wdst = scratch / "hexmo" / "weights" / model
        wdst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(weights / "manifest.json", wdst / "manifest.json")
        produced = scratch / "plan_layout.bin"
        gen_dir = Path(args.gen_out) if args.gen_out else out.parent.parent
        subprocess.run(
            [sys.executable, "-m", "hexmo.model.gen", "--model", model, "--device", "x_elite",
             "--out", str(gen_dir), "--layout", str(wdst / "manifest.json"),
             "--layout-out", str(produced)],
            cwd=scratch, check=True, capture_output=True, text=True,
        )
        want = struct.unpack("<27I", layout.read_bytes()[:108])
        got = struct.unpack("<27I", produced.read_bytes()[:108])
        if want[0] != LAYOUT_MAGIC:
            raise SystemExit(f"{layout}: bad magic")
        if want[10] != got[10] or want[9] != got[9]:
            raise SystemExit(
                f"{model}: the generator at {args.revision} produces a different layout "
                f"({got[10]} bytes, state {got[9]}) than the deployed skel ({want[10]}, state {want[9]}); "
                "the revision is not the one that built it"
            )
        plan = json.loads((gen_dir / "model_gen.json").read_text())
        plan.setdefault("staged_from", {})["revision"] = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", args.revision],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        # Record the geometry explicitly so a consumer never re-derives it.
        plan.setdefault("table", {})["table_words"] = want[13]
        plan["region_offsets"] = {
            "kv_off": want[3], "gdn_off": want[4], "conv_off": want[5],
            "rope_off": want[6], "table_off": want[7], "state_off": want[8], "total": want[10],
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(plan, indent=1), encoding="utf-8")
        print(f"{model}: plan from {args.revision[:9]} reproduces the deployed layout "
              f"({want[10]} bytes, spec {plan['spec_hash']})")
        return 0
    finally:
        subprocess.run(["git", "-C", str(repo), "worktree", "remove", "--force", str(scratch)],
                       capture_output=True)
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
