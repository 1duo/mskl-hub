"""Register a staged model under a variant's ``models/`` directory.

A Hub kernel is one artifact, but a *family* of kernels wants to ship several
model plans with it: the engine is identical, only the generated constants and
the image differ. The variant therefore carries:

    build/sdk-v73/metadata.json          the kernel's identity
    build/sdk-v73/mskl_gen/              the default model's plan (required)
    build/sdk-v73/models/<name>/         additional plans, each with its own .so

and ``metadata.mskl.models`` lists them so a consumer can select before opening.

usage: python scripts/add_model.py <variant dir> <model name>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    variant, model = Path(argv[1]), argv[2]
    root = variant / "models" / model
    plan = root / "mskl_gen" / "model_gen.json"
    if not plan.is_file():
        raise SystemExit(f"{plan} missing; run stage_model.ps1 first")
    meta_path = variant / "metadata.json"
    if not meta_path.is_file():
        raise SystemExit(f"{meta_path} missing; package the variant first")
    meta = json.loads(meta_path.read_text())
    mskl = meta.setdefault("mskl", {})
    models = mskl.setdefault("models", {})
    info = json.loads(plan.read_text())
    skel = next(iter(sorted(root.glob("lib*_skel.so"))), None)
    if skel is None:
        raise SystemExit(f"{root} has no skel")
    models[model] = {
        "plan": f"models/{model}/mskl_gen/model_gen.json",
        "skel": f"models/{model}/{skel.name}",
        "catalog": f"models/{model}/libhexmo.cat" if (root / "libhexmo.cat").is_file() else None,
        "spec_hash": info["spec_hash"],
        "layers": len(info["layers"]),
        "ctx": info["ctx"],
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"registered {model} under {variant}: spec {info['spec_hash']}, skel {skel.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
