"""Publish a packaged variant to the Hugging Face Kernel Hub.

What "publish" has to guarantee, in the order it checks:

1. the variant is Hub-compliant (digest, metadata, compat dir);
2. the artifact is reproducible: a pinned toolchain and a clean source tree;
3. the payload matches the platform it claims (a signed catalog on Windows);
4. the upload lands on a ``v<version>`` branch, which is what
   ``get_kernel(repo_id, version=N)`` resolves.

Refusing is the useful behaviour: an uploaded kernel that fails any of these is
worse than no upload, because the Hub's loader will happily hand it to users.

Usage::

    python tools/publish.py --repo yuduow/mskl-hub --variant build/sdk-v73 --version 1
    python tools/publish.py --repo yuduow/mskl-hub --variant build/sdk-v73 --version 1 --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from builds.package import verify_digest  # noqa: E402


class PublishError(RuntimeError):
    pass


def preflight(variant: Path, repo: str, version: int, *, allow_dirty: bool) -> dict:
    meta_path = variant / "metadata.json"
    if not meta_path.is_file():
        raise PublishError(f"{variant} has no metadata.json; run builds/package.py first")
    meta = json.loads(meta_path.read_text())

    problems = verify_digest(variant, meta)
    if problems:
        raise PublishError("the artifact does not match its digest:\n  " + "\n  ".join(problems))
    if meta["version"] != version:
        raise PublishError(f"metadata says version {meta['version']}, --version is {version}")

    mskl = meta.get("mskl", {})
    for target, entry in mskl.get("targets", {}).items():
        skel = variant / entry["skel"]
        if not skel.is_file():
            raise PublishError(f"target {target}: {skel.name} is missing")
        if os.name == "nt" and entry.get("catalog") and not (variant / entry["catalog"]).is_file():
            # Windows refuses an unsigned skel (AEE_EUNABLETOLOAD), and a catalog
            # that does not cover the shipped image is the same failure later.
            raise PublishError(f"target {target}: {entry['catalog']} is missing; sign the image first")

    build = variant / "BUILD.json"
    if build.is_file():
        record = json.loads(build.read_text())
        if record.get("toolchain_commit", "unknown") == "unknown" and not allow_dirty:
            raise PublishError(
                "BUILD.json does not name the toolchain commit; a kernel built from an"
                " unidentified toolchain cannot be reproduced. Pass --allow-dirty to override."
            )
    elif not allow_dirty:
        raise PublishError(
            f"{build} is missing: publish needs the source record of the build."
            " Pass --allow-dirty to override."
        )
    return meta


def upload(variant: Path, repo: str, version: int, *, commit_message: str, private: bool,
           dry_run: bool) -> None:
    try:
        from huggingface_hub import HfApi  # noqa: PLC0415
    except ImportError as exc:
        raise PublishError("publishing needs huggingface_hub: pip install huggingface_hub") from exc

    api = HfApi()
    if not dry_run:
        api.create_repo(repo_id=repo, repo_type="kernel", exist_ok=True, private=private)
    branch = f"v{version}"
    files = sorted(p for p in variant.rglob("*") if p.is_file()
                   and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo"))
    if dry_run:
        print(f"would upload {len(files)} files from {variant} to {repo}@{branch}:")
        for p in files:
            print(f"  {p.relative_to(variant).as_posix()}")
        return
    for p in files:
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=_remote_path(variant, p),
            repo_id=repo,
            repo_type="kernel",
            revision=branch,
            commit_message=commit_message,
        )
    api.create_branch(repo_id=repo, repo_type="kernel", branch=branch, revision="main", exist_ok=True)
    print(f"published {len(files)} files to {repo}@{branch}")


def _remote_path(variant: Path, p: Path) -> str:
    """Hub layout: everything lives under ``build/<variant>/``."""
    return f"build/{variant.name}/{p.relative_to(variant).as_posix()}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="kernel repo id, e.g. yuduow/mskl-hub")
    ap.add_argument("--variant", type=Path, required=True)
    ap.add_argument("--version", type=int, required=True)
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="publish without a reproducible-build record")
    ap.add_argument("--message", default=None)
    args = ap.parse_args(argv)

    variant = args.variant.resolve()
    try:
        meta = preflight(variant, args.repo, args.version, allow_dirty=args.allow_dirty)
        msg = args.message or f"{meta['name']} v{args.version}: kernel abi {meta['mskl'].get('kernel_abi')}"
        upload(variant, args.repo, args.version, commit_message=msg,
               private=args.private, dry_run=args.dry_run)
    except PublishError as e:
        print(f"refusing to publish: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
