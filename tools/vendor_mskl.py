"""Vendor the MSKL kernel sources into ``mskl/`` with a provenance record.

The kernel library has its own history on an internal host; this repository is
the distribution. Vendoring (rather than a submodule) keeps clones working from
the public namespace while still pinning exactly which sources were packaged.

usage: python tools/vendor_mskl.py --repo <checkout> [--commit <sha>] [--ref <ref>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "mskl"

# Flat kernel modules plus the contract. Everything else in the MSKL tree is a
# consumer artifact (device-specific records, host-side tooling) or a CI pin.
COPY_DIRS = ("abi", "port", "contracts")
COPY_FILES = ("manifest.toml", "tune_defaults.mojo.in", "KERNEL_ABI.md", "AUTHORING.md",
              "VALIDATION.md", "provenance.json")
COPY_GLOBS = ("*.mojo",)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_hash(root: Path) -> tuple[int, str]:
    """(file count, digest) over the vendored sources, excluding the record itself."""
    items = [
        f"{p.relative_to(root).as_posix()} {sha256_file(p)}"
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts and p.name != VENDOR_RECORD
    ]
    return len(items), hashlib.sha256("\n".join(items).encode()).hexdigest()


#: Deliberately not ``PROVENANCE.json``: the MSKL tree ships its own
#: ``provenance.json``, and on a case-insensitive filesystem the two names are
#: the same file.
VENDOR_RECORD = "VENDORED.json"


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--commit", help="commit to vendor (default HEAD of --ref or the checkout)")
    ap.add_argument("--ref", default="HEAD")
    args = ap.parse_args(argv)

    repo = args.repo.resolve()
    commit = args.commit or git(repo, "rev-parse", args.ref)
    if DEST.exists():
        for p in DEST.iterdir():
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
    DEST.mkdir(parents=True, exist_ok=True)

    # Copy from a pristine export of the commit, not the working tree: vendoring
    # a dirty checkout silently packages someone's uncommitted experiment.
    export = ROOT / ".mskl-export"
    if export.exists():
        shutil.rmtree(export)
    export.mkdir()
    tar = ROOT / ".mskl-export.tar"
    with open(tar, "wb") as fh:
        subprocess.run(["git", "-C", str(repo), "archive", commit], check=True, stdout=fh)
    subprocess.run(["tar", "-xf", str(tar), "-C", str(export)], check=True)
    tar.unlink()

    copied = 0
    for d in COPY_DIRS:
        src = export / d
        if src.is_dir():
            shutil.copytree(src, DEST / d)
            copied += sum(1 for _ in src.rglob("*") if _.is_file())
    for f in COPY_FILES:
        src = export / f
        if src.is_file():
            shutil.copy2(src, DEST / f)
            copied += 1
    for pattern in COPY_GLOBS:
        for src in sorted(export.glob(pattern)):
            shutil.copy2(src, DEST / src.name)
            copied += 1
    readme = export / "README.md"
    if readme.is_file():
        shutil.copy2(readme, DEST / "README.md")
        copied += 1
    shutil.rmtree(export)

    files, digest = tree_hash(DEST)
    abi = 0
    manifest = DEST / "manifest.toml"
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.startswith("abi ="):
                abi = int(line.split("=", 1)[1].strip())
                break
    record = {
        "upstream": git(repo, "remote", "get-url", "origin"),
        "commit": commit,
        "commit_subject": git(repo, "log", "-1", "--format=%s", commit),
        "commit_date": git(repo, "log", "-1", "--format=%cI", commit),
        "branch": git(repo, "rev-parse", "--abbrev-ref", args.ref) if args.ref != "HEAD" else "HEAD",
        "abi": abi,
        "files": files,
        "sha256": digest,
    }
    (DEST / VENDOR_RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"vendored {files} files from {commit[:9]} ({record['commit_subject'][:60]})")
    print(f"  tree sha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
