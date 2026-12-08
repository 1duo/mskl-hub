"""Verify that the vendored MSKL tree still matches its provenance record.

The check is the point of vendoring: a kernel source change must show up as a
diff in two places (the sources and `PROVENANCE.json`), never silently.

usage: python tools/check_mskl.py [--repo <mskl checkout>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "mskl"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_hash(root: Path) -> tuple[int, str]:
    items = [
        f"{p.relative_to(root).as_posix()} {sha256_file(p)}"
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts and p.name != "VENDORED.json"
    ]
    return len(items), hashlib.sha256("\n".join(items).encode()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, help="also compare against a live checkout")
    ap.add_argument("--ref", default="HEAD")
    args = ap.parse_args(argv)

    record_path = DEST / "VENDORED.json"
    if not record_path.is_file():
        print(f"FAIL  {record_path} is missing")
        return 1
    record = json.loads(record_path.read_text())
    files, digest = tree_hash(DEST)
    ok = True
    if files != record["files"]:
        print(f"FAIL  {files} vendored files, provenance says {record['files']}")
        ok = False
    if digest != record["sha256"]:
        print(f"FAIL  tree digest {digest} != provenance {record['sha256']}")
        ok = False
    if ok:
        print(f"OK    mskl/ matches {record['commit'][:9]} "
              f"({record['files']} files, abi {record['abi']})")

    if args.repo:
        import subprocess

        live = subprocess.run(["git", "-C", str(args.repo), "rev-parse", args.ref],
                              capture_output=True, text=True, check=True).stdout.strip()
        if live != record["commit"]:
            print(f"NOTE  {args.repo} is at {live[:9]}, vendored is {record['commit'][:9]}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
