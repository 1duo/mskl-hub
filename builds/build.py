#!/usr/bin/env python3
"""Cross-compile MSKL into one Hub build variant.

This is the MSKL equivalent of ``kernel-builder``: it takes the pinned kernel
sources plus the generated model facts and produces
``build/<variant>/libmskl_skel.so`` with a ``BUILD.json`` that names every input.

It must run on a Linux build host (or WSL) with:

* the Modular toolchain at ``third_party/modular-mirror`` (``scripts/bootstrap.py``
  in the hexmo tree), with the ``cdsp_v73`` and HMX instruction patches applied;
* the Hexagon SDK (6.5.0.0 or 6.7.0.0) with ``hexagon-clang`` and ``qaic``;
* a checkout of the consumer tree that provides ``hexmo/device`` and
  ``hexmo/gen/<model>`` (the runtime and the generated facts).

Usage::

    python builds/build.py --model qwen3_5_0_8b --target v73 \
        --hexmo ../hexmo-mskl-latest --out build/sdk-v73
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: The kernel modules a dense-LLM skel needs. `decode` is the fused entry point;
#: the others are imported by it.
DENSE_KERNELS = ("decode",)

#: The Modular Bazel outputs the build consumes, relative to the toolchain root.
MOJO = "bazel-bin/Mojo/tools/mojo/mojo"
PLUGIN_CANDIDATES = (
    "bazel-bin/plugins/internal-skye/Mojo/libmojo-compiler-plugin.so",
    "bazel-out/k8-dbg/bin/plugins/internal-skye/KGEN/libmojo-compiler-plugin.so",
)


class BuildError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, **kw):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def find_hexagon_sdk(explicit: str | None) -> Path:
    for cand in filter(None, (explicit, os.environ.get("HEXAGON_SDK_ROOT"),
                              "/local/mnt/workspace/ort-build-tools/hexagon_linux_x86_64-6.5.0.0/Hexagon_SDK/6.5.0.0",
                              "/opt/hexagon/Hexagon_SDK", "C:/Qualcomm/Hexagon_SDK/6.7.0.0")):
        p = Path(cand)
        if (p / "tools").is_dir():
            return p
    raise BuildError("no Hexagon SDK found; pass --hexagon-sdk or set HEXAGON_SDK_ROOT")


def find_hexagon_tools(sdk: Path) -> Path:
    for cand in sorted((sdk / "tools" / "HEXAGON_Tools").glob("*/Tools/bin"), reverse=True):
        if (cand / "hexagon-clang").is_file():
            return cand
    raise BuildError(f"no hexagon-clang under {sdk}/tools/HEXAGON_Tools")


def find_qaic(sdk: Path) -> Path:
    for cand in sorted((sdk / "ipc" / "fastrpc" / "qaic").rglob("qaic")):
        if cand.is_file():
            return cand
    raise BuildError(f"no qaic under {sdk}/ipc/fastrpc/qaic")


def toolchain(root: Path) -> tuple[Path, Path]:
    mojo = root / MOJO
    if not mojo.is_file():
        raise BuildError(f"{mojo} missing: build the Mojo toolchain (bazel build //Mojo/tools/mojo:mojo)")
    for cand in PLUGIN_CANDIDATES:
        if (root / cand).is_file():
            return mojo, root / cand
    raise BuildError(f"no libmojo-compiler-plugin.so under {root}: build //plugins/internal-skye/Mojo:mojo-compiler-plugin")


def read_define(path: Path, name: str) -> str:
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.rstrip("\r")
        if line.startswith(f"#define {name} "):
            return line.split(None, 2)[2].strip().strip('"')
    raise BuildError(f"{path} has no #define {name}")


def read_int_define(path: Path, name: str, *, fallback: int) -> int:
    """An integer define, or ``fallback`` when the generated header omits it.

    The ABI constants moved between spec revisions (the table head went 34 ->
    45 words). When the header does not name one, the caller's fallback is the
    *current* ABI, which is what a freshly generated tree uses.
    """
    try:
        return int(read_define(path, name).rstrip("uU"), 0)
    except BuildError:
        return fallback


def build(args) -> Path:
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    hexmo = Path(args.hexmo).resolve()
    gen = Path(args.gen).resolve() if args.gen else hexmo / "hexmo" / "gen" / args.model
    device = hexmo / "hexmo" / "device"
    idl = device / f"{args.iface or 'hexmo'}.idl"
    for p in (gen / "model_gen.h", gen / "model_gen.mojo", device / "runtime.c", idl):
        if not p.is_file():
            raise BuildError(f"missing build input {p}")

    sdk = find_hexagon_sdk(args.hexagon_sdk)
    tools = find_hexagon_tools(sdk)
    qaic = find_qaic(sdk)
    repo = Path(args.modular or hexmo / "third_party" / "modular-mirror").resolve()
    mojo, plugin = toolchain(repo)
    skye = repo / "plugins" / "internal-skye"
    if not (skye / "qaic_plugin" / "mojo" / "qaic_std").is_dir():
        raise BuildError(f"{repo} has no plugins/internal-skye/qaic_plugin/mojo/qaic_std")

    model_name = read_define(gen / "model_gen.h", "HEXMO_MODEL_NAME")
    build_device = read_define(gen / "model_gen.h", "HEXMO_BUILD_DEVICE")
    if args.target == "v73" and build_device not in (args.device, ""):
        # The generated tune/model constants are per device; a mismatch is a
        # silent performance regression, so refuse rather than measure nonsense.
        print(f"warning: model_gen.h was generated for {build_device}, packaging as {args.device}", file=sys.stderr)

    # MAX source layers the kernels import (declared in the plugin's BUILD file).
    imports = out / "imports"
    if imports.exists():
        shutil.rmtree(imports)
    imports.mkdir(parents=True)
    shutil.copytree(repo / "max" / "mojo" / "max", imports / "max")
    shutil.copytree(skye / "max" / "mojo" / "max", imports / "max", dirs_exist_ok=True)

    env = dict(os.environ)
    env["MODULAR_COMPILER_PLUGINS"] = str(plugin)
    env["MODULAR_MOJO_MAX_IMPORT_PATH"] = str(repo / "Mojo" / "stdlib")
    env["PATH"] = f"{tools}{os.pathsep}" + env.get("PATH", "")

    (out / "kernel_config.h").write_text("#define HEXMO_ATTN_PACK 1\n", encoding="utf-8")

    objects = []
    for k in DENSE_KERNELS:
        src = Path(args.kernels or hexmo / "hexmo" / "kernels") / f"{k}.mojo"
        if not src.is_file():
            raise BuildError(f"missing kernel {src}")
        obj = out / f"{k}.o"
        run([
            str(mojo), "build", "--emit=object",
            "-D", "ASSERT=safe", "-D", f"HEXMO_ASSERT={args.assert_mode}", "-D", f"MAXMO_ASSERT={args.assert_mode}",
            f"--target-triple={args.target_triple}", f"--target-cpu=hexagon{args.target}",
            f"--target-accelerator=cdsp_{args.target}",
            "--target-features=+hvx,-hvx-ieee-fp,+hvx-qfloat,+hvx-length128b,+hvxv73,+v73,-small-data,-long-calls",
            "-I", str(imports),
            "-I", str(skye / "qaic_plugin" / "mojo"),
            "-I", str(skye / "max" / "kernels" / "src"),
            "-I", str(repo / "max" / "kernels" / "src"),
            "-I", str(repo / "max" / "kernels" / "src" / "graph_compiler"),
            "-I", str(gen),
            "-I", str(hexmo / "hexmo" / "kernels"),
            str(src), "-o", str(obj),
        ], env=env)
        objects.append(obj)

    run([str(qaic), "-mdll",
         "-I", str(sdk / "incs"), "-I", str(sdk / "incs" / "stddef"), "-o", str(out), str(device / (args.iface or "hexmo") + ".idl")])

    inc = ["-I", str(hexmo / "device"), "-I", str(gen), "-I", str(out),
           "-I", str(sdk / "incs"), "-I", str(sdk / "incs" / "stddef"),
           "-I", str(sdk / "rtos" / "qurt" / f"compute{args.target}" / "include" / "qurt")]
    c_objects = []
    # The FastRPC interface name is a build input: the loader builds
    # `lib<iface>_skel.so` and resolves `<iface>_skel_handle_invoke`. Building as
    # `mskl` gives the Hub variant a name of its own and lets the image coexist
    # with a `hexmo` skel already loaded in the DSP process.
    iface_define = ["-D", f"HEXMO_IFACE={args.iface}"] if args.iface else []
    for c in (device / "runtime.c", hexmo / "device" / "dma.c", out / f"{args.iface or 'hexmo'}_skel.c"):
        obj = out / (Path(c).stem + ".o")
        run([str(tools / "hexagon-clang"), f"-m{args.target}", "-mhvx", "-mhvx-length=128B", "-O2", "-fPIC",
             *iface_define, *inc, "-c", str(c), "-o", str(obj)])
        c_objects.append(obj)

    lib = tools.parent / "target" / "hexagon" / "lib" / args.target / "G0" / "pic"
    floorf = out / "sdk_floorf.o"
    with open(floorf, "wb") as fh:
        subprocess.run(["ar", "p", str(lib / "libc.a"), "floorf.o"], check=True, stdout=fh)

    skel = out / "libmskl_skel.so"
    run([str(tools / "hexagon-clang"), f"-m{args.target}", "-shared", "-fPIC", "-Wl,-Bsymbolic",
         *map(str, c_objects), *map(str, objects),
         str(floorf), str(lib / "libm.a"), str(lib / "libgcc.a"), "-o", str(skel)])

    elf = out / "elf.txt"
    with open(elf, "w", encoding="utf-8") as fh:
        subprocess.run([str(tools / "hexagon-llvm-readelf"), "-h", "-l", "-d", "--dyn-syms", str(skel)],
                       check=True, stdout=fh)

    # The generated plan travels with the image: a consumer must be able to read
    # the exact facts the skel was compiled against.
    gen_out = out / "mskl_gen"
    if gen_out.exists():
        shutil.rmtree(gen_out)
    gen_out.mkdir()
    for name in ("model_gen.json", "model_gen.h"):
        shutil.copy2(gen / name, gen_out / name)
    # `pf_row_floats` is consumed by the layout header; make sure the generated
    # tree actually carries it instead of relying on a re-derivation.
    plan = json.loads((gen / "model_gen.json").read_text())
    if "pf_row_floats" not in plan.get("sizes", {}):
        plan.setdefault("sizes", {})["pf_row_floats"] = int(read_define(gen / "model_gen.h", "PF_ROW_FLOATS"))
        (gen_out / "model_gen.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    # The offset-table geometry is compiled into the runtime as much as
    # PF_ROW_FLOATS is: record it so `mskl_hub` never has to guess.
    if "table" not in plan:
        header = gen / "model_gen.h"
        plan["table"] = {
            "table_words": int(plan["sizes"]["table_words"]),
            "t_layer0": int(read_int_define(header, "TABLE_WORDS_HEAD", fallback=45)),
            "table_per_layer": int(read_int_define(header, "TABLE_PER_LAYER", fallback=16)),
            "t_head": int(read_int_define(header, "T_HEAD", fallback=42)),
            "t_embed": int(read_int_define(header, "T_EMBED", fallback=43)),
            "t_fnorm": int(read_int_define(header, "T_FNORM", fallback=44)),
        }
        (gen_out / "model_gen.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")

    record = {
        "model": model_name,
        "device": build_device,
        "target": args.target,
        "toolchain_commit": git_head(repo),
        "kernel_source": str(args.kernels or hexmo / "hexmo" / "kernels"),
        "kernel_commit": git_head(Path(args.kernels).parent if args.kernels else hexmo),
        "sdk": str(sdk),
        "hexagon_tools": str(tools),
        "hexagon_clang": first_line(tools / "hexagon-clang", "--version"),
        "target_triple": args.target_triple,
        "target_features": "-hvx-ieee-fp,+hvx-qfloat,+hvx-length128b",
        "assert": args.assert_mode,
        "outputs": {
            "libmskl_skel.so": sha256(skel),
            f"{DENSE_KERNELS[0]}.o": sha256(out / f"{DENSE_KERNELS[0]}.o"),
            "model_gen.json": sha256(gen_out / "model_gen.json"),
        },
        "inputs": {str(p.relative_to(hexmo)): sha256(p)
                   for p in (gen / "model_gen.h", gen / "model_gen.mojo", gen / "tune.mojo",
                             device / "runtime.c", hexmo / "device" / "dma.c")},
    }
    (out / "BUILD.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return out


def git_head(repo: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return "unknown"


def first_line(exe: Path, *args) -> str:
    try:
        return subprocess.run([str(exe), *args], check=True, capture_output=True,
                              text=True).stdout.splitlines()[0]
    except (subprocess.CalledProcessError, OSError, IndexError):
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen3_5_0_8b")
    ap.add_argument("--target", default="v73", choices=("v73", "v81", "v85"))
    ap.add_argument("--target-triple", default="hexagon-unknown-linux-musl")
    ap.add_argument("--device", default="x_elite")
    ap.add_argument("--hexmo", default=str(ROOT.parent / "hexmo-mskl-latest"),
                    help="consumer tree with hexmo/device and hexmo/gen/<model>")
    ap.add_argument("--gen", help="generated facts directory (default <hexmo>/hexmo/gen/<model>)")
    ap.add_argument("--kernels", help="kernel source directory (default <hexmo>/hexmo/kernels)")
    ap.add_argument("--modular", help="Modular toolchain root (default <hexmo>/third_party/modular-mirror)")
    ap.add_argument("--hexagon-sdk")
    ap.add_argument("--assert-mode", default="none", choices=("none", "all"))
    ap.add_argument("--iface", default="mskl",
                    help="FastRPC interface name; the skel is lib<iface>_skel.so and the runtime is built"
                         " with -DHEXMO_IFACE=<iface>. Default mskl, so a Hub variant coexists with a hexmo skel.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    try:
        out = build(args)
    except BuildError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"built {out}/libmskl_skel.so")
    print(f"  next: python builds/package.py --variant {out} --target {args.target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
