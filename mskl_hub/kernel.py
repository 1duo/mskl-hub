"""Resolving a MSKL build variant to the files a session needs.

Two ways in, and they are the same code path:

``get_mskl()``
    the Hub: ``kernels.get_kernel("yuduow/mskl-hub", version=1)``, which
    downloads the variant, verifies its digest against ``metadata.json`` and
    imports its ``__init__.py`` as a uniquely-named module.

``get_mskl(local=...)``
    a checkout or a build output directory: the same directory shape, resolved
    without the network. This is what a developer uses, and it is what the test
    suite uses so `verify` exercises the real layout rather than a mock.

Why there is no backend axis
----------------------------
The Hub loader only resolves variant strings its grammar parses, and its
versioned-backend list is closed (``cpu``, ``cuda``, ``metal``, ``neuron``,
``rocm``, ``tpu``, ``xpu``, ``cann``). A Hexagon DSP is none of those, so MSKL
publishes a single framework-agnostic ``sdk`` variant, which the loader accepts
on every host. The architecture that *does* matter -- the Hexagon ISA -- is a
property of the image, not of the host, and is carried in
``metadata.mskl.targets``. See docs/HUB_LAYOUT.md.

``metadata.backend.type`` is therefore ``cpu``: at the level the loader reads
it, no accelerator runtime is linked into the Python process. It is not a claim
that MSKL executes on the host CPU.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_REPO = os.environ.get("MSKL_HUB_REPO", "yuduow/mskl-hub")
DEFAULT_VERSION = int(os.environ.get("MSKL_HUB_VERSION", "1"))

#: Hexagon architectures this prototype can produce. The value is the low byte
#: of the driver's ``arch`` capability (0x73 -> "v73").
SUPPORTED_ARCHS = ("v73", "v81", "v85")


class KernelNotFound(RuntimeError):
    """No compatible build variant exists for this host, or the repository is missing."""


@dataclass(frozen=True)
class Variant:
    """One build variant directory, whether it came from the Hub or from disk."""

    root: Path
    variant: str
    metadata: dict

    @property
    def name(self) -> str:
        return self.metadata["name"]

    @property
    def version(self) -> int:
        return int(self.metadata["version"])

    @property
    def kernel_abi(self) -> int:
        return int(self.metadata.get("mskl", {}).get("kernel_abi", 0))

    @property
    def target(self) -> str:
        """The Hexagon target this variant prefers (its lowest/primary one)."""
        mskl = self.metadata.get("mskl", {})
        if mskl.get("target"):
            return str(mskl["target"])
        targets = mskl.get("targets", {})
        return sorted(targets)[0] if targets else ""

    @property
    def targets(self) -> dict[str, dict]:
        """``{arch: {"skel": name, "catalog": name?, "device": name?}}``."""
        mskl = self.metadata.get("mskl", {})
        if "targets" in mskl:
            return dict(mskl["targets"])
        if mskl.get("target"):
            return {mskl["target"]: {"skel": "libmskl_skel.so", "catalog": "libmskl.cat"}}
        return {}

    @property
    def archs(self) -> tuple[str, ...]:
        """Hexagon architectures, from the mskl block (not the host-CPU archs)."""
        return tuple(sorted(self.targets))

    def payload_for(self, arch: str | None) -> tuple[Path, Path | None]:
        """The skel and (on Windows) its catalog for ``arch``.

        A v73 image runs unchanged on v81 and v85, so an exact target is
        preferred but the lowest available one is a valid fallback.

        The FastRPC interface name is the skel's basename (``libmskl_skel.so``
        -> ``mskl``), which is how the driver resolves the image and its
        ``<iface>_skel_handle_invoke`` entry point. Deriving it keeps a signed
        artifact valid: renaming a ``.so`` without re-signing its catalog is a
        load failure (``AEE_EUNABLETOLOAD``), so a variant must ship the name it
        was built and signed under.
        """
        targets = self.targets
        if arch and arch in targets:
            entry = targets[arch]
        elif arch and any(t >= arch for t in targets):
            oldest = min(t for t in targets if t >= arch)
            entry = targets[oldest]
        elif targets:
            entry = targets[min(targets)]
        else:
            raise KernelNotFound(f"{self.root} declares no mskl.targets")
        skel = self.root / entry.get("skel", "libmskl_skel.so")
        cat = self.root / entry["catalog"] if entry.get("catalog") else None
        return skel, cat

    def iface_for(self, arch: str | None) -> str:
        """The FastRPC interface name implied by the skel filename."""
        skel = self.payload_for(arch)[0]
        name = skel.name
        for prefix, suffix in (("lib", "_skel.so"), ("lib", ".so")):
            if name.startswith(prefix) and name.endswith(suffix):
                return name[len(prefix):-len(suffix)]
        return skel.stem

    @property
    def skel(self) -> Path:
        return self.payload_for(None)[0]

    @property
    def catalog(self) -> Path | None:
        return self.payload_for(None)[1]

    @property
    def plan_path(self) -> Path:
        """The generated facts this variant was compiled against."""
        return self.root / "mskl_gen" / "model_gen.json"

    def has_payload(self, arch: str | None = None) -> bool:
        try:
            return self.payload_for(arch)[0].is_file()
        except KernelNotFound:
            return False


class Kernel:
    """An imported MSKL build variant plus its on-disk shape."""

    def __init__(self, module, variant: Variant, repo_id: str, arch: str | None = None):
        self._module = module
        self.variant = variant
        self.repo_id = repo_id
        self.arch = arch

    # -- identity ------------------------------------------------------------

    @property
    def name(self) -> str:
        return self.variant.name

    @property
    def version(self) -> int:
        return self.variant.version

    @property
    def kernel_abi(self) -> int:
        return self.variant.kernel_abi

    @property
    def archs(self) -> tuple[str, ...]:
        return self.variant.archs

    @property
    def target(self) -> str:
        return self.arch or self.variant.target

    @property
    def skel_dir(self) -> Path:
        return self.variant.root

    @property
    def skel(self) -> Path:
        return self.variant.payload_for(self.arch)[0]

    @property
    def catalog(self) -> Path | None:
        return self.variant.payload_for(self.arch)[1]

    @property
    def iface(self) -> str:
        return self.variant.iface_for(self.arch)

    @property
    def has_payload(self) -> bool:
        return self.variant.has_payload(self.arch)

    # -- the public API is the module's ------------------------------------

    def __getattr__(self, item):
        try:
            return getattr(self._module, item)
        except AttributeError:
            raise AttributeError(
                f"{self.repo_id} variant {self.variant.variant!r} has no {item!r};"
                f" it exports {getattr(self._module, '__all__', [])}"
            ) from None

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(getattr(self._module, "__all__", ())))

    def __repr__(self) -> str:
        return (
            f"<mskl kernel {self.name} v{self.version} abi{self.kernel_abi}"
            f" variant={self.variant.variant} target={self.target}>"
        )


def _variant_from_dir(root: Path) -> Variant:
    meta_path = root / "metadata.json"
    if not meta_path.is_file():
        raise KernelNotFound(f"{root} has no metadata.json; not a kernel variant")
    return Variant(root=root, variant=root.name, metadata=json.loads(meta_path.read_text()))


def find_variant(root: str | Path, *, arch: str | None = None) -> Variant:
    """Resolve ``root`` to one variant directory.

    ``root`` may be:

    * a variant directory (holds ``metadata.json``) -- a downloaded Hub snapshot;
    * a kernel repository (holds ``build/<variant>/``) -- a checkout or build tree.

    When there are several variants, ``sdk`` (the universal one) wins, then the
    newest kernel version. ``arch`` filters on the *Hexagon* architecture in
    ``metadata.mskl.targets``, not on the host CPU: the same image is driven by
    an x86_64 Linux build host and an aarch64 Windows laptop.
    """
    root = Path(root)
    if (root / "metadata.json").is_file():
        variant = _variant_from_dir(root)
        if arch and variant.archs and not any(t >= arch for t in variant.archs):
            raise KernelNotFound(f"{root} targets {variant.archs}, which cannot run a {arch} image")
        return variant

    build = root / "build"
    if not build.is_dir():
        raise KernelNotFound(f"{root} is not a kernel repository: no build/ directory")
    candidates = []
    for d in sorted(build.iterdir()):
        if not (d.is_dir() and (d / "metadata.json").is_file()):
            continue
        v = _variant_from_dir(d)
        if arch and v.archs and not any(t >= arch for t in v.archs):
            continue
        # `sdk` is the universal variant the loader accepts on any host; prefer
        # it, then the newest version, then a deterministic name order.
        candidates.append(((v.variant == "sdk", v.version, v.variant), v))
    if not candidates:
        raise KernelNotFound(f"no build variant under {build} can run a {arch or 'v73'} image")
    return max(candidates, key=lambda kv: kv[0])[1]


def _load_module(variant: Variant, name: str):
    """Import a variant's ``__init__.py`` under a unique module name.

    Matches what ``kernels.get_kernel`` does: the variant directory goes on
    ``sys.path`` so the package's own relative imports resolve to *this* build,
    and the module is registered under ``<name>_<variant>`` so two versions can
    coexist in one process.
    """
    init = variant.root / "__init__.py"
    if not init.is_file():
        raise KernelNotFound(f"{variant.root} has no __init__.py")
    modname = f"{name}_{variant.variant.replace('-', '_').replace('.', '_')}"
    if modname in sys.modules:
        return sys.modules[modname]
    sys.path.insert(0, str(variant.root))
    try:
        spec = importlib.util.spec_from_file_location(modname, init, submodule_search_locations=[str(variant.root)])
        if spec is None or spec.loader is None:
            raise KernelNotFound(f"cannot import {init}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[modname] = module
        spec.loader.exec_module(module)
        return module
    finally:
        try:
            sys.path.remove(str(variant.root))
        except ValueError:
            pass


def get_mskl(
    repo_id: str = DEFAULT_REPO,
    *,
    version: int | None = DEFAULT_VERSION,
    revision: str | None = None,
    local: str | Path | None = None,
    arch: str | None = None,
    trust_remote_code: bool | list[str] = False,
) -> Kernel:
    """Load MSKL, from the Hub or from a local tree.

    ``local`` is checked first, so the same call works in a devshell, in a
    checkout and from a downloaded build. With the Hub, the variant is resolved
    by the ``kernels`` package: digest, python-depends and dirty-build checks
    all run before the module is imported.
    """
    if local is not None:
        variant = find_variant(local, arch=arch)
        module = _load_module(variant, "mskl_hub_build")
        return Kernel(module, variant, f"local:{Path(local).resolve()}", arch=arch)

    try:
        import kernels  # noqa: PLC0415 -- optional at import time
    except ImportError as exc:
        raise KernelNotFound(
            "the Hub path needs the `kernels` package: pip install kernels."
            " Alternatively pass local=<path to a kernel repo>."
        ) from exc

    try:
        # No `backend=`: MSKL publishes the framework-agnostic `sdk` variant, and
        # passing an accelerator name makes the loader reject it before download.
        module = kernels.get_kernel(
            repo_id,
            version=version,
            revision=revision,
            trust_remote_code=trust_remote_code,
        )
    except Exception as exc:  # the loader raises a family of errors; keep the cause
        raise KernelNotFound(f"get_kernel({repo_id!r}, version={version}) failed: {exc}") from exc

    root = Path(module.__file__).resolve().parent
    variant = _variant_from_dir(root)
    return Kernel(module, variant, repo_id, arch=arch)
