"""Contract tests that need no device and no Hub credentials.

These are the rules that broke during development, so they are the rules that
get a test:

* the variant is Hub-compliant (digest covers every file, compat dir, metadata);
* the plan codec is byte-exact against a real compiled layout;
* the loader resolves the variant the way an application does;
* a plan from a different spec revision is refused *with both hashes*.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

import pytest
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mskl_hub import kernel as K  # noqa: E402
from mskl_hub import model as M  # noqa: E402
from mskl_hub.session import Session, SessionError, load_plan  # noqa: E402

VARIANT = ROOT / "build" / "sdk-v73"
HEXMO = Path(r"C:\Users\yuduow\Work\hexmo-mskl-latest")
WEIGHTS = HEXMO / "hexmo" / "weights" / "qwen3_5_0_8b"
LAYOUT = WEIGHTS / "layout.bin"
MANIFEST = WEIGHTS / "manifest.json"


def have_variant() -> bool:
    return (VARIANT / "metadata.json").is_file()


needs_variant = pytest.mark.skipif(not have_variant(), reason="run scripts/stage_variant.ps1 first")


# -- packaging contract ------------------------------------------------------


@needs_variant
def test_variant_is_hub_compliant():
    from builds.package import verify_digest

    meta = json.loads((VARIANT / "metadata.json").read_text())
    assert verify_digest(VARIANT, meta) == []
    for key in ("name", "id", "version", "license", "backend", "digest"):
        assert key in meta, key
    assert meta["digest"]["algorithm"] == "sha256"
    # Every shipped file must be covered; the Hub's DigestValidator rejects an
    # unlisted file outright. Interpreter byproducts are not "shipped": a
    # variant imported in place acquires __pycache__ that is not part of the
    # artifact, which is why the packager and the digest both exclude it.
    shipped = {
        p.relative_to(VARIANT).as_posix()
        for p in VARIANT.rglob("*")
        if p.is_file()
        and p.name != "metadata.json"
        and "__pycache__" not in p.parts
        and p.suffix not in (".pyc", ".pyo")
    }
    assert shipped == set(meta["digest"]["files"])


@needs_variant
def test_compat_directory_exports_the_same_names():
    """The Hub requires build/<variant>/<name>/__init__.py with the same API."""
    import ast

    init = VARIANT / "__init__.py"
    tree = ast.parse(init.read_text(encoding="utf-8"))
    # The variant's __init__ must be relative, or two versions in one process
    # collide in sys.modules.
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level and node.level > 0, f"absolute import: {ast.dump(node)}"
    pkg = VARIANT / "mskl_hub" / "__init__.py"
    assert pkg.is_file()
    exported = _all_names(pkg)
    assert "Session" in exported and "ModelPlan" in exported


def _all_names(path: Path) -> set[str]:
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            return {e.value for e in node.value.elts if isinstance(e, ast.Constant)}
    return set()


# -- plan codec --------------------------------------------------------------


@pytest.mark.skipif(not LAYOUT.is_file(), reason="no packed weights on this machine")
def test_plan_reproduces_compiled_layout_byte_for_byte():
    """The arena map Python builds must equal the map the build produced.

    The expected geometry comes from the layout header itself, because that is
    the geometry the runtime was compiled with. Re-deriving it from the current
    generator is the drift this test exists to catch.
    """
    good = LAYOUT.read_bytes()
    header = struct.unpack("<27I", good[:108])
    plan_path = VARIANT / "mskl_gen" / "model_gen.json"
    if not plan_path.is_file():
        pytest.skip("no staged plan")
    plan = M.ModelPlan.from_generated(plan_path)
    manifest = json.loads(MANIFEST.read_text())
    table, weights_bytes = M.build_table(plan, manifest)
    lay = M.arena_layout(plan, weights_bytes)

    assert lay.header_words(plan) == list(header)
    assert lay.total == header[10]
    table_words = header[13]
    assert good[108:108 + table_words * 4] == table.astype("<u4").tobytes()
    assert good[108 + table_words * 4:] == M.rope_tables(plan).astype("<f4").tobytes()


@pytest.mark.skipif(not LAYOUT.is_file(), reason="no packed weights on this machine")
def test_session_table_is_uint32():
    """The table written to the device must be 4-byte words, not the uint64 build form.

    ``build_table`` works in uint64 because a windowed layout's offsets exceed 32
    bits before rebasing. Writing that buffer straight to the arena gives an
    8-byte stride; the runtime then reads every other word as zero and refuses the
    table (REFUSE_CONTROL_TABLE_INVALID), which surfaces as a bare AEE_EBADPARM.
    """
    plan_path = VARIANT / "mskl_gen" / "model_gen.json"
    if not plan_path.is_file():
        pytest.skip("no staged plan")
    kernel = K.get_mskl(local=VARIANT)
    s = Session(kernel, weights=WEIGHTS / "weights.hexmo.bin", manifest=MANIFEST)
    table = s._base_table()  # noqa: SLF001 -- the assertion is about the wire form
    assert table.dtype == np.dtype("<u4")
    assert table.nbytes == s.plan.table_words * 4


def test_table_geometry_must_come_from_the_plan():
    """A plan without recorded geometry must refuse, not guess."""
    with pytest.raises(M.PlanError):
        # A minimal plan with no `table` block and no fallback values.
        p = M.ModelPlan(
            name="x", spec_hash=1, ctx=32, vocab=32, hidden=32, inter=64, layers=[], schedule=[],
            plan_words=[], state=[], sizes={}, embed_tensor="e", head_tensor="e",
            final_norm_tensor="f", norm_eps=1e-6,
        )
        object.__setattr__(p, "t_layer0", 0)
        object.__setattr__(p, "table_per_layer", 0)
        _ = p.table_words


def test_state_bytes_is_the_sum_of_aligned_slots():
    """``state_bytes`` is ``sum(align_up(slot.bytes))``, not the elapsed offset.

    The two differ whenever the *last* slot is unaligned, and the runtime's
    HEXMO_STATE_TOTAL is built the first way. Checked against the deployed
    layout in ``test_plan_reproduces_compiled_layout_byte_for_byte``;
    this test pins the rule itself.
    """
    plan = M.ModelPlan(
        name="x", spec_hash=1, ctx=32, vocab=32, hidden=32, inter=64, layers=[], schedule=[],
        plan_words=[], state=[M.StateSlot("a", 1, 4096), M.StateSlot("b", 2, 100), M.StateSlot("c", 3, 0)],
        sizes={}, embed_tensor="e", head_tensor="e", final_norm_tensor="f", norm_eps=1e-6,
        table_geometry={"table_words": 45, "t_layer0": 45, "table_per_layer": 16},
    )
    # 4096 + align_up(100)=4224-4096=128 + align_up(0)=0
    assert plan.state_bytes == 4096 + 128
    # And offsets follow the same walk.
    assert plan.state_offset == {"a": 0, "b": 4096, "c": 4224}


# -- resolution --------------------------------------------------------------


@needs_variant
def test_find_variant_accepts_a_variant_dir_and_a_repo():
    v = K.find_variant(VARIANT)
    assert v.name == "mskl-hub"
    assert v.archs == ("v73",)
    assert v.skel.is_file()
    # The FastRPC interface is the skel's basename, which is what the driver
    # resolves; renaming without re-signing is a load failure.
    assert v.iface_for(None) == v.skel.name[len("lib"):-len("_skel.so")]


@needs_variant
def test_metadata_carries_the_hexagon_target_not_the_host_arch():
    meta = json.loads((VARIANT / "metadata.json").read_text())
    assert "archs" not in meta["backend"], "host-arch archs would reject build hosts"
    assert set(meta["mskl"]["targets"]) == {"v73"}


@needs_variant
def test_load_plan_matches_the_variant_spec_hash():
    k = K.get_mskl(local=VARIANT)
    plan = load_plan(k)
    meta = json.loads((VARIANT / "metadata.json").read_text())
    assert plan.spec_hash == int(meta["mskl"]["spec_hash"], 16) if "spec_hash" in meta["mskl"] else True


@needs_variant
def test_check_against_reports_both_hashes():
    k = K.get_mskl(local=VARIANT)
    plan = load_plan(k)
    other = M.ModelPlan.from_generated(k.variant.plan_path)
    object.__setattr__(other, "spec_hash", plan.spec_hash ^ 1)
    with pytest.raises(M.PlanError) as exc:
        other.check_against(plan)
    assert f"{plan.spec_hash:08x}" in str(exc.value)
    assert f"{other.spec_hash:08x}" in str(exc.value)


@needs_variant
def test_session_refuses_to_open_without_weights():
    k = K.get_mskl(local=VARIANT)
    s = Session(k)
    with pytest.raises(SessionError, match="weights"):
        s.open()


# -- the published entry point ----------------------------------------------


@needs_variant
def test_get_kernel_resolves_and_runs_the_published_entry_point(monkeypatch):
    """The variant must load through `get_kernel(repo_id, version=N)`.

    `get_local_kernel` is the devshell path; `get_kernel` is what an application
    calls against a published kernel, and it is the one that takes a version and
    builds the resolver chain. The bytes come from `LOCAL_KERNELS` (the override
    `kernel-builder devshell` uses) so the test does not need the network, but
    everything after the resolver is the real path. Note the path is *relative*:
    `LOCAL_KERNELS` splits on `:`, so an absolute Windows path is unparseable.
    """
    rel = VARIANT.relative_to(Path.cwd())
    monkeypatch.setenv("LOCAL_KERNELS", f"yuduow/mskl-hub={rel.as_posix()}")
    from kernels import get_kernel

    module = get_kernel("yuduow/mskl-hub", version=1)
    assert module.__version__
    assert "Session" in module.__all__
    assert Path(module.__file__).resolve().parent == VARIANT


@needs_variant
def test_get_kernel_rejects_a_tampered_variant():
    """The digest must actually be enforced, not merely recorded.

    A separate copy is used so the real variant is never modified. This is the
    check that distinguishes "we computed a digest" from "the loader checks it".

    The copy has to sit under the current directory: `LOCAL_KERNELS` splits on
    `:`, so a pytest `tmp_path` (absolute, drive-lettered) cannot be expressed.
    """
    import shutil

    copy = ROOT / "build" / "_tamper-test" / "sdk-v73"
    shutil.rmtree(copy.parent, ignore_errors=True)
    shutil.copytree(VARIANT, copy, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    try:
        target = copy / "mskl_hub" / "session.py"
        target.write_text(target.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
        rel = copy.relative_to(Path.cwd())
        os.environ["LOCAL_KERNELS"] = f"yuduow/mskl-hub={rel.as_posix()}"
        from kernels import get_kernel

        with pytest.raises(Exception) as exc:
            get_kernel("yuduow/mskl-hub", version=1)
        assert "do not match the digest" in str(exc.value)
    finally:
        os.environ.pop("LOCAL_KERNELS", None)
        shutil.rmtree(copy.parent, ignore_errors=True)


# -- public API --------------------------------------------------------------


def test_public_api_is_declared():
    import mskl_hub

    assert len(mskl_hub.__all__) >= 10
    for name in mskl_hub.__all__:
        assert hasattr(mskl_hub, name), name


def test_version_is_a_release_version():
    import mskl_hub

    parts = mskl_hub.__version__.split(".")
    assert len(parts) == 3 and all(p.isdigit() for p in parts)
