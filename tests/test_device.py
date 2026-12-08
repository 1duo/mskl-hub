"""On-device tests: the ones that prove the round trip.

Marked ``device``; they need a Snapdragon CDSP, a packed arena and a staged
variant. ``pytest -m device`` runs them; the default suite skips them.

Environment:

``MSKL_WEIGHTS``   weights.hexmo.bin
``MSKL_MANIFEST``  manifest.json
``MSKL_VARIANT``   variant directory (default build/sdk-v73)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

HEXMO = Path(r"C:\Users\yuduow\Work\hexmo-mskl-latest")
WEIGHTS = Path(os.environ.get("MSKL_WEIGHTS", HEXMO / "hexmo" / "weights" / "qwen3_5_0_8b" / "weights.hexmo.bin"))
MANIFEST = Path(os.environ.get("MSKL_MANIFEST", HEXMO / "hexmo" / "weights" / "qwen3_5_0_8b" / "manifest.json"))
VARIANT = Path(os.environ.get("MSKL_VARIANT", ROOT / "build" / "sdk-v73"))
REF = HEXMO / "hexmo" / "ref" / "qwen3_5_0_8b"

pytestmark = pytest.mark.device

missing = [str(p) for p in (WEIGHTS, MANIFEST, VARIANT / "metadata.json", REF / "greedy.json") if not p.exists()]


@pytest.fixture(scope="module")
def session():
    if missing:
        pytest.skip("missing device inputs: " + ", ".join(missing))
    import mskl_hub

    kernel = mskl_hub.get_mskl(local=VARIANT)
    s = mskl_hub.Session(kernel, weights=WEIGHTS, manifest=MANIFEST)
    s.open()
    yield s
    s.close()


def test_arena_is_the_compiled_size(session):
    """The mapped arena must equal what the runtime was compiled for.

    A short arena is refused at the first invoke (REFUSE_BUFFER_EXTENT_OUT_OF_RANGE)
    with no hint about which view was wrong, so check it before running.
    """
    assert session.layout.total == session.arena.nbytes


def test_first_token_logits_match_reference(session):
    if not (REF / "logits.npy").is_file():
        pytest.skip("no frozen logits")
    session.reset()
    prompt = json.loads((REF / "prompt_ids.json").read_text())
    session.prefill(prompt)
    got = session.logits()
    want = np.load(REF / "logits.npy")
    a, b = got.astype(np.float64), want.astype(np.float64)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert cos >= 0.998, f"logits cosine {cos:.6f} below the 0.998 gate"


def test_greedy_32_tokens_match(session):
    prompt = json.loads((REF / "prompt_ids.json").read_text())
    want = json.loads((REF / "greedy.json").read_text())
    session.reset()
    got = session.generate(prompt, max_tokens=len(want))
    assert got == want


def test_deterministic_across_resets(session):
    prompt = json.loads((REF / "prompt_ids.json").read_text())
    runs = []
    for _ in range(2):
        session.reset()
        runs.append(session.generate(prompt, max_tokens=8))
    assert runs[0] == runs[1]


def test_decode_rate_is_at_parity(session):
    """The Hub wrapper must not cost measurable time against the submodule.

    The reference client measures ~16.7 ms/token on this part; a wrapper that
    adds a copy or a second RPC per token would show up immediately.
    """
    prompt = json.loads((REF / "prompt_ids.json").read_text())
    session.reset()
    tok = session.prefill(prompt).token
    for _ in range(4):
        tok = session.decode(tok).token
    t0 = time.perf_counter()
    n = 16
    for _ in range(n):
        tok = session.decode(tok).token
    per = (time.perf_counter() - t0) / n
    assert per < 0.020, f"{per*1e3:.2f} ms/token is above the 20 ms parity ceiling"
