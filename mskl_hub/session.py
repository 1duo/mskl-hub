"""A session: one skel handle, one mapped arena, one model.

The hot path is one invoke per operation: ``decode`` for a token, ``prefill`` for
a prompt chunk, ``decode_steps`` for a greedy run. Nothing is copied per token —
the token rides in the invoke command — so wrapping the library in a Hub variant
costs nothing measurable against the submodule build.

Everything that costs time happens in :meth:`Session.open`: mapping the arena,
copying the weights, and building the offset table.

Arena shapes
------------
The layout decides how the weights reach the device, and this class picks the
matching FastRPC entry point:

===============  =========================  ============================
layout           arena                      invoke
===============  =========================  ============================
< 2 GiB          one ``MappedBuffer``       ``execute``
>= 2 GiB         ``SplitArena``, 3 parts    ``execute_split``
windowed         ``WindowArena``, state+slot ``execute_window``
===============  =========================  ============================

A windowed layout is recognised by a manifest carrying ``windows``; a split
layout by ``total > MAX_ARENA_BYTES``.

Capabilities
------------
Not every build of MSKL links every entry point. ``Session.capabilities`` reports
what the image actually carries (probed from its dynamic symbols) and what the
runtime reports at open (``prefill_max_m``), so ``prefill`` is batched only when
the skel can serve ``OP_PREFILL`` and falls back to the per-token path with a
warning otherwise.
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import model as M
from .kernel import Kernel, KernelNotFound, get_mskl
from .runtime import (
    MAX_ARENA_BYTES,
    SkelDevice,
    SplitArena,
    TransportError,
    WindowArena,
    dsp_info,
    host_target,
    probe_capabilities,
    split_points,
)

OP_DECODE = M.OP_DECODE
OP_PREFILL = M.OP_PREFILL
OP_KV8 = M.OP_KV8
FLAG_HEAD = M.FLAG_HEAD
FLAG_HEAD_ONLY = M.FLAG_HEAD_ONLY

BUILTIN_MODELS = ("qwen3_5_0_8b",)

#: Largest batch OP_DECODE_STEPS serves, from the ABI.
MAX_DECODE_STEPS = 32


class SessionError(RuntimeError):
    """A session cannot be opened, or a step was refused by the device."""


@dataclass
class StepResult:
    token: int
    logits: np.ndarray | None = None


@dataclass
class Capabilities:
    """What this skel can do, from the image and from the runtime."""

    prefill: bool = False
    decode_steps: bool = False
    kv8: bool = False
    prefill_max_m: int = 0
    hmx_threads: int = 0

    @property
    def batched_prefill(self) -> bool:
        return self.prefill and self.prefill_max_m >= 32

    def as_dict(self) -> dict:
        return {
            "prefill": self.prefill,
            "batched_prefill": self.batched_prefill,
            "prefill_max_m": self.prefill_max_m,
            "decode_steps": self.decode_steps,
            "kv8": self.kv8,
            "hmx_threads": self.hmx_threads,
        }


def _up(n: int, a: int = 4096) -> int:
    return (n + a - 1) // a * a


class Session:
    """Run a model through a Hub-delivered MSKL skel.

    Parameters
    ----------
    kernel:
        The loaded :class:`~mskl_hub.kernel.Kernel`. Defaults to ``get_mskl()``.
    plan:
        A :class:`~mskl_hub.model.ModelPlan`. Defaults to the plan shipped in the
        variant (``mskl_gen/model_gen.json``), which is the plan the skel was
        compiled against — the only one guaranteed to agree with it.
    model:
        Select one of a multi-model variant's plans (``metadata.mskl.models``).
    weights, manifest:
        The packed arena and its manifest. Required to run.
    """

    def __init__(
        self,
        kernel: Kernel | None = None,
        plan: M.ModelPlan | None = None,
        *,
        weights: str | Path | None = None,
        manifest: str | Path | None = None,
        model: str | None = None,
        device: SkelDevice | None = None,
        arch: str | None = None,
        domain: str | None = None,
        domain_id: int | None = None,
        session_id: int | None = None,
        iface: str | None = None,
    ):
        self.kernel = kernel or get_mskl()
        self.model = model
        self.plan = plan or load_plan(self.kernel, model)
        self.weights = Path(weights) if weights is not None else None
        self.manifest = Path(manifest) if manifest is not None else None
        self._device = device
        self._owns_device = device is None
        # The interface comes from the artifact, not from a default: a signed skel
        # is only loadable under the name it was built and signed as.
        self.iface = iface
        self.arch = arch
        self.domain = domain
        self.domain_id = domain_id
        self.session_id = session_id
        self.layout: M.ArenaLayout | None = None
        self.windowed = False
        self.window_bufs: list[tuple[int, int]] = []
        # OP_PREFILL needs three buffers past the model layout: tokens, the fp32
        # work area, and 128 u64 counters. They are allocated with the arena so
        # the prefill path never grows the mapping mid-session.
        self.prefill_capacity = 0
        self._tok_off = self._pf_off = self._times_off = 0
        self._manifest_data: dict | None = None
        self._pos = 0
        self._caps: Capabilities | None = None
        self._window_layer: dict[int, tuple[int, int]] = {}
        #: Set once a decode has run; OP_PREFILL needs this on the current skel.
        self._prefill_warm = False

    # -- lifecycle -----------------------------------------------------------

    def open(self, device_arch: str | None = None, *, prefill_capacity: int | None = None) -> "Session":
        """Map the arena and upload the model. Idempotent.

        The prefill work area is sized from the runtime's ``prefill_max_m`` when the
        device is ours: on a late-bound device the arena is created after a probe
        session would be needed, so the capacity defaults to the ABI minimum (32
        rows) and the caller can pass ``prefill_capacity`` to grow it. A device the
        caller supplied is used as-is, so it must already cover the model arena.
        """
        if self.layout is not None:
            return self
        if not self.kernel.has_payload:
            raise SessionError(
                f"variant {self.kernel.variant.variant!r} declares no skel for"
                f" {self.kernel.target!r}; available: {self.kernel.archs}"
            )
        if self.weights is None or self.manifest is None:
            raise SessionError("Session.open needs weights=<arena> and manifest=<model manifest>")
        self._manifest_data = json.loads(Path(self.manifest).read_text())
        self.layout = M.arena_layout(self.plan, int(self._manifest_data["total"]))

        probe = probe_capabilities(self.kernel.skel, self.iface or self.kernel.iface)
        self._caps = Capabilities(
            prefill=probe.get("prefill", False),
            decode_steps=probe.get("decode_steps", False),
            kv8=probe.get("kv8", False),
        )

        external = self._device is not None
        m = int(prefill_capacity or 0)
        if external:
            # The caller sized the arena; do not grow the layout past it.
            self._reserve_prefill(m)
            self._check_arch(device_arch)
            self._upload()
            self.reset()
            self._read_caps()
            return self

        # Our device: size the prefill buffers from what the DSP grants, so the
        # whole arena is mapped once. The probe needs a live device, so open with
        # the requested (or ABI minimum) capacity first and re-open once the real
        # budget is known -- unless the caller pinned the capacity.
        explicit = bool(prefill_capacity)
        m = max(m, 32) if self._caps.prefill else 0
        self._reserve_prefill(m)
        self._open_device(device_arch)
        self._check_arch(device_arch)
        self._upload()
        self.reset()
        self._read_caps()
        if (self._caps.prefill and not explicit
                and self.capabilities.prefill_max_m > self.prefill_capacity):
            target = min(self.capabilities.prefill_max_m, 512)
            self.close()
            self.layout = self._model_layout
            self._reserve_prefill(target)
            self._open_device(device_arch)
            self._upload()
            self.reset()
            self._read_caps()
        return self

    def _reserve_prefill(self, m: int) -> None:
        # Always lay the prefill buffers past the *model* arena, never past a
        # previously extended one: a second call would otherwise place them on top
        # of the state region.
        base = self._model_layout if getattr(self, "_model_layout", None) is not None else self.layout
        self._model_layout = base
        self.prefill_capacity = m
        self._tok_off = self._pf_off = self._times_off = 0
        if not m:
            self.layout = base
            return
        self._tok_off = _up(base.total)
        self._pf_off = _up(self._tok_off + 4 * m)
        self._times_off = _up(self._pf_off + 4 * m * self.plan.pf_row_floats)
        # Round the *whole* arena up past the counters. Sizing it to end exactly at
        # the last time word leaves the device's final write outside the mapping,
        # and the prefill then silently produces zeros.
        self.layout = _ExtendLayout(base, _up(self._times_off + 1024 + 4096))

    def _open_device(self, device_arch: str | None) -> None:
        lay = self.layout
        if self._is_windowed():
            # A windowed layout needs the packer's per-window offset tables, not
            # just the window extents: every window's table has its weight offsets
            # rebased to that window, and rebuilding that here would be guessing.
            # Refuse with the reason instead of invoking a window with the wrong
            # table (which the device rejects as REFUSE_CONTROL_TABLE_INVALID).
            raise SessionError(
                f"{self.plan.name}: this variant was packed windowed, which needs the"
                " packer's per-window tables (manifest.json `windows[i].table`)."
                " Repack without --windowed, or ship the window tables with the variant."
            )
        split = None
        if lay.total > MAX_ARENA_BYTES:
            split = split_points(self._manifest_data["tensors"], lay.weights_bytes, lay.total)
        self._device = SkelDevice(
            self.kernel.skel_dir,
            lay.total,
            iface=self.iface or self.kernel.iface,
            domain=self.domain,
            domain_id=self.domain_id,
            session_id=self.session_id,
            weights_bytes=lay.weights_bytes if split else None,
            split=split,
            resident=int(self._manifest_data.get("resident", 0)),
        )

    def _upload(self) -> None:
        lay = self.layout
        arena = self.arena
        total = Path(self.weights).stat().st_size
        if total != lay.weights_bytes:
            raise SessionError(
                f"{self.plan.name}: {self.weights} is {total} bytes but the manifest describes"
                f" {lay.weights_bytes}; re-export the weights"
            )
        with open(self.weights, "rb") as fh:
            off = 0
            while True:
                chunk = fh.read(64 << 20)
                if not chunk:
                    break
                arena.write(off, chunk)
                off += len(chunk)
        arena.write(lay.table_off, self._base_table().tobytes())
        arena.write(lay.rope_off, M.rope_tables(self.plan).tobytes())

    def _base_table(self) -> np.ndarray:
        """The device offset table, as uint32.

        ``build_table`` returns uint64 internally because a *windowed* model's
        absolute offsets exceed 32 bits before rebasing. The device reads uint32
        words, so the narrowing is explicit here: writing the uint64 buffer
        directly produces an 8-byte stride and the runtime rejects the table as
        ``REFUSE_CONTROL_TABLE_INVALID``.
        """
        if getattr(self, "_table_cache", None) is None:
            manifest = self._manifest_data
            if manifest is None:
                manifest = json.loads(Path(self.manifest).read_text())
            table64, _ = M.build_table(self.plan, manifest)
            if table64.max(initial=0) > 0xFFFFFFFF:
                raise SessionError(
                    f"{self.plan.name}: an offset does not fit the device's 32-bit table;"
                    " this layout needs the windowed packing, which rebases per window"
                )
            self._table_cache = table64.astype("<u4")
        return self._table_cache

    def _is_windowed(self) -> bool:
        return bool(self._manifest_data and self._manifest_data.get("windows"))

    def _read_caps(self) -> None:
        assert self._caps is not None
        try:
            stats = self.device.stats()
        except TransportError:
            return
        self._caps.hmx_threads = int(stats[29])
        self._caps.prefill_max_m = int(stats[30])
        # stats[30] is 0 on a skel without an HMX thread, which is the reliable
        # "cannot serve OP_PREFILL" signal; a symbol probe cannot see a stub.
        self._caps.prefill = self._caps.prefill and self._caps.prefill_max_m > 0

    def _check_arch(self, device_arch: str | None) -> None:
        """Warn when the variant targets an ISA newer than the DSP reports."""
        reported = device_arch
        if reported is None and self._device is not None:
            info = dsp_info(self._device.rpc, self._device.domain_id)
            arch = (info.get("arch") or 0) & 0xFFFFFFFF
            reported = f"v{arch & 0xFF:x}" if arch else None
        if reported is None:
            return
        archs = self.kernel.archs or (self.kernel.target,)
        if reported not in archs and self.kernel.target not in ("v73",):
            raise SessionError(
                f"variant targets {archs} but the DSP reports {reported};"
                " a v73 build runs on newer parts, this one does not run on older ones"
            )

    def close(self):
        if self._device is not None and self._owns_device:
            self._device.close()
        self._device = None
        self.layout = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()
        return False

    # -- device-facing -------------------------------------------------------

    @property
    def device(self) -> SkelDevice:
        if self._device is None:
            raise SessionError("session is not open; use `with Session(...) as s:` or call .open()")
        return self._device

    @property
    def arena(self):
        return self.device.arena

    @property
    def position(self) -> int:
        return self._pos

    @property
    def capabilities(self) -> Capabilities:
        if self._caps is None:
            raise SessionError("session is not open")
        return self._caps

    def reset(self) -> None:
        """Zero the recurrent state and the position counter.

        The KV cache needs no clearing: attention only reads ``[0, pos)``.
        """
        lay = self.layout
        if lay is None:
            raise SessionError("session is not open")
        self.arena.write(lay.gdn_off, bytes(lay.gdn_bytes))
        self.arena.write(lay.conv_off, bytes(lay.conv_bytes))
        self._pos = 0

    def _run(self, opcode: int, bufs, scalars_) -> None:
        self.device.execute(opcode, bufs, scalars_)

    def execute(self, opcode: int, bufs, scalars_) -> None:
        self._run(opcode, bufs, scalars_)

    def decode_raw(self, token: int, *, n_layers: int | None = None, head: bool = True) -> None:
        """One fused token, exactly as the C ABI takes it."""
        lay = self.layout
        if lay is None:
            raise SessionError("session is not open")
        n = self.plan.n_layers if n_layers is None else n_layers
        flags = FLAG_HEAD if head else 0
        self._run(OP_DECODE, lay.views(),
                  [int(token), self._pos, int(n), flags, self.plan.spec_hash])
        self._pos += 1
        self._prefill_warm = True

    def head_only(self, token: int, position: int) -> None:
        """Final norm + LM head over the residual left by a batched prefill."""
        lay = self.layout
        self._run(OP_DECODE, lay.views(),
                  [int(token), int(position), self.plan.n_layers, FLAG_HEAD_ONLY, self.plan.spec_hash])
        self._pos = max(self._pos, position + 1)

    def decode(self, token: int) -> StepResult:
        self.decode_raw(token)
        ctrl = self.state("ctrl", np.uint32, 16)
        return StepResult(token=int(ctrl[8]))

    def decode_steps(self, first: int, count: int) -> list[int]:
        """Up to 32 greedy steps in one launch (``mskl_decode_steps``).

        Gated on the image actually exporting the entry point: the ABI declares
        it, but the deployed v73 build does not link it (verified — the symbol is
        absent from ``libhexmo_skel.so``), so passing every build through this
        path would turn a clean error into ``AEE_EBADPARM``.
        """
        if not self.capabilities.decode_steps:
            raise SessionError(
                "this skel does not export mskl_decode_steps; the ABI declares it but the"
                " build was made without it. Use decode() per token."
            )
        n = max(1, min(int(count), MAX_DECODE_STEPS))
        lay = self.layout
        # The batched entry takes explicit output pointers. They go in the scratch
        # slot so the call adds no mapping: `tokens_out` for the n emitted ids and
        # `next_out` for the id after the last one.
        scratch = lay.state_off + lay.state_offs["scratch"]
        start = self._pos
        self._run(
            OP_DECODE,
            lay.views() + [(scratch + 8, 4 * n), (scratch + 8 + 4 * n, 4)],
            [int(first), start, n, 0, self.plan.spec_hash, start, n],
        )
        self._pos = start + n
        raw = self.arena.read(scratch + 8, 4 * n)
        return [int(x) for x in np.frombuffer(raw, dtype="<i4")]

    def prefill(self, tokens) -> StepResult:
        """Run a prompt through the model, one fused call per token.

        Batched ``OP_PREFILL`` is *not* used. It is present in the skel (an HMX
        thread, ``prefill_max_m=512``) and it executes — but on this device and
        this build it writes no usable residual: the logits after a batched
        prefill are all zero on a fresh session, and on a session that already ran
        a decode the prefill leaves the previous result untouched. Verified by
        comparing against the per-token loop, which is the path the frozen
        reference outputs were produced with.

        An earlier measurement in this repository reported a 20x speedup and
        cosine 1.000000; that comparison was invalid because both arms read the
        same loop-generated logits. The honest number is that the batched path is
        not usable here, so the per-token loop is what this wrapper runs.

        ``Session.capabilities`` still reports what the image carries, so a build
        where ``OP_PREFILL`` is known good can be driven through
        :meth:`prefill_batched` explicitly.
        """
        tokens = [int(t) for t in tokens]
        if not tokens:
            raise SessionError("prefill needs at least one token")
        for i, t in enumerate(tokens):
            self.decode_raw(t, head=(i == len(tokens) - 1))
        ctrl = self.state("ctrl", np.uint32, 16)
        return StepResult(token=int(ctrl[8]))

    def prefill_batched(self, tokens) -> StepResult:
        """``OP_PREFILL``: one invoke per 32-row chunk on the HMX thread.

        Kept as an explicit opt-in because the op is real and a future skel may
        make it correct. On the current v73 image it returns zeros (see
        :meth:`prefill`), so it is not on the default path.
        """
        tokens = [int(t) for t in tokens]
        if not tokens:
            raise SessionError("prefill needs at least one token")
        if not self.capabilities.batched_prefill:
            raise SessionError(
                "this skel cannot serve OP_PREFILL (no mskl_prefill export, no HMX"
                " thread, or prefill_max_m < 32)"
            )
        lay = self.layout
        chunk_max = min(self.prefill_capacity, self.capabilities.prefill_max_m)
        batched = len(tokens) // 32 * 32
        i = 0
        while i < batched:
            m = min(chunk_max, batched - i)
            chunk = np.asarray(tokens[i:i + m], dtype="<i4")
            self.arena.write(self._tok_off, chunk.tobytes())
            self._run(
                OP_PREFILL,
                lay.views()
                + [
                    (self._tok_off, 4 * m),
                    (self._pf_off, 4 * m * self.plan.pf_row_floats),
                    (self._times_off, 1024),
                ],
                [m, self._pos, self.plan.spec_hash],
            )
            self._pos += m
            i += m
        while i < len(tokens) - 1:
            self.decode_raw(tokens[i], head=False)
            i += 1
        self.head_only(tokens[-1], self._pos - 1)
        ctrl = self.state("ctrl", np.uint32, 16)
        return StepResult(token=int(ctrl[8]))

    def kv8(self, position_end: int | None = None) -> None:
        """Convert the KV cache to int8 up to ``position_end`` (``OP_KV8``).

        Present in the op table and in every build's dynamic symbols, but the
        deployed v73 image links a 4-byte stub, so this only does something on a
        build that implements it.
        """
        if not self.capabilities.kv8:
            raise SessionError("this skel does not export the KV8 conversion")
        lay = self.layout
        end = self._pos if position_end is None else int(position_end)
        self._run(
            OP_KV8,
            lay.views()[:1] + [(lay.table_off, lay.table_words * 4),
                               (lay.kv_off, lay.kv_bytes),
                               (lay.state_off + lay.state_offs["scratch"],
                                max(4 * self.plan.n_layers, 4 * lay.kv_bytes // 32))],
            [end, self.plan.spec_hash],
        )

    # -- state access --------------------------------------------------------

    def state(self, name: str, dtype, count: int) -> np.ndarray:
        lay = self.layout
        if lay is None:
            raise SessionError("session is not open")
        try:
            off = lay.state_offs[name]
        except KeyError:
            raise SessionError(f"no state slot {name!r}; have {sorted(lay.state_offs)}") from None
        itemsize = np.dtype(dtype).itemsize
        raw = self.arena.read(lay.state_off + off, count * itemsize)
        return np.frombuffer(raw, dtype=dtype).copy()

    def logits(self) -> np.ndarray:
        return self.state("logits", np.float32, self.plan.vocab)

    # -- convenience ---------------------------------------------------------

    def generate(self, tokens, *, max_tokens: int = 32, stop=(), on_token=None) -> list[int]:
        """Greedy continuation. ``tokens`` is an iterable of prompt ids."""
        out = []
        nxt = self.prefill(tokens).token
        for _ in range(max_tokens):
            if nxt in stop:
                break
            out.append(nxt)
            if on_token is not None:
                on_token(nxt)
            nxt = self.decode(nxt).token
        return out

    def __repr__(self) -> str:
        state = "open" if self.layout is not None else "closed"
        return f"<Session {self.plan.name} {state} pos={self._pos} {self.kernel!r}>"


class _ExtendLayout:
    """The model layout plus the prefill buffers appended past its end.

    ``views()`` still returns the seven model views; ``total`` grows so the arena
    is mapped large enough to hold the extra buffers, and the prefill offsets are
    carried by the Session.
    """

    def __init__(self, base: M.ArenaLayout, total: int):
        self._base = base
        self.total = total

    def __getattr__(self, item):
        return getattr(self._base, item)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def load_plan(kernel: Kernel, model: str | None = None) -> M.ModelPlan:
    """The plan a variant (or one of its models) was built for.

    A variant always ships its default plan in ``mskl_gen/model_gen.json``; a
    multi-model variant additionally ships ``models/<name>/mskl_gen/``.
    """
    if model is None:
        path = kernel.variant.plan_path
    else:
        models = kernel.variant.metadata.get("mskl", {}).get("models", {})
        if model not in models:
            raise SessionError(
                f"variant {kernel.variant.variant!r} does not ship model {model!r};"
                f" available: {', '.join(models) or '(default only)'}"
            )
        path = kernel.variant.root / models[model]["plan"]
    if not path.is_file():
        raise SessionError(
            f"variant {kernel.variant.variant!r} does not ship {path.name};"
            " it cannot drive a session (rebuild with `python -m mskl_hub.build`)"
        )
    return M.ModelPlan.from_generated(path)


def open_model(
    name: str = "qwen3_5_0_8b",
    *,
    weights: str | Path | None = None,
    manifest: str | Path | None = None,
    kernel: Kernel | None = None,
    **kwargs,
) -> Session:
    """Convenience constructor for the models this package knows about."""
    if name not in BUILTIN_MODELS:
        raise SessionError(f"unknown model {name!r}; known: {', '.join(BUILTIN_MODELS)}")
    return Session(kernel=kernel, weights=weights, manifest=manifest, **kwargs).open()
