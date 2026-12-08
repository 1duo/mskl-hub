"""A session: one skel handle, one mapped arena, one model.

The hot path is two calls per token — ``arena.write`` of the token/position
words is *not* one of them, because the token rides in the invoke command. That
is the same shape the MSKL submodule consumers use, and it is why wrapping the
library in a Hub package costs nothing measurable:

    s.decode(token)      # 1 invoke -> next token id

Everything that costs time happens in ``Session.open``: mapping the arena,
copying the weights, and building the offset table. ``Session`` keeps a handle
to the mapped buffer so a caller can reset recurrent state or read logits
without a second RPC.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import model as M
from .kernel import Kernel, KernelNotFound, get_mskl
from .runtime import SkelDevice, TransportError, dsp_info, host_target

OP_DECODE = 1
OP_PREFILL = 4

BUILTIN_MODELS = ("qwen3_5_0_8b",)


class SessionError(RuntimeError):
    """A session cannot be opened, or a step was refused by the device."""


@dataclass
class StepResult:
    token: int
    logits: np.ndarray | None = None


class Session:
    """Run a model through a Hub-delivered MSKL skel.

    Parameters
    ----------
    kernel:
        The loaded :class:`~mskl_hub.kernel.Kernel`. Defaults to
        ``get_mskl()``, i.e. the Hub.
    plan:
        A :class:`~mskl_hub.model.ModelPlan`. Defaults to the plan shipped in
        the variant (``mskl_gen/model_gen.json``), which is the plan the
        skel was compiled against — the only one guaranteed to agree with it.
    weights:
        Path to a packed MSKL arena (``weights.hexmo.bin``). Required for a
        session that runs; optional for a transport-only session.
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
        # The interface comes from the artifact, not from a default: a signed
        # skel is only loadable under the name it was built and signed as.
        self.iface = iface
        self.arch = arch
        self.domain = domain
        self.domain_id = domain_id
        self.session_id = session_id
        self.layout: M.ArenaLayout | None = None
        self._manifest_data: dict | None = None
        self._pos = 0
        self._kernel_arch = None

    # -- lifecycle -----------------------------------------------------------

    def open(self, device_arch: str | None = None) -> "Session":
        """Map the arena and upload the model. Idempotent."""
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
        if self._device is None:
            self._device = SkelDevice(
                self.kernel.skel_dir,
                self.layout.total,
                iface=self.iface or self.kernel.iface,
                domain=self.domain,
                domain_id=self.domain_id,
                session_id=self.session_id,
            )
        self._check_arch(device_arch)
        M.upload(self._device.arena, self.plan, self.layout, self._manifest_data, self.weights)
        self.reset()
        return self

    def _check_arch(self, device_arch: str | None) -> None:
        """Refuse a v73 image on a host we know nothing about, and name the fix.

        A v73 skel runs on v81/v85, so this is a *warning* (returned, not
        raised) for those; it is an error only when the variant declares no
        overlap at all with what the driver reports.
        """
        reported = device_arch
        if reported is None and self._device is not None:
            info = dsp_info(self._device.rpc, self._device.domain_id)
            reported = (info.get("arch") or 0) & 0xFFFFFFFF
            reported = f"v{reported & 0xFF:x}" if reported else None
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

    def reset(self) -> None:
        """Zero the recurrent state and the position counter.

        The KV cache needs no clearing: attention only reads ``[0, pos)``.
        """
        self.plan  # noqa: B018 -- documented dependency
        lay = self.layout
        if lay is None:
            raise SessionError("session is not open")
        self.arena.write(lay.gdn_off, bytes(lay.gdn_bytes))
        self.arena.write(lay.conv_off, bytes(lay.conv_bytes))
        self._pos = 0

    def execute(self, opcode: int, bufs, scalars_) -> None:
        self.device.execute(opcode, bufs, scalars_)

    def decode_raw(self, token: int, *, n_layers: int | None = None, head: bool = True) -> None:
        """One fused token, exactly as the C ABI takes it."""
        lay = self.layout
        if lay is None:
            raise SessionError("session is not open")
        n = self.plan.n_layers if n_layers is None else n_layers
        self.device.execute(
            OP_DECODE, lay.views(), [int(token), self._pos, int(n), int(bool(head)), self.plan.spec_hash]
        )
        self._pos += 1

    def decode(self, token: int) -> StepResult:
        self.decode_raw(token)
        ctrl = self.state("ctrl", np.uint32, 16)
        return StepResult(token=int(ctrl[8]))

    def prefill(self, tokens) -> StepResult:
        """Teacher-forced prompt, one fused call per token, head on the last.

        This is the path MSKL consumers use: there is no batched prefill on this
        skel, and the per-token call *is* the fast path (a 5-token prompt costs
        5 x 17 ms, dominated by the weight stream, not by an upload).
        """
        tokens = [int(t) for t in tokens]
        if not tokens:
            raise SessionError("prefill needs at least one token")
        for i, t in enumerate(tokens):
            self.decode_raw(t, head=(i == len(tokens) - 1))
        ctrl = self.state("ctrl", np.uint32, 16)
        return StepResult(token=int(ctrl[8]))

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


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def load_plan(kernel: Kernel, model: str | None = None) -> M.ModelPlan:
    """The plan a variant (or one of its models) was built for.

    A variant always ships its default plan in ``mskl_gen/model_gen.json``; a
    multi-model variant additionally ships ``models/<name>/mskl_gen/`` (see
    ``scripts/add_model.py``). Selecting one is a *plan* choice, not a kernel
    choice: the same artifact serves every plan it was built against.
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
    s = Session(kernel=kernel, weights=weights, manifest=manifest, **kwargs)
    return s.open()
