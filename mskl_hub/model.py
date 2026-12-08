"""The model plan: everything the kernel needs to know about a model, in Python.

A plan is *data*. It is derived from the `model_gen.json` a consumer already
generates for the skel (the same file the C runtime and the Mojo kernels are
compiled against), plus the packed weight manifest. Nothing here re-derives
shapes from a checkpoint: a plan that disagrees with the skel is a bug we want
to hear about at plan time, not at the first invoke.

The two identities that matter:

``spec_hash``
    The first 32 bits of ``ModelSpec.digest()``. The device runtime refuses a
    command whose ``spec_hash`` differs from the one it was compiled with
    (``REFUSE_SPEC_HASH_MISMATCH``). A plan carries it so the refusal becomes a
    Python exception with the two hashes printed.

``kernel_abi``
    ``metadata.json["mskl"]["kernel_abi"]`` of the loaded variant. A plan built
    for ABI 4 must not be run on an ABI 3 skel: the entry-point signature changed.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Offset-table geometry, mirrored from MSKL's spec.py. This is the ABI, not a
# policy: the device runtime indexes the table by these constants.
TABLE_PER_LAYER = 16
T_EMBED = 43
T_HEAD = 42
T_FNORM = 44
T_LAYER0 = 45
LAYOUT_MAGIC = 0x35335131  # 'Q3.5' -- identical to the consumer layout codec
LAYOUT_VERSION = 5

# Schedule word: low byte = primitive, high bytes = ordinal among layers of that primitive.
SCHED_ATTN, SCHED_GDN, SCHED_CONV, SCHED_INKLING = 1, 2, 3, 4
SCHED_KIND = {"attention": SCHED_ATTN, "gdn": SCHED_GDN, "conv": SCHED_CONV, "inkling": SCHED_INKLING}

# Weight-format kind ids, mirrored from MSKL's formats (KIND_*).
KIND_ID = {"f32": 8, "q4_0": 0, "q4_1": 1, "q8_0": 2, "q5_k": 3, "q6_k": 4, "q6c": 5, "t2": 6, "f16": 7, "nvfp4": 9}


#: The device opcode table (runtime.c). One entry per fused operation.
OP_DECODE, OP_GEMV, OP_TEST, OP_PREFILL, OP_KV8 = 1, 2, 3, 4, 5

#: `run_head` flag bits for OP_DECODE. Bit 2 (`head_only`) runs just the final
#: norm and the LM head over a residual already in X -- that is what a batched
#: prefill leaves behind, and a full step there would re-run the layers and
#: append a duplicate KV entry.
FLAG_HEAD = 1
FLAG_PROFILE = 2
FLAG_HEAD_ONLY = 4


class PlanError(ValueError):
    """A plan cannot be built, or it disagrees with the skel/weights it is used with."""


def align_up(n: int, a: int = 128) -> int:
    return (n + a - 1) // a * a


@dataclass(frozen=True)
class StateSlot:
    name: str
    index: int
    bytes: int


@dataclass
class ModelPlan:
    """A model's device contract, independent of where its weights live."""

    name: str
    spec_hash: int
    ctx: int
    vocab: int
    hidden: int
    inter: int
    layers: list[dict]
    schedule: list[int]
    plan_words: list[int]
    state: list[StateSlot]
    sizes: dict
    embed_tensor: str
    head_tensor: str
    final_norm_tensor: str
    norm_eps: float
    device: str = "x_elite"
    target: str = "v73"
    source: str = "hexmo"
    #: Offset-table geometry of the *compiled* runtime. ``{"table_words": 442,
    #: "t_layer0": 34, "table_per_layer": 16, "t_embed": 32, ...}``. Carried
    #: explicitly because it changed between spec revisions (34 -> 45 words) and
    #: a plan that guesses is rejected by the device.
    table_geometry: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict, repr=False)

    # -- derived geometry ----------------------------------------------------

    #: Offset-table layout keys that may be overridden by the plan's geometry.
    t_embed: int = T_EMBED
    t_head: int = T_HEAD
    t_fnorm: int = T_FNORM
    t_layer0: int = T_LAYER0
    table_per_layer: int = TABLE_PER_LAYER

    def __post_init__(self):
        g = self.table_geometry or {}
        for key, attr in (("t_embed", "t_embed"), ("t_head", "t_head"), ("t_fnorm", "t_fnorm"),
                          ("t_layer0", "t_layer0"), ("table_per_layer", "table_per_layer")):
            if key in g:
                object.__setattr__(self, attr, int(g[key]))

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def n_attn(self) -> int:
        return sum(l["kind"] == "attention" for l in self.layers)

    @property
    def n_gdn(self) -> int:
        return sum(l["kind"] == "gdn" for l in self.layers)

    @property
    def table_words(self) -> int:
        # Geometry comes from the *compiled* runtime, never from a Python
        # re-derivation: the offset-table head grew from 34 to 45 words between
        # spec revisions, and a plan that assumes the wrong one is silently
        # rejected by the device (REFUSE_CONTROL_TABLE_INVALID).
        if "table_words" in self.table_geometry:
            return int(self.table_geometry["table_words"])
        if self.t_layer0 and self.table_per_layer:
            return self.t_layer0 + self.n_layers * (self.table_per_layer + 1)
        raise PlanError(
            f"{self.name}: the plan does not record the offset-table geometry."
            " It is a compiled fact (table_words / t_layer0 / table_per_layer) and"
            " cannot be re-derived; the builder must record it as `table`."
        )

    @property
    def state_bytes(self) -> int:
        # sum(align_up(slot)), not the final elapsed offset: a zero-sized slot
        # still consumes one alignment quantum, and the compiled runtime's
        # HEXMO_STATE_TOTAL is built the same way.
        return sum(align_up(s.bytes) for s in self.state)

    @property
    def state_offset(self) -> dict[str, int]:
        out, cur = {}, 0
        for s in self.state:
            out[s.name] = cur
            cur = align_up(cur + s.bytes)
        return out

    @property
    def pf_row_floats(self) -> int:
        """fp32 floats per prompt row in the OP_PREFILL work area.

        A generated fact, never a re-derivation: the value must equal the
        compiled runtime's ``PF_ROW_FLOATS``, and the two sides have drifted
        across spec revisions before. If a generated tree does not carry it we
        refuse rather than guess.
        """
        if "pf_row_floats" in self.sizes:
            return int(self.sizes["pf_row_floats"])
        raise PlanError(
            f"{self.name}: model_gen.json has no sizes.pf_row_floats."
            " It is a generated fact (the runtime's PF_ROW_FLOATS) and cannot be"
            " re-derived here; regenerate the model tree with the MSKL toolchain."
        )

    @property
    def chatter(self) -> dict:
        """Everything that must match the skel, for an error message or a build record."""
        return {
            "model": self.name,
            "spec_hash": f"{self.spec_hash:08x}",
            "layers": self.n_layers,
            "n_attn": self.n_attn,
            "state_bytes": self.state_bytes,
            "n_gdn": self.n_gdn,
            "ctx": self.ctx,
            "vocab": self.vocab,
            "hidden": self.hidden,
            "inter": self.inter,
        }

    # -- construction --------------------------------------------------------

    @classmethod
    def from_generated(cls, gen_json: str | Path, *, device: str | None = None, target: str | None = None) -> "ModelPlan":
        d = json.loads(Path(gen_json).read_text())
        state = [StateSlot(s["name"], int(s["index"]), int(s["bytes"])) for s in d["state"]]
        return cls(
            name=d["name"],
            spec_hash=int(d["spec_hash"], 16) if isinstance(d.get("spec_hash"), str) else int(d.get("spec_hash", 0)),
            ctx=int(d["ctx"]),
            vocab=int(d["vocab"]),
            hidden=int(d["hidden"]),
            inter=int(d["inter"]),
            layers=list(d["layers"]),
            schedule=[int(x) for x in d["schedule"]],
            plan_words=[int(x) for x in d.get("plan", [])],
            state=state,
            sizes=dict(d["sizes"]),
            embed_tensor=d["embed_tensor"],
            head_tensor=d.get("head_tensor") or d["embed_tensor"],
            final_norm_tensor=d["final_norm_tensor"],
            norm_eps=float(d.get("norm_eps", 1e-6)),
            device=device or d.get("device", "x_elite"),
            target=target or d.get("target", "v73"),
            table_geometry=dict(d.get("table", {})),
            raw=d,
        )

    # -- validation ----------------------------------------------------------

    def check_against(self, generated: "ModelPlan") -> None:
        """Refuse a plan whose shapes or hash differ from the skel it will drive."""
        if self.spec_hash != generated.spec_hash:
            raise PlanError(
                f"{self.name}: spec hash {self.spec_hash:08x} does not match the skel's {generated.spec_hash:08x}."
                " The weights/layout were generated from a different model spec revision than the build;"
                " regenerate both (see docs/REBUILD.md)."
            )
        a, b = self.chatter, generated.chatter
        for k in ("layers", "ctx", "vocab", "hidden", "inter", "state_bytes"):
            if a[k] != b[k]:
                raise PlanError(f"{self.name}: plan {k}={a[k]} but the skel was built for {b[k]}")


# --------------------------------------------------------------------------
# Arena image
# --------------------------------------------------------------------------


@dataclass
class ArenaLayout:
    """Byte map of the one arena the kernel is invoked with.

    ``[0, weights_bytes)`` weights, then KV, GDN state, conv history, RoPE
    tables, the offset table, then non-reinterpreted scratch state.
    """

    weights_bytes: int
    kv_off: int
    kv_bytes: int
    gdn_off: int
    gdn_bytes: int
    conv_off: int
    conv_bytes: int
    rope_off: int
    rope_bytes: int
    table_off: int
    table_words: int
    state_off: int
    state_bytes: int
    state_offs: dict
    total: int

    def header_words(self, plan: ModelPlan) -> list[int]:
        return [
            LAYOUT_MAGIC,
            LAYOUT_VERSION,
            self.weights_bytes,
            self.kv_off,
            self.gdn_off,
            self.conv_off,
            self.rope_off,
            self.table_off,
            self.state_off,
            self.state_bytes,
            self.total,
            self.state_offs["ctrl"],
            self.state_offs["logits"],
            self.table_words,
            self.rope_bytes,
            self.kv_bytes,
            self.gdn_bytes,
            self.conv_bytes,
            plan.ctx,
            plan.vocab,
            plan.hidden,
            plan.n_layers,
            plan.n_attn,
            plan.n_gdn,
            int(plan.sizes["act_stride"]),
            plan.spec_hash,
            plan.pf_row_floats,
        ]
    def views(self) -> list[tuple[int, int]]:
        """The seven (offset, size) views OP_DECODE takes, in order."""
        return [
            (0, self.weights_bytes),
            (self.table_off, self.table_words * 4),
            (self.state_off, self.state_bytes),
            (self.kv_off, self.kv_bytes),
            (self.gdn_off, self.gdn_bytes),
            (self.conv_off, self.conv_bytes),
            (self.rope_off, self.rope_bytes),
        ]


def arena_layout(plan: ModelPlan, weights_bytes: int) -> ArenaLayout:
    kv_off = weights_bytes
    gdn_off = kv_off + align_up(int(plan.sizes["kv_bytes"]))
    conv_off = gdn_off + align_up(int(plan.sizes["gdn_bytes"]))
    rope_off = conv_off + align_up(int(plan.sizes["conv_bytes"]))
    table_off = rope_off + align_up(int(plan.sizes["rope_bytes"]))
    state_off = align_up(table_off + plan.table_words * 4)
    return ArenaLayout(
        weights_bytes=weights_bytes,
        kv_off=kv_off,
        kv_bytes=int(plan.sizes["kv_bytes"]),
        gdn_off=gdn_off,
        gdn_bytes=int(plan.sizes["gdn_bytes"]),
        conv_off=conv_off,
        conv_bytes=int(plan.sizes["conv_bytes"]),
        rope_off=rope_off,
        rope_bytes=int(plan.sizes["rope_bytes"]),
        table_off=table_off,
        table_words=plan.table_words,
        state_off=state_off,
        state_bytes=plan.state_bytes,
        state_offs=plan.state_offset,
        total=state_off + plan.state_bytes,
    )


def rope_tables(plan: ModelPlan) -> np.ndarray:
    """Concatenated per-variant ``[cos: CTX x half fp32][sin: CTX x half fp32]``.

    Mirrors MSKL's ``layout.rope_tables``: ``zero_tail`` leaves the trailing
    frequency pairs unrotated (LFM3's partial RoPE); Qwen is the
    ``freq_dim = dim, zero_tail = 0`` case.
    """
    out = []
    for r in plan.raw.get("ropes", []):
        dim = int(r["dim"])
        half = dim // 2
        freq_dim = int(r.get("freq_dim") or dim)
        zero_tail = int(r.get("zero_tail", 0))
        nz = half - zero_tail
        inv = 1.0 / (float(r["theta"]) ** (np.arange(0, 2 * nz, 2, dtype=np.float64) / freq_dim))
        if zero_tail:
            inv = np.concatenate([inv, np.zeros(zero_tail, dtype=np.float64)])
        ang = np.arange(plan.ctx, dtype=np.float64)[:, None] * inv[None, :]
        out.append(
            np.concatenate([np.cos(ang).astype(np.float32).ravel(), np.sin(ang).astype(np.float32).ravel()])
        )
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def build_table(plan: ModelPlan, manifest: dict) -> tuple[np.ndarray, int]:
    """The offset table OP_DECODE reads, and the packed weight extent.

    Slot meaning comes from the generated ``weights`` map: ``common`` tensors are
    addressed by name and ``kinds`` maps each layer kind's binder to a slot.
    """
    tensors = {t["name"]: t for t in manifest["tensors"]}
    weights_bytes = align_up(max(t["offset"] + t["nbytes"] for t in manifest["tensors"]))

    table = np.zeros(plan.table_words, np.uint64)
    table[0] = plan.n_layers
    for name, off in plan.state_offset.items():
        slot = next(s.index for s in plan.state if s.name == name)
        # A zero-sized slot gets no offset: the consumer's table leaves it 0 so
        # an absent buffer can never alias a real one.
        table[slot] = off if next(s.bytes for s in plan.state if s.name == name) else 0

    def tensor(name: str) -> dict:
        try:
            return tensors[name]
        except KeyError:
            raise PlanError(f"{plan.name}: packed weights have no tensor {name!r}") from None

    table[plan.t_embed] = tensor(plan.embed_tensor)["offset"]
    table[plan.t_head] = tensor(plan.head_tensor)["offset"]
    table[plan.t_fnorm] = tensor(plan.final_norm_tensor)["offset"]

    common = plan.raw["weights"]["common"]
    kinds = plan.raw["weights"]["kinds"]
    for li, layer in enumerate(plan.layers):
        src = layer["source"] if layer.get("source") is not None else li
        base = f"blk.{src}."
        w = plan.t_layer0 + li * plan.table_per_layer
        for binding in common:
            table[w + int(binding["slot"])] = tensor(base + binding["name"])["offset"]
        for binding in kinds[layer["kind"]]:
            table[w + int(binding["slot"])] = tensor(base + binding["name"])["offset"]
        down = tensor(base + "ffn_down.weight")
        want = KIND_ID[down["kind"]]
        table[w + 5] = want
        table[w + 15] = plan.schedule[li]
    plan_base = plan.t_layer0 + plan.n_layers * plan.table_per_layer
    for li, word in enumerate(plan.plan_words):
        table[plan_base + li] = word
    return table, weights_bytes


def upload(arena, plan: ModelPlan, lay: ArenaLayout, manifest: dict, weights_path: str | Path) -> None:
    """Fill a mapped arena: weights, RoPE tables, offset table.

    The weight copy is chunked so a 512 MiB blob does not become a second
    resident allocation, and the layout is recomputed here rather than trusted
    from a side file: a stale ``layout.bin`` is exactly the failure mode that
    makes a correct skel refuse a correct model.
    """
    total = Path(weights_path).stat().st_size
    if total != lay.weights_bytes:
        raise PlanError(
            f"{plan.name}: {weights_path} is {total} bytes but the manifest describes {lay.weights_bytes};"
            " re-export the weights"
        )
    with open(weights_path, "rb") as fh:
        off = 0
        while True:
            chunk = fh.read(64 << 20)
            if not chunk:
                break
            arena.write(off, chunk)
            off += len(chunk)
    arena.write(lay.rope_off, rope_tables(plan).tobytes())
    table, _ = build_table(plan, manifest)
    arena.write(lay.table_off, table.astype("<u4").tobytes())
