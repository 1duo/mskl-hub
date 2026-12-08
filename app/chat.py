"""A small application on top of the MSKL Hub kernel.

This module is the point of the exercise: an application that *imports and
composes* the kernel instead of containing it. It knows about a chat template, a
tokenizer and a stream; it knows nothing about HVX, arenas, spec hashes or FastRPC
URIs. Everything device-shaped is behind `mskl_hub.Session`.

Composition, in order:

    kernel = get_mskl(...)            # resolved from the Hub (or a local build)
    plan   = load_plan(kernel)        # the model the build was compiled for
    session = Session(kernel, ...)    # maps the arena, uploads the weights
    session.generate(ids)             # greedy ids out

The application supplies the *model* (weights + tokenizer) and the *policy*
(template, stop tokens, sampling); the kernel supplies the arithmetic.

Usage as a CLI::

    python -m app.chat --model qwen3_5_0_8b \
        --weights .../weights.hexmo.bin --manifest .../manifest.json \
        --tokenizer <dir with tokenizer.json> \
        "The capital of France is"
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import mskl_hub

# The tokenizer this application expects. A tokenizer is *not* part of a kernel:
# it belongs to the model, and different consumers bring different ones.
DEFAULT_STOP = {"<|im_end|>", "<|endoftext|>", "<|end|>"}


@dataclass
class ChatConfig:
    """Everything the application decides, and nothing the kernel does."""

    model: str = "qwen3_5_0_8b"
    max_tokens: int = 32
    system: str | None = None
    stop: set[str] = field(default_factory=lambda: set(DEFAULT_STOP))
    stream: bool = True


class Tokenizer:
    """A minimal wrapper over `tokenizers`, so the app does not depend on transformers.

    ``decode(ids)`` joins a whole sequence; ``incremental()`` decodes one id at a
    time for streaming. Byte-level BPE tokenizers encode a leading space *into*
    the first token, so a naive per-id decode prints ``\\n4`` for every number;
    decoding the accumulated prefix and emitting only the new suffix handles that
    without a static special-case table.
    """

    def __init__(self, path: str | Path):
        from tokenizers import Tokenizer as _T  # noqa: PLC0415

        p = Path(path)
        if p.is_dir():
            p = p / "tokenizer.json"
        self._t = _T.from_file(str(p))

    def encode(self, text: str) -> list[int]:
        return self._t.encode(text, add_special_tokens=True).ids

    def decode(self, ids) -> str:
        return self._t.decode(list(ids), skip_special_tokens=False)

    def incremental(self):
        return _Incremental(self)


class _Incremental:
    """Emit only the text a new token adds, by diffing decoded prefixes."""

    def __init__(self, tokenizer: Tokenizer):
        self._t = tokenizer
        self._ids: list[int] = []
        self._text = ""

    def push(self, token: int) -> str:
        self._ids.append(int(token))
        text = self._t.decode(self._ids)
        piece = text[len(self._text):]
        self._text = text
        return piece


class Chat:
    """A greedy chat loop over a MSKL session."""

    def __init__(self, session: mskl_hub.Session, tokenizer: Tokenizer | None = None,
                 config: ChatConfig | None = None):
        self.session = session
        self.tok = tokenizer
        self.cfg = config or ChatConfig()

    # -- prompt ------------------------------------------------------------

    def prompt_ids(self, text: str) -> list[int]:
        if self.tok is None:
            raise RuntimeError("this Chat has no tokenizer; pass token ids directly")
        if self.cfg.system:
            text = f"{self.cfg.system}\n\n{text}"
        return self.tok.encode(text)

    # -- generation --------------------------------------------------------

    def reply(self, text: str) -> str:
        ids = self.prompt_ids(text)
        out: list[int] = []
        t0 = time.perf_counter()
        first = None
        nxt = self.session.prefill(ids).token
        inc = self.tok.incremental() if self.tok else None
        if inc is not None:
            inc.push(next(iter(ids)))  # seed the decode prefix with the prompt start
        for _ in range(self.cfg.max_tokens):
            piece = inc.push(nxt) if inc is not None else str(nxt)
            if piece.strip() in self.cfg.stop or piece in self.cfg.stop:
                break
            if first is None:
                first = time.perf_counter() - t0
            out.append(nxt)
            if self.cfg.stream:
                sys.stdout.write(piece)
                sys.stdout.flush()
            nxt = self.session.decode(nxt).token
        if self.cfg.stream:
            sys.stdout.write("\n")
        _ = first
        return self.tok.decode(out) if self.tok else "".join(map(str, out))


def build_session(kernel_dir: str | None, weights: str, manifest: str, **kw) -> mskl_hub.Session:
    """The composition step, in one function an application can call."""
    kernel = mskl_hub.get_mskl(local=kernel_dir) if kernel_dir else mskl_hub.get_mskl()
    return mskl_hub.Session(kernel, weights=weights, manifest=manifest, **kw).open()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prompt", nargs="?", default="The capital of France is")
    ap.add_argument("--kernel", help="local variant directory (default: the Hub)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--tokenizer", help="tokenizer.json or its directory")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--system")
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--tokens", help="comma-separated prompt ids (skips the tokenizer)")
    args = ap.parse_args(argv)

    s = build_session(args.kernel, args.weights, args.manifest)
    try:
        cfg = ChatConfig(max_tokens=args.max_tokens, system=args.system, stream=not args.no_stream)
        tok = Tokenizer(args.tokenizer) if args.tokenizer else None
        chat = Chat(s, tok, cfg)
        if args.tokens:
            ids = [int(t) for t in args.tokens.split(",")]
            out = s.generate(ids, max_tokens=args.max_tokens)
            print(ids, "->", out)
        else:
            print(chat.reply(args.prompt))
        return 0
    finally:
        s.close()


if __name__ == "__main__":
    raise SystemExit(main())
