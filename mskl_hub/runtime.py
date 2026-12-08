"""FastRPC transport for a Hub-delivered MSKL skel.

This module is the only place that knows about ``libcdsprpc``. Everything above
it (``mskl_hub.session``, ``mskl_hub.generate``) is transport agnostic.

It is a deliberate, behaviour-preserving adaptation of the ctypes client the
MSKL submodule consumers already use: the invoke shape, the command encoding,
the mapped-arena contract and the refusal handling are identical, because those
are what make a decode step cost ~17 ms on an X Elite. What is new is the
*deployment* rule — the skel and its catalog come from the Hub variant
directory instead of a hand-copied folder, so loading is: resolve variant,
verify digest, install into a stable per-arch directory, open.

Platform notes
--------------
Windows: the Compute DSP loader refuses an unsigned skel. The Hub variant ships
``libmskl.cat`` (signed with the user's NPU signing certificate, the same trust
anchor the Mojo/Hexagon SDK setup installs) beside ``libmskl_skel.so``. If the
catalog is not trusted on this machine, ``Session.open()`` raises with the exact
``certutil``/``Import-Certificate`` command to run rather than a bare
``AEE_EUNABLETOLOAD``.

Linux/Android: the FastRPC daemon resolves ``libmskl_skel.so`` by basename from
its own search path, so ``install=True`` copies it to ``/usr/lib/rfsa/adsp``
(overridable with ``MSKL_ADSP_DIR``).
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import platform
import threading
import time
from ctypes import (
    CDLL,
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_int,
    c_size_t,
    c_uint32,
    c_uint64,
    c_void_p,
    sizeof,
)
from pathlib import Path

CDSP = 3
CTRL_UNSIGNED_MODULE = 2  # DSPRPC_CONTROL_UNSIGNED_MODULE
RPCMEM_HEAP_SYSTEM = 25
RPCMEM_DEFAULT_FLAGS = int(os.environ.get("MSKL_RPCMEM_FLAGS", "1"))  # 1 = cached, 0 = uncached

# qaic method ids. open/close have their own C entry points.
M_EXECUTE, M_STATS, M_EXECUTE_SPLIT, M_EXECUTE_WINDOW = 2, 3, 4, 5

AEE = {
    0x80000406: "AEE_EUNABLETOLOAD",
    0x80000472: "AEE_ECONNREFUSED",
    0x80000442: "AEE_ENOSUCHSYMBOL",
    0x8000040E: "AEE_EBADPARM",
    0x8000040D: "AEE_EBADSTATE",
    0x80000400: "AEE_EOFFSET",
}

# A single invoke argument of 2 GiB or more is not delivered on X Elite; a
# DSP process has ~1 GiB regions on IQ-9075. A layout above 2 GiB uses split
# mode with every invoke buffer at most SEGMENT_MAX.
MAX_ARENA_BYTES = 0x7FFF_FFFF
SEGMENT_MAX = 1 << 30
SEGMENT_GRAIN = 2 << 20

ADSP_SEARCH = (
    "/usr/lib/rfsa/adsp",
    "/vendor/lib/rfsa/adsp",
    "/lib/rfsa/adsp",
    "/dsp",
    "/usr/lib/dsp",
)


class TransportError(RuntimeError):
    """The driver refused a call, or the skel could not be loaded."""


def describe(rc: int) -> str:
    rc &= 0xFFFFFFFF
    return f"0x{rc:08x} {AEE.get(rc, '?')}"


def _grain(n: int) -> int:
    return (n + SEGMENT_GRAIN - 1) // SEGMENT_GRAIN * SEGMENT_GRAIN


class RemoteBuf(Structure):
    _fields_ = [("pv", c_void_p), ("nLen", c_size_t)]


class UnsignedModule(Structure):
    _fields_ = [("domain", c_int), ("enable", c_int)]


class _Capability(Structure):
    _fields_ = [("domain", c_uint32), ("attribute_ID", c_uint32), ("capability", c_uint32)]


# remote_dsp_attributes (Hexagon SDK incs/remote.h) that identify a target.
DSPRPC_GET_DSP_INFO = 2
DSP_ATTRS = {"unsigned_pd": 1, "hvx_128b_units": 3, "vtcm_bytes": 4, "arch": 6}


def scalars(method: int, in_bufs: int, out_bufs: int) -> int:
    return (method & 0x1F) << 24 | (in_bufs & 0xFF) << 16 | (out_bufs & 0xFF) << 8


def driver_store() -> str:
    """Windows: the NPU driver directory beside the qcnspmcdm service."""
    import winreg

    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Services\qcnspmcdm") as k:
        img = winreg.QueryValueEx(k, "ImagePath")[0].strip('"')
    if img.startswith(r"\SystemRoot"):
        img = os.environ.get("SYSTEMROOT", r"C:\Windows") + img[len(r"\SystemRoot"):]
    p = Path(img).parent
    if not (p / "libcdsprpc.dll").is_file():
        raise FileNotFoundError(f"no libcdsprpc.dll next to {img}")
    return str(p)


def load_fastrpc(store: str | None = None):
    if os.name == "nt":
        os.add_dll_directory(store)
        f = CDLL(os.path.join(store, "libcdsprpc.dll"))
    else:
        path = os.environ.get("MSKL_FASTRPC_LIB")
        if not path:
            from ctypes.util import find_library

            path = find_library("cdsprpc") or "libcdsprpc.so.1"
        f = CDLL(path)
    f.remote_session_control.argtypes = [c_uint32, c_void_p, c_uint32]
    f.remote_handle64_open.argtypes = [c_char_p, POINTER(c_uint64)]
    f.remote_handle64_invoke.argtypes = [c_uint64, c_uint32, POINTER(RemoteBuf)]
    f.remote_handle64_close.argtypes = [c_uint64]
    if hasattr(f, "rpcmem_init"):
        f.rpcmem_init.restype = None
    f.rpcmem_alloc2.argtypes = [c_int, c_uint32, c_size_t]
    f.rpcmem_alloc2.restype = c_void_p
    f.rpcmem_to_fd.argtypes = [c_void_p]
    f.fastrpc_mmap.argtypes = [c_int, c_int, c_void_p, c_int, c_size_t, c_int]
    f.fastrpc_munmap.argtypes = [c_int, c_int, c_void_p, c_size_t]
    f.rpcmem_free.argtypes = [c_void_p]
    f.rpcmem_free.restype = None
    f.remote_handle_control.argtypes = [c_uint32, c_void_p, c_uint32]
    return f


def dsp_info(rpc, domain_id: int = CDSP) -> dict:
    """What the driver reports for a domain; needs no skel.

    ``arch`` is the Hexagon version (0x73, 0x81, 0x85). An attribute the driver
    refuses is ``None`` rather than an error: this is discovery, and a missing
    attribute must not stop a session that otherwise works.
    """
    out = {}
    for name, attr in DSP_ATTRS.items():
        cap = _Capability(domain_id, attr, 0)
        rc = rpc.remote_handle_control(DSPRPC_GET_DSP_INFO, byref(cap), sizeof(cap))
        out[name] = cap.capability if rc == 0 else None
    arch = out["arch"]
    out["arch_name"] = f"v{arch & 0xFF:x}" if arch is not None else None
    return out


class _Boost:
    """The v81+ host-load policy: spin at idle priority only while steps run.

    On X2 Elite the DSP decodes faster while the host CPU is busy; on v73 the
    thread is never started. Kept here so a Hub consumer measures the same state
    a native consumer does.
    """

    HOT_NS = 200_000_000

    def __init__(self):
        self._stop = threading.Event()
        self._last = 0
        self._thread = None

    def start(self):
        if self._thread is not None:
            return
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="mskl-boost", daemon=True)
        self._thread.start()

    def touch(self):
        self._last = time.monotonic_ns()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run(self):
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadPriority(ctypes.windll.kernel32.GetCurrentThread(), -15)
        else:
            with contextlib.suppress(AttributeError, OSError):
                os.nice(19)
        while not self._stop.is_set():
            if time.monotonic_ns() - self._last < self.HOT_NS:
                until = time.monotonic_ns() + 1_000_000
                while time.monotonic_ns() < until and not self._stop.is_set():
                    pass
            else:
                self._stop.wait(0.005)


class MappedBuffer:
    """An rpcmem allocation mapped into the DSP address space, addressed by offset."""

    def __init__(self, rpc, nbytes: int, domain_id: int = CDSP):
        self.rpc, self.nbytes, self.domain_id = rpc, nbytes, domain_id
        self.owns_memory = True
        self.ptr = rpc.rpcmem_alloc2(RPCMEM_HEAP_SYSTEM, RPCMEM_DEFAULT_FLAGS, nbytes)
        if not self.ptr:
            raise MemoryError(f"rpcmem_alloc2({nbytes}) failed")
        self.fd = rpc.rpcmem_to_fd(self.ptr)
        if self.fd < 0:
            rpc.rpcmem_free(self.ptr)
            raise OSError(f"rpcmem_to_fd({nbytes}) failed")
        rc = rpc.fastrpc_mmap(self.domain_id, self.fd, self.ptr, 0, nbytes, 0)
        if rc:
            rpc.rpcmem_free(self.ptr)
            raise TransportError(f"fastrpc_mmap({nbytes}): {describe(rc)}")

    @classmethod
    def from_existing(cls, rpc, domain_id: int, ptr, fd, nbytes: int) -> MappedBuffer:
        """Map a buffer that already holds data, keeping the caller's allocation."""
        self = cls.__new__(cls)
        self.rpc, self.nbytes, self.domain_id = rpc, nbytes, domain_id
        self.ptr, self.fd = ptr, fd
        self.owns_memory = False
        rc = rpc.fastrpc_mmap(domain_id, fd, ptr, 0, nbytes, 0)
        if rc:
            raise OSError(f"fastrpc_mmap({nbytes}): {describe(rc)}")
        return self

    def write(self, off: int, data) -> None:
        if off < 0 or off + len(data) > self.nbytes:
            raise ValueError("write outside arena")
        ctypes.memmove(self.ptr + off, data, len(data))

    def read(self, off: int, n: int) -> bytes:
        if off < 0 or off + n > self.nbytes:
            raise ValueError("read outside arena")
        return ctypes.string_at(self.ptr + off, n)

    def close(self):
        if self.ptr:
            self.rpc.fastrpc_munmap(self.domain_id, self.fd, self.ptr, self.nbytes)
            if self.owns_memory:
                self.rpc.rpcmem_free(self.ptr)
            self.ptr = None


def split_points(manifest_tensors, weights_bytes: int, total: int, limit: int = SEGMENT_MAX) -> tuple[int, int]:
    """Two tensor boundaries so ``[0,s0)``, ``[s0,s1)`` and ``[s1,total)`` each fit one invoke buffer.

    No tensor may straddle a segment. The call arena ``[s1,total)`` is kept smallest,
    because it is the one that also carries KV/state/RoPE/table.
    """
    starts = sorted({t["offset"] for t in manifest_tensors if t["offset"] > 0} | {weights_bytes})

    def fits(n: int) -> bool:
        return _grain(n) <= limit

    s0 = max((x for x in starts if fits(x)), default=None)
    if s0 is None:
        raise ValueError("no tensor boundary fits the first segment")
    s1 = max((x for x in starts if x > s0 and fits(x - s0)), default=None)
    if s1 is None or not fits(total - s1):
        raise ValueError(f"a {total}-byte layout does not fit three {limit}-byte invoke buffers")
    return s0, s1


class SplitArena:
    """A layout arena whose weights live in three pieces: two weight-only mappings
    and the head of the call arena, which also carries KV/state/RoPE/table.

    Layout offsets stay as generated: ``[0,s0)`` is segment 0, ``[s0,s1)`` is
    segment 1, and ``[s1,total)`` is the call arena rebased to 0. ``write``/``read``
    take layout offsets, so the upload path is unchanged.
    """

    def __init__(self, rpc, domain_id: int, weights_bytes: int, total: int, s0: int, s1: int):
        if not 0 < s0 < s1 <= weights_bytes < total or s0 % 128 or s1 % 128:
            raise ValueError(f"bad split ({s0}, {s1}) for weights {weights_bytes} / total {total}")
        self.weights_bytes, self.nbytes, self.s0, self.s1 = weights_bytes, total, s0, s1
        self.parts = []
        self.sizes = (s0, s1 - s0, total - s1)
        try:
            for size in self.sizes:
                if _grain(size) > SEGMENT_MAX:
                    raise ValueError(f"segment of {size} bytes exceeds the {SEGMENT_MAX}-byte invoke limit")
                self.parts.append(MappedBuffer(rpc, _grain(size), domain_id))
        except Exception:
            self.close()
            raise
        self.bases = (0, s0, s1)

    def _spans(self, off: int, n: int):
        if off < 0 or off + n > self.nbytes:
            raise ValueError("access outside arena")
        for base, size, part in zip(self.bases, self.sizes, self.parts, strict=True):
            lo, hi = max(off, base), min(off + n, base + size)
            if lo < hi:
                yield part, lo - base, lo - off, hi - lo

    def write(self, off: int, data) -> None:
        data = bytes(data)
        for part, poff, doff, size in self._spans(off, len(data)):
            part.write(poff, data if size == len(data) else data[doff:doff + size])

    def read(self, off: int, n: int) -> bytes:
        out = bytearray(n)
        for part, poff, doff, size in self._spans(off, n):
            out[doff:doff + size] = part.read(poff, size)
        return bytes(out)

    def close(self):
        for part in self.parts:
            part.close()
        self.parts = []


def _copy_slices(dst, src, size: int, threads: int) -> None:
    """Copy ``size`` bytes dst <- src over ``threads`` slices (memmove releases the GIL)."""
    if threads <= 1 or size < (64 << 20):
        ctypes.memmove(dst, src, size)
        return
    bounds = [size * i // threads for i in range(threads + 1)]
    ts = [
        threading.Thread(
            target=ctypes.memmove,
            args=(dst + bounds[i], src + bounds[i], bounds[i + 1] - bounds[i]),
        )
        for i in range(threads)
    ]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


class WindowArena:
    """The state arena plus the model's weight windows.

    A model whose packed weights exceed the CDSP's address space is packed into
    contiguous windows. The weights stay resident in host memory, one rpcmem
    buffer per window, and the device sees two mappings for the whole session: the
    state arena and one *window slot* sized to the largest window. Before each
    invoke the window's bytes are copied into the slot.

    Why a copy and not a remap: the DSP can hold about 3.5 GiB of mappings, so only
    one window fits next to the state anyway, and repeatedly mapping and releasing
    ~1.9 GiB windows wedges the driver (``0x200``: after a few cycles every mapping
    and even an invoke is refused, in roughly 1 of 4 sessions). One mapping created
    at open plus a ~26 GiB/s copy makes decode deterministic.

    ``write``/``read`` take state-arena offsets; ``write_window`` fills a window
    from the packed blob.
    """

    def __init__(self, rpc, domain_id: int, state_bytes: int, windows, resident: int = 0):
        self.rpc, self.domain_id = rpc, domain_id
        self.windows = [(int(w[0]), int(w[1]), int(w[2]), int(w[3])) for w in windows]
        self.state = MappedBuffer(rpc, _grain(state_bytes), domain_id)
        self.nbytes = self.state.nbytes
        self.bufs = []
        self.resident_bufs: dict[int, MappedBuffer] = {}
        self.resident = max(0, int(resident))
        # The copy is memory-bandwidth bound: one thread reaches ~25 GiB/s and two
        # ~30 GiB/s; four is neutral against two, so two is the default.
        self.copy_threads = max(1, int(os.environ.get("MSKL_WINDOW_COPY_THREADS", "2")))
        self.copy_s = 0.0
        self.largest = 0
        try:
            for index, (_off, nbytes, _lo, _n) in enumerate(self.windows):
                if _grain(nbytes) >= 2 << 30:
                    raise ValueError(f"window {index} of {nbytes} bytes is too large for one invoke argument")
                ptr = rpc.rpcmem_alloc2(RPCMEM_HEAP_SYSTEM, RPCMEM_DEFAULT_FLAGS, _grain(nbytes))
                if not ptr:
                    raise MemoryError(f"rpcmem_alloc2({nbytes}) failed for window {index}")
                self.bufs.append((ptr, rpc.rpcmem_to_fd(ptr), _grain(nbytes)))
                self.largest = max(self.largest, _grain(nbytes))
            # The slot first: every non-resident window needs it, so a refused
            # resident map must not cost the session.
            self.slot = MappedBuffer(rpc, self.largest, domain_id)
            for index in range(min(self.resident, len(self.bufs))):
                ptr, fd, size = self.bufs[index]
                try:
                    self.resident_bufs[index] = MappedBuffer.from_existing(rpc, domain_id, ptr, fd, size)
                except OSError:
                    break
        except Exception:
            self.close()
            raise

    def write(self, off: int, data) -> None:
        self.state.write(off, data)

    def read(self, off: int, n: int) -> bytes:
        return self.state.read(off, n)

    def write_window(self, index: int, data) -> None:
        """Copy one window's bytes from the packed blob into its host buffer."""
        ptr, _fd, size = self.bufs[index]
        if len(data) > size:
            raise ValueError(f"window {index}: {len(data)} bytes do not fit {size}")
        ctypes.memmove(ptr, bytes(data), len(data))

    def acquire(self, index: int) -> tuple[int, int]:
        """Return (pointer, size) to invoke window ``index`` from."""
        res = self.resident_bufs.get(index)
        if res is not None:
            return res.ptr, self.bufs[index][2]
        ptr, _fd, size = self.bufs[index]
        ctypes.memmove(self.slot.ptr, ptr, size)
        return self.slot.ptr, size

    def release(self, index: int) -> None:
        """Symmetric with :meth:`acquire`; a slot copy needs no teardown."""
        return

    def close(self):
        for ptr, _fd, _size in self.bufs:
            self.rpc.rpcmem_free(ptr)
        self.bufs = []
        for buf in self.resident_bufs.values():
            buf.close()
        self.resident_bufs = {}
        if getattr(self, "slot", None) is not None:
            self.slot.close()
            self.slot = None
        if getattr(self, "state", None) is not None:
            self.state.close()
            self.state = None


class SkelDevice:
    """An open skel handle plus one mapped arena.

    Three arena shapes, chosen by the layout, exactly as the FastRPC IDL defines
    them:

    ``MappedBuffer``
        one call arena; weights, KV, state, RoPE and the table all inside it.
    ``SplitArena``
        a layout larger than one 2 GiB invoke argument: the weights are two extra
        mappings and the call arena starts at ``s1`` (``execute_split``).
    ``WindowArena``
        a layout larger than the CDSP address space: only the state is mapped, and
        one weight window at a time is invoked (``execute_window``).

    ``bufs`` are ``(offset, size)`` views into the arena. The command header is
    sent from an ordinary (unregistered) buffer so FastRPC copies it into the
    message: with a mapped command buffer, a valid call following a rejected one
    of a different length was observed to carry the previous header.
    """

    def __init__(
        self,
        skel_dir: str | Path,
        arena_bytes: int,
        *,
        iface: str = "mskl",
        domain: str | None = None,
        domain_id: int | None = None,
        session_id: int | None = None,
        preflight: bool = True,
        weights_bytes: int | None = None,
        split: tuple[int, int] | None = None,
        windows=None,
        resident: int = 0,
    ):
        self.split = split
        self.windows = windows
        if split is None and windows is None and (arena_bytes <= 0 or arena_bytes > MAX_ARENA_BYTES):
            raise ValueError(
                f"arena of {arena_bytes} bytes is outside the 32-bit FastRPC limit;"
                " build a split or a windowed device instead (see session.py)"
            )
        self.skel_dir = str(Path(skel_dir).resolve())
        self.iface = iface
        self.domain = domain or os.environ.get("MSKL_DOMAIN", "cdsp")
        domain_id_env = os.environ.get("MSKL_DOMAIN_ID")
        if domain_id is not None:
            self.domain_id = int(domain_id)
        elif domain_id_env is not None:
            self.domain_id = int(domain_id_env)
        elif self.domain == "cdsp":
            self.domain_id = CDSP
        else:
            raise ValueError(f"set domain_id for FastRPC domain {self.domain!r}")
        if session_id is None:
            env = os.environ.get("MSKL_SESSION_ID")
            session_id = int(env) if env is not None else (0 if os.name != "nt" else None)
        self.session_id = session_id
        if preflight:
            check_deployment(self.skel_dir, self.iface)

        self.rpc = load_fastrpc(driver_store() if os.name == "nt" else None)
        if hasattr(self.rpc, "rpcmem_init"):
            self.rpc.rpcmem_init()
        self.boost = _Boost()
        um = UnsignedModule(self.domain_id, 1)
        self.session_control_rc = self.rpc.remote_session_control(
            CTRL_UNSIGNED_MODULE, byref(um), sizeof(um)
        )
        if os.name == "nt":
            base = "file:///" + self.skel_dir
            sep = "\\"
            session = ""
        else:
            base = "file:///"
            sep = ""
            session = f"&_session={self.session_id}"
        uri = (
            base + sep + f"lib{self.iface}_skel.so?{self.iface}_skel_handle_invoke"
            f"&_modver=1.0&_dom={self.domain}{session}"
        ).encode()
        self.handle = c_uint64(0)
        rc = self.rpc.remote_handle64_open(uri, byref(self.handle))
        if rc:
            hint = ""
            if os.name != "nt":
                hint = (
                    f"; install lib{self.iface}_skel.so in the daemon search path "
                    "(e.g. /usr/lib/rfsa/adsp)"
                )
            elif rc & 0xFFFFFFFF == 0x80000406:
                hint = (
                    "; the driver rejected the unsigned image. Confirm the shipped catalog is"
                    " trusted: Get-AuthenticodeSignature <dir>\\libmskl.cat"
                )
            if self.session_control_rc:
                hint += f"; unsigned-module control returned {describe(self.session_control_rc)}"
            raise TransportError(f"skel open failed: {describe(rc)}{hint}")
        try:
            if windows is not None:
                self.arena = WindowArena(self.rpc, self.domain_id, arena_bytes, windows, resident)
            elif split is None:
                self.arena = MappedBuffer(self.rpc, arena_bytes, self.domain_id)
            else:
                self.arena = SplitArena(
                    self.rpc, self.domain_id, weights_bytes, arena_bytes, split[0], split[1]
                )
        except Exception:
            self.rpc.remote_handle64_close(self.handle)
            self.handle = c_uint64(0)
            raise
        if (dsp_info(self.rpc, self.domain_id).get("arch") or 0) & 0xFF >= 0x81:
            self.boost.start()

    # -- calls ---------------------------------------------------------------

    def execute(self, opcode: int, bufs, scalars_=()) -> None:  # noqa: RET503 -- split path returns explicit None
        self.boost.touch()
        bufs = list(bufs)
        scalars_ = list(scalars_)
        for off, size in bufs:
            if off < 0 or size < 0 or off > self.arena.nbytes or off + size > self.arena.nbytes or off % 128:
                raise ValueError(
                    f"arena view ({off}, {size}) is outside the {self.arena.nbytes}-byte arena"
                    " or is not 128-byte aligned"
                )
        words = [1, opcode, len(bufs), len(scalars_)]
        for off, size in bufs:
            words += [off, size]
        words += [s & 0xFFFFFFFF for s in scalars_]
        if self.split is not None:
            return self._execute_split(opcode, bufs, words)
        cmd = (c_uint32 * len(words))(*[w & 0xFFFFFFFF for w in words])
        lengths = (c_uint32 * 3)(self.arena.nbytes, self.arena.nbytes, len(words))
        args = (RemoteBuf * 4)(
            RemoteBuf(ctypes.addressof(lengths), sizeof(lengths)),
            RemoteBuf(self.arena.ptr, self.arena.nbytes),
            RemoteBuf(ctypes.addressof(cmd), sizeof(cmd)),
            RemoteBuf(self.arena.ptr, self.arena.nbytes),
        )
        rc = self.rpc.remote_handle64_invoke(self.handle, scalars(M_EXECUTE, 3, 1), args)
        if rc:
            raise TransportError(f"execute op {opcode}: {describe(rc)}")

    def _execute_split(self, opcode: int, bufs, words) -> None:
        """Decode with the weights in three pieces.

        Views are layout offsets; the weights view is a placeholder (the DSP forms
        it from the segments) and every other view is rebased by ``s1``.
        """
        a = self.arena
        if opcode not in (1, 4, 5) or not bufs or bufs[0][0] != 0:
            raise ValueError("split mode runs OP_DECODE / OP_PREFILL / OP_KV8 with the weights as view 0")
        rebased = [(0, 0)]
        for off, size in bufs[1:]:
            if size and off < a.weights_bytes:
                raise ValueError(f"view ({off}, {size}) points into the split weights")
            rebased.append((off - a.s1 if size else 0, size))
        words = words[:4] + [x for v in rebased for x in v] + words[4 + 2 * len(bufs):]
        cmd = (c_uint32 * len(words))(*[w & 0xFFFFFFFF for w in words])
        w0, w1, tail = a.parts
        prim = (c_uint32 * 8)(w0.nbytes, w1.nbytes, tail.nbytes, tail.nbytes, len(words),
                              a.s0, a.s1, a.weights_bytes)
        args = (RemoteBuf * 6)(
            RemoteBuf(ctypes.addressof(prim), sizeof(prim)),
            RemoteBuf(w0.ptr, w0.nbytes),
            RemoteBuf(w1.ptr, w1.nbytes),
            RemoteBuf(tail.ptr, tail.nbytes),
            RemoteBuf(ctypes.addressof(cmd), sizeof(cmd)),
            RemoteBuf(tail.ptr, tail.nbytes),
        )
        rc = self.rpc.remote_handle64_invoke(self.handle, scalars(M_EXECUTE_SPLIT, 5, 1), args)
        if rc:
            raise TransportError(f"execute_split op {opcode}: {describe(rc)}")

    def execute_window(self, index: int, opcode: int, bufs, scalars_=()) -> None:
        """Run one op out of weight window ``index``.

        Views are state-arena offsets; the weights are the window's own buffer,
        copied into the slot for this call.
        """
        a = self.arena
        if not isinstance(a, WindowArena):
            raise TypeError("execute_window on a device without weight windows")
        self.boost.touch()
        bufs = list(bufs)
        scalars_ = list(scalars_)
        for off, size in bufs:
            if off < 0 or size < 0 or off > a.nbytes or off + size > a.nbytes or off % 128:
                raise ValueError(f"state view ({off}, {size}) is outside the {a.nbytes}-byte arena")
        words = [1, opcode, len(bufs), len(scalars_)]
        for off, size in bufs:
            words += [off, size]
        words += [s & 0xFFFFFFFF for s in scalars_]
        cmd = (c_uint32 * len(words))(*[w & 0xFFFFFFFF for w in words])
        ptr, size = a.acquire(index)
        st = a.state
        prim = (c_uint32 * 4)(size, st.nbytes, st.nbytes, len(words))
        args = (RemoteBuf * 5)(
            RemoteBuf(ctypes.addressof(prim), sizeof(prim)),
            RemoteBuf(ptr, size),
            RemoteBuf(st.ptr, st.nbytes),
            RemoteBuf(ctypes.addressof(cmd), sizeof(cmd)),
            RemoteBuf(st.ptr, st.nbytes),
        )
        try:
            rc = self.rpc.remote_handle64_invoke(self.handle, scalars(M_EXECUTE_WINDOW, 4, 1), args)
        finally:
            a.release(index)
        if rc:
            raise TransportError(f"execute_window op {opcode}: {describe(rc)}")

    def stats(self) -> list[int]:
        """Runtime counters (32 words); word 13 is the last refusal code.

        One buffer in (the sequence length), one out, exactly as the IDL
        declares. Sending no input buffer returns AEE_EBADPARM; sending the
        output buffer as an input makes the device return 0x200.
        """
        vals = (c_uint32 * 32)()
        lens = (c_uint32 * 1)(32)
        rc = self.rpc.remote_handle64_invoke(
            self.handle,
            scalars(M_STATS, 1, 1),
            (RemoteBuf * 2)(RemoteBuf(ctypes.addressof(lens), sizeof(lens)),
                            RemoteBuf(ctypes.addressof(vals), sizeof(vals))),
        )
        if rc:
            raise TransportError(f"stats: {describe(rc)}")
        return list(vals)

    def close(self):
        self.boost.stop()
        if getattr(self, "arena", None) is not None:
            self.arena.close()
            self.arena = None
        if getattr(self, "handle", None) is not None and self.handle.value:
            self.rpc.remote_handle64_close(self.handle)
            self.handle = c_uint64(0)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


#: A symbol present in a skel's dynamic symbol table means the kernel behind the
#: opcode was linked into that build. The ELF is on disk next to the package, so
#: this is a fact about the artifact, not a guess about the ABI.
#:
#: The entry points carry the FastRPC interface name, not the library name: a skel
#: built with ``-DHEXMO_IFACE=hexmo`` exports ``hexmo_prefill``, one built with
#: ``-DHEXMO_IFACE=mskl`` exports ``mskl_prefill``. Probing the hard-coded ``mskl``
#: name reported every capability as absent on the deployed image.
CAPABILITY_SUFFIXES = {
    "prefill": "_prefill",
    "decode_steps": "_decode_steps",
    "kv8": "_kv8_convert",
}


def probe_capabilities(skel_path: str | Path, iface: str | None = None) -> dict[str, bool]:
    """Which entry points this skel actually carries.

    The MSKL ABI declares ``mskl_decode_steps``, ``mskl_prefill`` and the KV8
    conversion, but not every build links them: the deployed v73 image has
    ``hexmo_prefill``, a 4-byte ``hexmo_kv8_convert`` stub, and no
    ``decode_steps`` at all. A wrapper that promises an op the image lacks turns a
    clear "unsupported" into ``AEE_EBADPARM``, so the ops are advertised from the
    binary.

    A stubbed function is still a symbol, so this cannot detect a stub; it detects
    absence. ``stats[30]`` (``prefill_max_m``) is the stronger signal for prefill
    and is checked once a device is open.
    """
    try:
        blob = Path(skel_path).read_bytes()
    except OSError:
        return dict.fromkeys(CAPABILITY_SUFFIXES, False)
    prefixes = [iface] if iface else ["mskl", "hexmo"]
    out = {}
    for name, suffix in CAPABILITY_SUFFIXES.items():
        out[name] = any(f"{p}{suffix}".encode() in blob for p in prefixes if p)
    return out


def check_deployment(skel_dir: str | Path, iface: str = "mskl", adsp_dir: str | None = None) -> None:
    """Fail early with the rule the platform actually enforces."""
    if os.name == "nt":
        d = Path(skel_dir)
        skel, cat = d / f"lib{iface}_skel.so", d / f"lib{iface}.cat"
        if not skel.is_file() or not cat.is_file():
            raise FileNotFoundError(
                f"a signed skel is required on Windows: expected {skel.name} and {cat.name} in {d}"
            )
        return
    dirs = [Path(adsp_dir or os.environ.get("MSKL_ADSP_DIR"))] if (adsp_dir or os.environ.get("MSKL_ADSP_DIR")) else [
        Path(p) for p in ADSP_SEARCH
    ]
    if not any((d / f"lib{iface}_skel.so").is_file() for d in dirs):
        raise FileNotFoundError(
            f"skel lib{iface}_skel.so is not in the FastRPC daemon search path "
            f"({', '.join(map(str, dirs))}); copy it there or set MSKL_ADSP_DIR"
        )


def host_target() -> str:
    """The host triple a variant declares in ``metadata.backend.system``."""
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    return f"{machine}-{platform.system().lower()}"
