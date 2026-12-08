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
        img = os.environ.get("SystemRoot", r"C:\Windows") + img[len(r"\SystemRoot"):]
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
            try:
                os.nice(19)
            except (AttributeError, OSError):
                pass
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


class SkelDevice:
    """An open skel handle plus one mapped arena.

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
    ):
        if arena_bytes <= 0 or arena_bytes > MAX_ARENA_BYTES:
            raise ValueError(f"arena_bytes {arena_bytes} is outside the 32-bit FastRPC limit")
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
            self.arena = MappedBuffer(self.rpc, arena_bytes, self.domain_id)
        except Exception:
            self.rpc.remote_handle64_close(self.handle)
            self.handle = c_uint64(0)
            raise
        if (dsp_info(self.rpc, self.domain_id).get("arch") or 0) & 0xFF >= 0x81:
            self.boost.start()

    # -- calls ---------------------------------------------------------------

    def execute(self, opcode: int, bufs, scalars_=()) -> None:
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
