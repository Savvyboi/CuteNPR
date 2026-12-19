"""Sidecar daemon lifecycle manager, Named Pipe / UDS IPC client, and SharedMemory buffer."""

from __future__ import annotations

import collections
import ctypes
import ctypes.wintypes
from multiprocessing import shared_memory
import os
from pathlib import Path
import queue
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Any

from . import _msgpack

MAX_FRAME_BYTES = 256 * 1024 * 1024
_PIPE_WRITE_CHUNK = 1024 * 1024
_SHM_SEQ_LOCK = threading.Lock()
_SHM_GLOBAL_SEQ = 0


def _next_shm_name() -> str:
    global _SHM_GLOBAL_SEQ
    with _SHM_SEQ_LOCK:
        _SHM_GLOBAL_SEQ += 1
        seq = _SHM_GLOBAL_SEQ
    return f"cnpr_{os.getpid()}_{seq}"[:28]

if sys.platform == "win32":
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _GENERIC_READ = 0x80000000
    _GENERIC_WRITE = 0x40000000
    _OPEN_EXISTING = 3
    _INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    _kernel32.CreateFileW.argtypes = [
        ctypes.wintypes.LPCWSTR,
        ctypes.wintypes.DWORD,
        ctypes.wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.wintypes.DWORD,
        ctypes.wintypes.DWORD,
        ctypes.wintypes.HANDLE,
    ]
    _kernel32.CreateFileW.restype = ctypes.wintypes.HANDLE

    _kernel32.ReadFile.argtypes = [
        ctypes.wintypes.HANDLE,
        ctypes.c_void_p,
        ctypes.wintypes.DWORD,
        ctypes.POINTER(ctypes.wintypes.DWORD),
        ctypes.c_void_p,
    ]
    _kernel32.ReadFile.restype = ctypes.wintypes.BOOL

    _kernel32.WriteFile.argtypes = [
        ctypes.wintypes.HANDLE,
        ctypes.c_void_p,
        ctypes.wintypes.DWORD,
        ctypes.POINTER(ctypes.wintypes.DWORD),
        ctypes.c_void_p,
    ]
    _kernel32.WriteFile.restype = ctypes.wintypes.BOOL

    _kernel32.CloseHandle.argtypes = [ctypes.wintypes.HANDLE]
    _kernel32.CloseHandle.restype = ctypes.wintypes.BOOL

    _kernel32.WaitNamedPipeW.argtypes = [
        ctypes.wintypes.LPCWSTR,
        ctypes.wintypes.DWORD,
    ]
    _kernel32.WaitNamedPipeW.restype = ctypes.wintypes.BOOL


class _WinPipeChannel:
    """Blocking exact-length Win32 Named Pipe transport."""

    def __init__(self, pipe_name: str) -> None:
        path = rf"\\.\pipe\{pipe_name}"
        handle = None
        for _ in range(50):
            handle = _kernel32.CreateFileW(
                path,
                _GENERIC_READ | _GENERIC_WRITE,
                0,
                None,
                _OPEN_EXISTING,
                0,
                None,
            )
            if handle != _INVALID_HANDLE_VALUE and handle is not None:
                break
            err = ctypes.get_last_error()
            if err == 231:  # ERROR_PIPE_BUSY
                _kernel32.WaitNamedPipeW(path, 200)
            else:
                time.sleep(0.02)
        else:
            err = ctypes.get_last_error()
            raise OSError(f"Failed to connect to named pipe {path}: WinError {err}")
        self._handle = handle

    def write_all(self, data: bytes) -> None:
        mv = memoryview(data)
        total = 0
        written = ctypes.wintypes.DWORD(0)
        while total < len(mv):
            end = min(total + _PIPE_WRITE_CHUNK, len(mv))
            chunk = mv[total:end]
            buf = (ctypes.c_ubyte * len(chunk)).from_buffer_copy(chunk)
            ok = _kernel32.WriteFile(
                self._handle,
                buf,
                len(chunk),
                ctypes.byref(written),
                None,
            )
            if not ok:
                err = ctypes.get_last_error()
                raise BrokenPipeError(f"Pipe WriteFile failed: WinError {err}")
            if written.value == 0:
                raise BrokenPipeError("Pipe WriteFile wrote 0 bytes")
            total += written.value

    def read_exact(self, n: int) -> bytes:
        out = bytearray(n)
        read_bytes = ctypes.wintypes.DWORD(0)
        total = 0
        while total < n:
            rem = min(n - total, _PIPE_WRITE_CHUNK)
            buf = (ctypes.c_ubyte * rem)()
            ok = _kernel32.ReadFile(
                self._handle,
                buf,
                rem,
                ctypes.byref(read_bytes),
                None,
            )
            if not ok:
                err = ctypes.get_last_error()
                raise BrokenPipeError(f"Pipe ReadFile failed: WinError {err}")
            if read_bytes.value == 0:
                raise EOFError("Pipe ReadFile hit EOF")
            out[total : total + read_bytes.value] = bytes(buf[: read_bytes.value])
            total += read_bytes.value
        return bytes(out)

    def close(self) -> None:
        if self._handle not in (None, _INVALID_HANDLE_VALUE):
            _kernel32.CloseHandle(self._handle)
            self._handle = None


class _UnixSocketChannel:
    """Blocking exact-length Unix Domain Socket transport."""

    def __init__(self, ipc_name: str) -> None:
        path = f"/tmp/{ipc_name}.sock"
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        for _ in range(50):
            try:
                sock.connect(path)
                break
            except OSError:
                time.sleep(0.02)
        else:
            sock.close()
            raise OSError(f"Failed to connect to Unix socket {path}")
        self._sock = sock

    def write_all(self, data: bytes) -> None:
        self._sock.sendall(data)

    def read_exact(self, n: int) -> bytes:
        out = bytearray()
        while len(out) < n:
            chunk = self._sock.recv(n - len(out))
            if not chunk:
                raise EOFError("Unix socket EOF")
            out.extend(chunk)
        return bytes(out)

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None


def resolve_binary_path() -> Path:
    """Locate the bundled cutenpr-engine binary or dev build fallback."""
    addon_dir = Path(__file__).resolve().parent
    exe_name = "cutenpr-engine.exe" if sys.platform == "win32" else "cutenpr-engine"
    candidates = [
        addon_dir / "bin" / exe_name,
        addon_dir.parent / "engine" / "target" / "release" / exe_name,
        addon_dir.parent / "engine" / "target" / "debug" / exe_name,
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"CuteNPR sidecar binary '{exe_name}' not found. Checked: {[str(c) for c in candidates]}"
    )


def resolve_shader_dir() -> Path:
    """Locate shaders directory (bundled inside addon or in repo engine/shaders)."""
    addon_dir = Path(__file__).resolve().parent
    for cand in (addon_dir / "shaders", addon_dir.parent / "engine" / "shaders"):
        if cand.is_dir():
            return cand
    return addon_dir / "shaders"


class CuteNPRDaemonClient:
    """Manages the Rust sidecar process, IPC connection, and shared memory."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._channel: _WinPipeChannel | _UnixSocketChannel | None = None
        self._shm: shared_memory.SharedMemory | None = None
        self._shm_name: str = ""
        self._shm_seq: int = 0
        self._ipc_seq: int = 0
        self._width: int = 0
        self._height: int = 0
        self._pixel_format: str = ""
        self._max_aovs: int = 8
        self._slot: int = 0
        self._stderr_lines: collections.deque[str] = collections.deque(maxlen=200)
        self._stderr_thread: threading.Thread | None = None
        self._generation: int = 0
        self.last_sync_owner: int = 0
        self.status_banner: str = ""
        self.last_shader_errors: list[dict[str, Any]] = []
        self.last_graph_json: str = ""
        self.needs_full_sync: bool = True

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def is_alive(self) -> bool:
        return (
            self._proc is not None
            and self._proc.poll() is None
            and self._channel is not None
        )

    @property
    def stderr_tail(self) -> str:
        return "\n".join(self._stderr_lines)

    def _drain_stderr(self, pipe) -> None:
        try:
            for raw_line in iter(pipe.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").rstrip()
                if line:
                    self._stderr_lines.append(line)
        except Exception:
            pass

    def _cleanup_connection(self) -> None:
        if self._channel is not None:
            try:
                self._channel.close()
            except Exception:
                pass
            self._channel = None

        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
            except Exception:
                pass
            if self._proc.poll() is None:
                try:
                    self._proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=1.5)
            self._proc = None

        self.last_graph_json = ""
        self._close_shm()

    def _close_shm(self) -> None:
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            try:
                self._shm.unlink()
            except Exception:
                pass
            self._shm = None
            self._shm_name = ""

    def shutdown(self) -> None:
        with self._lock:
            if self.is_alive:
                try:
                    self._send_and_recv({"type": "Shutdown"})
                except Exception:
                    pass
            self._cleanup_connection()

    def ensure_started(self) -> None:
        with self._lock:
            if self.is_alive:
                return
            if self._proc is not None or self._channel is not None:
                self.status_banner = "CuteNPR sidecar restarting after disconnect..."
                self._cleanup_connection()
                self.needs_full_sync = True

            bin_path = resolve_binary_path()
            shader_dir = resolve_shader_dir()
            self._ipc_seq += 1
            ipc_name = f"cutenpr_{os.getpid()}_{self._ipc_seq}_{int(time.time() * 1000) % 100000}"

            creationflags = 0
            if sys.platform == "win32":
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

            cmd = [str(bin_path), "--ipc", ipc_name]
            if shader_dir.is_dir():
                cmd.extend(["--shader-dir", str(shader_dir)])

            self._stderr_lines.clear()
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=creationflags,
            )
            self._proc = proc
            if proc.stderr is not None:
                t = threading.Thread(
                    target=self._drain_stderr,
                    args=(proc.stderr,),
                    daemon=True,
                )
                t.start()
                self._stderr_thread = t

            # Non-blocking READY handshake via reader thread + Queue timeout
            ready_q: queue.Queue[str] = queue.Queue()

            def _read_stdout_ready() -> None:
                try:
                    if proc.stdout is None:
                        return
                    sent_ready = False
                    for raw in iter(proc.stdout.readline, b""):
                        if not sent_ready:
                            s = raw.decode("utf-8", errors="replace").strip()
                            if s:
                                ready_q.put(s)
                                if s == "READY":
                                    sent_ready = True
                except Exception:
                    pass

            t_out = threading.Thread(target=_read_stdout_ready, daemon=True)
            t_out.start()

            deadline = time.monotonic() + 10.0
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    rc = proc.returncode
                    tail = self.stderr_tail
                    self._cleanup_connection()
                    raise RuntimeError(
                        f"CuteNPR sidecar exited prematurely ({rc}): {tail}"
                    )
                try:
                    line = ready_q.get(timeout=0.05)
                    if line == "READY":
                        ready = True
                        break
                except queue.Empty:
                    continue

            if not ready:
                tail = self.stderr_tail
                self._cleanup_connection()
                raise RuntimeError(
                    f"CuteNPR sidecar timed out waiting for READY: {tail}"
                )

            try:
                if sys.platform == "win32":
                    self._channel = _WinPipeChannel(ipc_name)
                else:
                    self._channel = _UnixSocketChannel(ipc_name)
            except Exception:
                self._cleanup_connection()
                raise
            self._generation += 1
            self.last_sync_owner = 0
            self.last_graph_json = ""
            self.needs_full_sync = True

    def ensure_session(
        self,
        width: int,
        height: int,
        pixel_format: str = "rgba8",
        max_aovs: int = 8,
    ) -> None:
        width = max(1, int(width))
        height = max(1, int(height))
        with self._lock:
            self.ensure_started()
            if (
                self._shm is not None
                and self._width == width
                and self._height == height
                and self._pixel_format == pixel_format
                and self._max_aovs == max_aovs
            ):
                return

            self._close_shm()
            bpp = 4 if pixel_format == "rgba8" else 16
            slot_bytes = width * height * bpp * max(1, max_aovs)
            total_bytes = slot_bytes * 2

            shm_name = _next_shm_name()
            self._shm = shared_memory.SharedMemory(
                name=shm_name,
                create=True,
                size=total_bytes,
            )
            self._shm_name = self._shm.name
            self._width = width
            self._height = height
            self._pixel_format = pixel_format
            self._max_aovs = max_aovs

            try:
                resp = self.request(
                    {
                        "type": "InitSession",
                        "width": width,
                        "height": height,
                        "shm_name": self._shm_name,
                        "pixel_format": pixel_format,
                        "max_aovs": max_aovs,
                    }
                )
                if not resp.get("ok", False):
                    raise RuntimeError(f"InitSession failed: {resp.get('message')}")
            except Exception:
                self._close_shm()
                self._width = 0
                self._height = 0
                self._pixel_format = ""
                raise

    def _send_and_recv(self, msg: dict[str, Any]) -> dict[str, Any]:
        if self._channel is None:
            raise BrokenPipeError("IPC channel not connected")
        payload = _msgpack.packb(msg)
        header = struct.pack("<I", len(payload))
        self._channel.write_all(header + payload)
        resp_hdr = self._channel.read_exact(4)
        (resp_len,) = struct.unpack("<I", resp_hdr)
        if resp_len == 0 or resp_len > MAX_FRAME_BYTES:
            raise RuntimeError(f"Invalid response frame size: {resp_len}")
        resp_body = self._channel.read_exact(resp_len)
        decoded = _msgpack.unpackb(resp_body)
        if not isinstance(decoded, dict):
            raise RuntimeError(f"Unexpected response payload type: {type(decoded)}")
        return decoded

    def request(self, msg: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.ensure_started()
            try:
                return self._send_and_recv(msg)
            except (BrokenPipeError, EOFError, OSError) as exc:
                self.status_banner = f"CuteNPR sidecar interrupted ({exc}); will auto-restart"
                self._cleanup_connection()
                self.needs_full_sync = True
                raise

    def render_frame(
        self,
        frame_id: int,
        requested_aovs: list[str] | None = None,
        reset_history: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            self._slot = (self._slot + 1) % 2
            resp = self.request(
                {
                    "type": "RenderFrame",
                    "frame_id": int(frame_id),
                    "target_slot": int(self._slot),
                    "requested_aovs": requested_aovs or ["Combined"],
                    "reset_history": bool(reset_history),
                }
            )
            self.last_shader_errors = resp.get("shader_errors", [])
            if self.last_shader_errors:
                first = self.last_shader_errors[0]
                self.status_banner = (
                    f"WGSL Error ({first.get('file')}:{first.get('line')}): {first.get('message')}"
                )
            elif self.status_banner.startswith("WGSL Error") or self.status_banner.startswith("CuteNPR sidecar"):
                self.status_banner = ""
            return resp

    def read_aov_view(self, aov_offset: int, byte_len: int) -> memoryview:
        if self._shm is None or self._shm.buf is None:
            raise RuntimeError("Shared memory is not initialized")
        if aov_offset < 0 or byte_len < 0 or aov_offset + byte_len > len(self._shm.buf):
            raise ValueError(
                f"Shared memory read out of bounds: offset={aov_offset} len={byte_len} cap={len(self._shm.buf)}"
            )
        return memoryview(self._shm.buf)[aov_offset : aov_offset + byte_len]


# Backwards-compatible alias
NPRDaemonClient = CuteNPRDaemonClient

_GLOBAL_DAEMON: CuteNPRDaemonClient | None = None


def get_daemon() -> CuteNPRDaemonClient:
    global _GLOBAL_DAEMON
    if _GLOBAL_DAEMON is None:
        _GLOBAL_DAEMON = CuteNPRDaemonClient()
    return _GLOBAL_DAEMON


def shutdown_daemon() -> None:
    global _GLOBAL_DAEMON
    if _GLOBAL_DAEMON is not None:
        _GLOBAL_DAEMON.shutdown()
        _GLOBAL_DAEMON = None
