"""Protocol, lifecycle, and addon integration tests for NPR Render Engine."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import importlib.util
import types

REPO_ROOT = Path(__file__).resolve().parent.parent
if "addon" not in sys.modules:
    pkg = types.ModuleType("addon")
    pkg.__path__ = [str(REPO_ROOT / "addon")]
    sys.modules["addon"] = pkg

from addon import _msgpack  # noqa: E402
from addon.daemon import CuteNPRDaemonClient, resolve_binary_path  # noqa: E402


def test_msgpack_roundtrip() -> None:
    sample = {
        "type": "UpdateMesh",
        "mesh_id": 1234567890123,
        "negative": -42,
        "large_neg": -2000000000,
        "flag": True,
        "none_val": None,
        "float_val": 3.1415926535,
        "arr": [0, 1, -1, "hello", [1.5, 2.5]],
        "blob": b"\x00\x01\x02\xff" * 256,
    }
    packed = _msgpack.packb(sample)
    unpacked = _msgpack.unpackb(packed)
    assert unpacked == sample, f"Mismatch: {unpacked!r} != {sample!r}"
    print("[PASS] test_msgpack_roundtrip")


def test_sidecar_gradient_and_crash_recovery() -> None:
    bin_path = resolve_binary_path()
    assert bin_path.is_file(), f"Missing binary: {bin_path}"

    daemon = CuteNPRDaemonClient()
    try:
        # 1. RGBA8 session + frame
        daemon.ensure_session(128, 96, pixel_format="rgba8", max_aovs=4)
        resp = daemon.render_frame(1, requested_aovs=["Combined"])
        assert not resp["shader_errors"], f"Unexpected shader errors: {resp['shader_errors']}"
        off = resp["aov_offsets"]["Combined"]
        mv8 = daemon.read_aov_view(off, 128 * 96 * 4)
        buf = np.frombuffer(mv8, dtype=np.uint8).reshape(96, 128, 4).copy()
        mv8.release()
        assert buf.max() > 200 and (buf.min() == 0 or buf[..., 3].min() == 255)
        assert int(buf[:, -1, 0].mean()) > int(buf[:, 0, 0].mean()), "Expected horizontal R gradient"
        # Bottom-up check: row 0 in Blender is bottom of image, so G should be higher at top (row -1)
        assert int(buf[-1, :, 1].mean()) > int(buf[0, :, 1].mean()), "Expected flipped-Y G gradient"

        # 2. RGBA32F session + frame
        daemon.ensure_session(64, 64, pixel_format="rgba32f", max_aovs=4)
        resp_f32 = daemon.render_frame(2, requested_aovs=["Combined"])
        assert not resp_f32["shader_errors"]
        off32 = resp_f32["aov_offsets"]["Combined"]
        mv32 = daemon.read_aov_view(off32, 64 * 64 * 16)
        fbuf = np.frombuffer(mv32, dtype="<f4").reshape(64, 64, 4).copy()
        mv32.release()
        assert float(fbuf[..., 3].min()) == 1.0

        # 3. Kill sidecar manually and verify automatic recovery on next render
        assert daemon._proc is not None
        daemon._proc.kill()
        daemon._proc.wait(timeout=3.0)

        recovered = False
        for attempt in range(2):
            try:
                daemon.ensure_session(64, 64, pixel_format="rgba8", max_aovs=4)
                resp_rec = daemon.render_frame(3, requested_aovs=["Combined"])
                assert not resp_rec["shader_errors"]
                recovered = True
                break
            except (BrokenPipeError, EOFError, OSError):
                if attempt == 0:
                    continue
                raise
        assert recovered, "Sidecar did not auto-recover after crash"
        print("[PASS] test_sidecar_gradient_and_crash_recovery")
    finally:
        daemon.shutdown()


def test_stdin_eof_watchdog() -> None:
    bin_path = resolve_binary_path()
    ipc_name = f"npr_watchdog_{os.getpid()}"
    proc = subprocess.Popen(
        [str(bin_path), "--ipc", ipc_name],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        line = proc.stdout.readline().decode("utf-8", errors="replace").strip()
        assert line == "READY", f"Expected READY, got {line!r}"
        assert proc.stdin is not None
        proc.stdin.close()
        rc = proc.wait(timeout=3.0)
        assert rc == 0, f"Expected clean exit 0 on stdin EOF, got {rc}"
        print("[PASS] test_stdin_eof_watchdog")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_msgpack_truncation_errors() -> None:
    truncated_cases = [
        b"",
        b"\xc4",
        b"\xc4\x04ab",
        b"\xc5\x00",
        b"\xc5\x00\x04ab",
        b"\xc6\x00\x00\x00\x04ab",
        b"\xd9",
        b"\xd9\x04ab",
        b"\xda\x00",
        b"\xda\x00\x04ab",
        b"\xdb\x00\x00\x00\x04ab",
        b"\xca\x00\x00",
        b"\xcb\x00\x00\x00\x00",
        b"\xcc",
        b"\xcd\x00",
        b"\xce\x00\x00",
        b"\xcf\x00\x00\x00",
        b"\xd0",
        b"\xd1\x00",
        b"\xd2\x00\x00",
        b"\xd3\x00\x00\x00",
        b"\xdc\x00",
        b"\xdc\x00\x02\x01",
        b"\xdd\x00\x00\x00\x02\x01",
        b"\xde\x00",
        b"\xde\x00\x01\xa1a",
        b"\xdf\x00\x00\x00\x01\xa1a",
        b"\xa2\xff\xfe",  # invalid UTF-8
    ]
    for raw in truncated_cases:
        try:
            _msgpack.unpackb(raw)
        except _msgpack.MsgPackError:
            continue
        raise AssertionError(f"Expected MsgPackError for malformed payload {raw!r}")
    print("[PASS] test_msgpack_truncation_errors")


def test_concurrent_daemons_unique_shm() -> None:
    d1 = CuteNPRDaemonClient()
    d2 = CuteNPRDaemonClient()
    try:
        d1.ensure_session(32, 32, pixel_format="rgba8", max_aovs=2)
        d2.ensure_session(32, 32, pixel_format="rgba8", max_aovs=2)
        assert d1._shm_name != d2._shm_name, f"SHM name collision: {d1._shm_name}"
        r1 = d1.render_frame(1, requested_aovs=["Combined"])
        r2 = d2.render_frame(1, requested_aovs=["Combined"])
        assert not r1["shader_errors"] and not r2["shader_errors"]
        print("[PASS] test_concurrent_daemons_unique_shm")
    finally:
        d1.shutdown()
        d2.shutdown()


def test_blender_headless_phase0_f12() -> None:
    blender = os.environ.get(
        "BLENDER_EXE",
        r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe",
    )
    if not os.path.isfile(blender):
        print("[SKIP] Blender 5.1 not found")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        out_prefix = os.path.join(tmpdir, "phase0_")
        script = f"""
import sys, os
sys.path.insert(0, {repr(str(REPO_ROOT))})
import addon
addon.register()
scene = bpy.context.scene
scene.render.engine = 'CUTE_NPR'
scene.render.resolution_x = 128
scene.render.resolution_y = 96
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = {repr(out_prefix)}
bpy.ops.render.render(write_still=True)
addon.unregister()
"""
        expr = "import bpy\n" + script
        res = subprocess.run(
            [blender, "--factory-startup", "--background", "--python-expr", expr],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 0, f"Blender failed:\n{res.stdout}\n{res.stderr}"
        out_png = Path(out_prefix + ".png")
        if not out_png.is_file():
            # Blender appends frame number when filepath has no extension depending on settings
            candidates = list(Path(tmpdir).glob("phase0_*.png"))
            assert candidates, f"No PNG generated in {tmpdir}. Output:\n{res.stdout}"
            out_png = candidates[0]
        assert out_png.stat().st_size > 200, f"Output PNG too small: {out_png.stat().st_size}"
        print(f"[PASS] test_blender_headless_phase0_f12 ({out_png.name}, {out_png.stat().st_size} bytes)")


if __name__ == "__main__":
    test_msgpack_roundtrip()
    test_msgpack_truncation_errors()
    test_concurrent_daemons_unique_shm()
    test_sidecar_gradient_and_crash_recovery()
    test_stdin_eof_watchdog()
    test_blender_headless_phase0_f12()
