"""Bug & Regression QA suite runner (Rust clippy/tests, Python protocol/edge-case suites, Blender extension validation)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_asset_sync() -> dict[str, Any]:
    """Verify addon/shaders matches engine/shaders and addon/bin binary is fresh."""
    t0 = time.perf_counter()
    issues: list[str] = []

    eng_shaders = REPO_ROOT / "engine" / "shaders"
    add_shaders = REPO_ROOT / "addon" / "shaders"
    if not eng_shaders.is_dir() or not add_shaders.is_dir():
        issues.append("Missing engine/shaders or addon/shaders directory")
    else:
        eng_map = {
            p.relative_to(eng_shaders).as_posix(): _sha256(p)
            for p in eng_shaders.rglob("*")
            if p.is_file()
        }
        add_map = {
            p.relative_to(add_shaders).as_posix(): _sha256(p)
            for p in add_shaders.rglob("*")
            if p.is_file()
        }
        missing = sorted(set(eng_map) - set(add_map))
        extra = sorted(set(add_map) - set(eng_map))
        mismatched = sorted(k for k in (set(eng_map) & set(add_map)) if eng_map[k] != add_map[k])
        if missing:
            issues.append(f"Missing in addon/shaders: {missing[:5]}")
        if extra:
            issues.append(f"Extra in addon/shaders: {extra[:5]}")
        if mismatched:
            issues.append(f"Shader SHA-256 mismatch (sync engine/shaders -> addon/shaders): {mismatched[:5]}")

    bin_name = "cutenpr-engine.exe" if sys.platform == "win32" else "cutenpr-engine"
    addon_bin = REPO_ROOT / "addon" / "bin" / bin_name
    release_bin = REPO_ROOT / "engine" / "target" / "release" / bin_name

    if not addon_bin.is_file():
        issues.append(f"Missing bundled binary: {addon_bin}")
    else:
        bin_mtime = addon_bin.stat().st_mtime
        src_files = list((REPO_ROOT / "engine" / "src").rglob("*.rs"))
        cargo_toml = REPO_ROOT / "engine" / "Cargo.toml"
        if cargo_toml.is_file():
            src_files.append(cargo_toml)
        if src_files:
            newest_mtime, newest_src = max((p.stat().st_mtime, p) for p in src_files)
            if newest_mtime > bin_mtime + 2.0:
                rel = newest_src.relative_to(REPO_ROOT).as_posix()
                issues.append(
                    f"Stale addon/bin/{bin_name}: {rel} is newer. "
                    f"Run `cargo build --release` and copy to addon/bin/{bin_name}."
                )
        if release_bin.is_file() and _sha256(release_bin) != _sha256(addon_bin):
            issues.append(
                f"addon/bin/{bin_name} differs from engine/target/release/{bin_name}. "
                f"Copy the release binary into addon/bin/{bin_name}."
            )

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if issues:
        return {
            "id": "asset_sync_check",
            "name": "Shader & Binary Asset Sync Check",
            "category": "bug",
            "passed": False,
            "duration_ms": dt_ms,
            "summary": issues[0][:120],
            "output": "\n".join(issues),
        }
    return {
        "id": "asset_sync_check",
        "name": "Shader & Binary Asset Sync Check",
        "category": "bug",
        "passed": True,
        "duration_ms": dt_ms,
        "summary": "engine/shaders == addon/shaders & binary fresh",
        "output": "OK",
    }


def _run_step(
    step_id: str,
    name: str,
    cmd: list[str],
    cwd: Path,
    timeout: int = 240,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    combined = (res.stdout + ("\n" + res.stderr if res.stderr.strip() else "")).strip()

    pass_lines = len(re.findall(r"\[PASS\]", combined))
    rust_match = re.search(r"test result:\s*(\w+)\.\s*(\d+)\s*passed;\s*(\d+)\s*failed", combined)
    if rust_match:
        summary = f"{rust_match.group(2)} passed, {rust_match.group(3)} failed"
    elif pass_lines:
        summary = f"{pass_lines} checks passed" if res.returncode == 0 else f"exit {res.returncode} ({pass_lines} passed)"
    elif res.returncode == 0:
        summary = "OK"
    else:
        last_line = combined.splitlines()[-1] if combined else f"exit {res.returncode}"
        summary = last_line[:120]

    return {
        "id": step_id,
        "name": name,
        "category": "bug",
        "passed": res.returncode == 0,
        "duration_ms": dt_ms,
        "summary": summary,
        "output": combined[-12000:],  # Cap embedded log size
    }


def run_bug_qa(blender_exe: str, quick: bool = False) -> dict[str, Any]:
    """Execute automated bug, lint, unit, integration, and packaging validation checks."""
    t_start = time.perf_counter()
    env = os.environ.copy()
    env["BLENDER_EXE"] = blender_exe

    checks = [
        _check_asset_sync(),
        _run_step(
            "cargo_clippy",
            "Rust Clippy (-D warnings)",
            ["cargo", "clippy", "--manifest-path", str(REPO_ROOT / "engine" / "Cargo.toml"), "--all-targets", "--", "-D", "warnings"],
            cwd=REPO_ROOT,
            timeout=180,
            env=env,
        ),
        _run_step(
            "cargo_test",
            "Rust Unit Tests (cargo test)",
            ["cargo", "test", "--manifest-path", str(REPO_ROOT / "engine" / "Cargo.toml")],
            cwd=REPO_ROOT,
            timeout=180,
            env=env,
        ),
        _run_step(
            "protocol_suite",
            "Protocol, SHM & Lifecycle Suite",
            [sys.executable, str(REPO_ROOT / "tests" / "test_protocol_and_addon.py")],
            cwd=REPO_ROOT,
            timeout=180,
            env=env,
        ),
        _run_step(
            "edge_case_suite",
            "Edge-Case & Regression Suite",
            [sys.executable, str(REPO_ROOT / "tests" / "test_edge_cases.py")],
            cwd=REPO_ROOT,
            timeout=240,
            env=env,
        ),
        _run_step(
            "extension_validate",
            "Blender 5.1 Extension Validate",
            [blender_exe, "--factory-startup", "--command", "extension", "validate", str(REPO_ROOT / "addon")],
            cwd=REPO_ROOT,
            timeout=120,
            env=env,
        ),
    ]

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "duration_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
        "checks": checks,
        "passed": passed_count == len(checks),
        "passed_count": passed_count,
        "total_checks": len(checks),
    }
