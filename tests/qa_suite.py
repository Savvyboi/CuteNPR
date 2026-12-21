"""Unified CuteNPR Visual QA, Lookdev, Performance & Bug Testing Suite.

Usage:
    python tests/qa_suite.py                          # Run full suite (bug + perf + lookdev)
    python tests/qa_suite.py --suite lookdev --open   # Lookdev studio + open HTML dashboard
    python tests/qa_suite.py --quick --open           # Fast iteration mode
    python tests/qa_suite.py --suite perf             # Performance & memory benchmarks only
    python tests/qa_suite.py --suite bug              # Clippy, Rust tests, protocol, edge cases, validate
    python tests/qa_suite.py --suite lookdev --update-golden
    python tests/qa_suite.py --agent --save-baseline
    python tests/qa_suite.py --suite lookdev --agent --compare-baseline
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import webbrowser

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.qa.agent_diagnostics import generate_agent_artifacts  # noqa: E402
from tests.qa.bug_runner import run_bug_qa  # noqa: E402
from tests.qa.lookdev_runner import run_lookdev_qa  # noqa: E402
from tests.qa.perf_runner import run_perf_qa  # noqa: E402
from tests.qa.report_html import generate_html_report  # noqa: E402

DEFAULT_BLENDER = os.environ.get(
    "BLENDER_EXE",
    r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe",
)


def _git_info() -> tuple[str, str]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
        return branch, sha
    except Exception:
        return "unknown", "unknown"


def _blender_version(blender_exe: str) -> str:
    try:
        out = subprocess.check_output([blender_exe, "--version"], text=True, timeout=15)
        return out.splitlines()[0].strip() if out else "unknown"
    except Exception:
        return "unknown"


def _parse_res(raw: str) -> tuple[int, int]:
    parts = raw.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Resolution must be WxH, got {raw!r}")
    w, h = int(parts[0]), int(parts[1])
    if w < 16 or h < 16:
        raise argparse.ArgumentTypeError(f"Resolution too small: {raw!r}")
    return w, h


def main() -> None:
    parser = argparse.ArgumentParser(description="CuteNPR Visual QA, Lookdev, Perf & Bug Suite")
    parser.add_argument(
        "--suite",
        choices=("all", "lookdev", "perf", "bug"),
        default="all",
        help="Which QA suite(s) to run",
    )
    parser.add_argument("--quick", action="store_true", help="Faster iteration mode")
    parser.add_argument(
        "--res",
        type=_parse_res,
        default=None,
        help="Lookdev render resolution WxH (default 640x480, or 480x360 with --quick)",
    )
    parser.add_argument(
        "--update-golden",
        action="store_true",
        help="Update tests/golden/lookdev/ baselines from this run",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "tests" / "out" / "qa_report",
        help="Directory to write index.html, qa_results.json, and rendered images",
    )
    parser.add_argument(
        "--blender",
        default=DEFAULT_BLENDER,
        help="Path to Blender 5.x executable",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open generated HTML report in the default browser",
    )
    parser.add_argument(
        "--agent",
        action="store_true",
        help="Print compact AI-agent brief (agent_brief.md) to stdout for low-token iteration",
    )
    parser.add_argument(
        "--save-baseline",
        action="store_true",
        help="Save current QA metrics and key renders to <out-dir>/baseline/",
    )
    parser.add_argument(
        "--compare-baseline",
        action="store_true",
        help="Compare current run against <out-dir>/baseline/ snapshot",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.res is not None:
        w, h = args.res
    elif args.quick:
        w, h = 480, 360
    else:
        w, h = 640, 480

    branch, sha = _git_info()
    bver = _blender_version(args.blender)
    print(f"=== CuteNPR QA Suite ({args.suite}, quick={args.quick}, res={w}x{h}) ===")
    print(f"Git: {branch}@{sha} | {bver}")

    report: dict = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "git_branch": branch,
        "git_sha": sha,
        "blender_version": bver,
        "suite": args.suite,
        "quick": args.quick,
        "bug": None,
        "perf": None,
        "lookdev": None,
    }

    if args.suite in ("all", "bug"):
        print("\n[1/3] Running Bug & Regression Suite...")
        report["bug"] = run_bug_qa(args.blender, quick=args.quick)
        for c in report["bug"]["checks"]:
            tag = "PASS" if c["passed"] else "FAIL"
            print(f"  [{tag}] {c['name']}: {c['summary']} ({c['duration_ms'] / 1000:.2f}s)")

    if args.suite in ("all", "perf"):
        print("\n[2/3] Running Performance & Memory Benchmarks...")
        report["perf"] = run_perf_qa(args.blender, quick=args.quick)
        print(f"  Adapter: {report['perf']['adapter']}")
        print(
            f"  Sync: cold={report['perf']['cold_sync_ms']} ms, warm={report['perf']['warm_sync_ms']} ms"
        )
        for r in report["perf"]["resolutions"]:
            print(
                f"  {r['label']:<20} gpu={r['gpu']['mean_ms']:>6.2f} ms  total={r['total']['mean_ms']:>6.2f} ms  ({r['fps']} fps)"
            )
        for c in report["perf"]["checks"]:
            tag = "PASS" if c["passed"] else "FAIL"
            print(f"  [{tag}] {c['name']}: {c['summary']}")

    if args.suite in ("all", "lookdev"):
        print(f"\n[3/3] Running Lookdev & Visual QA Suite ({w}x{h})...")
        report["lookdev"] = run_lookdev_qa(
            args.blender,
            out_dir=out_dir,
            width=w,
            height=h,
            quick=args.quick,
            update_golden=args.update_golden,
        )
        for c in report["lookdev"]["checks"]:
            tag = "PASS" if c["passed"] else "FAIL"
            print(f"  [{tag}] {c['name']}: {c['summary']}")

    agent_summary = generate_agent_artifacts(
        report,
        out_dir=out_dir,
        save_baseline_flag=args.save_baseline,
        compare_baseline_flag=args.compare_baseline,
    )
    report["agent"] = agent_summary

    json_path = out_dir / "qa_results.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    html_path = generate_html_report(report, out_dir)

    print("\n=== Artifacts ===")
    print(f"  Dashboard:     {html_path}")
    print(f"  JSON Results:  {json_path}")
    print(f"  Agent Brief:   {agent_summary['artifacts']['agent_brief']}")
    print(f"  Agent Summary: {agent_summary['artifacts']['agent_summary']}")
    if agent_summary["artifacts"].get("closeup_crops"):
        print(f"  Close-Up Crops:{' '}{agent_summary['artifacts']['closeup_crops']}")
    if agent_summary["artifacts"].get("before_after_sheet"):
        print(f"  Before/After:  {agent_summary['artifacts']['before_after_sheet']}")
    if report["lookdev"]:
        print(f"  Contact Sheet: {out_dir / report['lookdev']['contact_sheet']}")

    if args.agent:
        brief_file = Path(agent_summary["artifacts"]["agent_brief"])
        if brief_file.is_file():
            print("\n" + brief_file.read_text(encoding="utf-8").rstrip())

    if args.open:
        webbrowser.open(html_path.as_uri())

    all_passed = all(
        report[k]["passed"] for k in ("bug", "perf", "lookdev") if report[k] is not None
    )
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
