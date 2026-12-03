#!/usr/bin/env python3
"""Reproduce the synthetic demonstration from scratch and check it end to end.

Runs validate → demo → interrupt/resume (via fault injection) → report → verify in a fresh
temporary directory and prints a short summary. Everything it measures is SIMULATED.

Usage: python scripts/reproduce_demo.py [--keep]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def titan(args: list[str], cwd: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    e = dict(os.environ)
    e.pop("TITAN_FAULT_INJECT", None)
    e.update(env or {})
    return subprocess.run(
        [sys.executable, "-m", "titan_inference.cli", *args],
        cwd=cwd,
        env=e,
        capture_output=True,
        text=True,
        check=False,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keep", action="store_true", help="keep the temporary directory")
    args = ap.parse_args()
    work = Path(tempfile.mkdtemp(prefix="titan-repro-"))
    (work / "configs").mkdir()
    shutil.copy(REPO / "configs" / "demo.yaml", work / "configs" / "demo.yaml")
    steps = []

    r = titan(["validate-config", "configs/demo.yaml"], work)
    steps.append(("validate-config", r.returncode == 0))
    r = titan(["demo", "--output", "runs/demo", "--json"], work)
    ok = r.returncode == 0
    summary = json.loads(r.stdout)["summary"] if ok else {}
    steps.append(("demo", ok))
    r = titan(
        ["optimize", "--config", "configs/demo.yaml", "--output", "runs/crash", "--no-report"],
        work,
        {"TITAN_FAULT_INJECT": "after_artifacts_written:5"},
    )
    steps.append(("crash injected (exit 86)", r.returncode == 86))
    r = titan(["resume", "--run", "runs/crash", "--json"], work)
    steps.append(("resume", r.returncode == 0))
    for run in ("runs/demo", "runs/crash"):
        r = titan(["verify", "--run", run, "--json"], work)
        steps.append((f"verify {run}", r.returncode == 0 and json.loads(r.stdout)["ok"]))

    print("SYNTHETIC SOFTWARE DEMONSTRATION (simulated values)")
    for name, passed in steps:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    if summary:
        inc = summary.get("incumbent") or {}
        print(
            f"  incumbent {inc.get('params')} objective {inc.get('objective')}; "
            f"confirmation {summary.get('confirmation', {}).get('verdict')}"
        )
    print(f"  workspace: {work}" + ("" if args.keep else " (removed)"))
    if not args.keep:
        shutil.rmtree(work)
    return 0 if all(p for _, p in steps) else 1


if __name__ == "__main__":
    raise SystemExit(main())
