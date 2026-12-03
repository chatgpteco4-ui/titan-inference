"""Source, software and host provenance recorded with every study.

Unknown values are recorded as ``None`` together with a reason; nothing is guessed.
"""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import __version__

_PKG_DIR = Path(__file__).resolve().parent


def source_tree_hash() -> str:
    """SHA-256 over the installed package's Python sources (sorted relative path + bytes)."""
    h = hashlib.sha256()
    for p in sorted(_PKG_DIR.rglob("*.py")):
        rel = p.relative_to(_PKG_DIR).as_posix()
        h.update(rel.encode("utf-8") + b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def git_state() -> dict[str, Any]:
    """Commit and dirty flag when the package runs from a git work tree; otherwise None with a reason."""
    git = shutil.which("git")
    if git is None:
        return {"commit": None, "dirty": None, "reason": "git executable not found"}
    try:
        top = subprocess.run(
            [git, "rev-parse", "--show-toplevel"], cwd=_PKG_DIR, capture_output=True, text=True, timeout=10, check=False
        )
        if top.returncode != 0:
            return {"commit": None, "dirty": None, "reason": "package is not running from a git work tree"}
        commit = subprocess.run(
            [git, "rev-parse", "HEAD"], cwd=_PKG_DIR, capture_output=True, text=True, timeout=10, check=False
        )
        status = subprocess.run(
            [git, "status", "--porcelain", "--untracked-files=no"],
            cwd=_PKG_DIR,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"commit": None, "dirty": None, "reason": f"git failed: {exc}"}
    if commit.returncode != 0:
        return {"commit": None, "dirty": None, "reason": "repository has no commits yet"}
    return {"commit": commit.stdout.strip(), "dirty": bool(status.stdout.strip()), "reason": None}


def _meminfo_total_mib() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) // 1024
    except OSError:
        return None
    return None


def _cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        return None
    return platform.processor() or None


def host_environment() -> dict[str, Any]:
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "process_cpu_affinity": affinity,
        "memory_total_mib": _meminfo_total_mib(),
    }


def software_versions() -> dict[str, Any]:
    out: dict[str, Any] = {"titan_inference": __version__}
    for mod in ("pydantic", "yaml", "optuna", "numpy"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "unknown")
        except ImportError:
            out[mod] = None
    return out


def collect() -> dict[str, Any]:
    return {
        "titan_version": __version__,
        "source_tree_sha256": source_tree_hash(),
        "git": git_state(),
        "host": host_environment(),
        "software": software_versions(),
    }
