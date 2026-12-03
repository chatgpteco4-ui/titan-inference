"""``titan doctor``: discover what this environment can actually run, without changing anything.

GPU evidence is graded, because each step proves something different:

1. ``nvidia-smi`` on PATH and listing devices  -> management visibility only
2. ``torch.cuda.is_available()`` in *this* interpreter -> CUDA execution from Python
3. a serving backend that actually starts and answers  -> backend capability

A missing ``nvidia-smi`` is an observation about this process's environment,
not proof that the physical machine has no GPU.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .provenance import host_environment, software_versions


def _run(args: list[str], timeout: float = 10.0) -> tuple[int | None, str]:
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
        return p.returncode, (p.stdout + p.stderr).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return None, str(exc)


def _disk(path: Path) -> dict[str, Any]:
    try:
        u = shutil.disk_usage(path)
        return {"path": str(path), "free_gib": round(u.free / 2**30, 2), "total_gib": round(u.total / 2**30, 2)}
    except OSError as exc:
        return {"path": str(path), "error": str(exc)}


def gpu_report() -> dict[str, Any]:
    out: dict[str, Any] = {}
    smi = shutil.which("nvidia-smi")
    if smi is None:
        out["management_visibility"] = {"available": False, "reason": "nvidia-smi not found on PATH"}
    else:
        code, text = _run([smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
        out["management_visibility"] = {"available": code == 0, "output": text[:2000]}
    out["device_nodes"] = sorted(p.name for p in Path("/dev").glob("nvidia*")) if Path("/dev").is_dir() else []
    out["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    if importlib.util.find_spec("torch") is None:
        out["cuda_from_python"] = {
            "checked": False,
            "reason": "torch is not installed in this interpreter (not installed just to probe)",
        }
    else:
        code, text = _run(
            [
                sys.executable,
                "-c",
                "import torch,json;print(json.dumps({'cuda':torch.cuda.is_available(),"
                "'count':torch.cuda.device_count(),'torch':torch.__version__}))",
            ],
            timeout=60,
        )
        out["cuda_from_python"] = {"checked": True, "exit": code, "output": text[-1000:]}
    return out


def tools_report() -> dict[str, Any]:
    tools: dict[str, Any] = {}
    for name, args in (("vllm", ["--version"]), ("aiperf", ["--version"]), ("llama-server", ["--version"])):
        env_override = {"aiperf": "TITAN_AIPERF_BIN", "llama-server": "TITAN_LLAMA_SERVER"}.get(name)
        path = os.environ.get(env_override) if env_override else None
        path = path or shutil.which(name)
        if not path:
            tools[name] = {"found": False}
            continue
        code, text = _run([path, *args], timeout=60)
        tools[name] = {"found": True, "path": path, "exit": code, "version_output": text[-400:]}
    return tools


def recommend_lane(gpu: dict[str, Any], tools: dict[str, Any]) -> dict[str, Any]:
    cuda = gpu.get("cuda_from_python") or {}
    cuda_ok = cuda.get("checked") and '"cuda": true' in (cuda.get("output") or "")
    if cuda_ok and (tools.get("vllm") or {}).get("found"):
        return {"lane": "C", "meaning": "task-controlled GPU + serving stack visible; run the GPU smoke config next"}
    if (tools.get("llama-server") or {}).get("found"):
        return {
            "lane": "A+cpu",
            "meaning": "no usable GPU; a CPU llama.cpp server is available for measured CPU "
            "experiments (measured_local_cpu), not GPU evidence",
        }
    return {"lane": "A", "meaning": "CPU-only: synthetic demo, state/recovery, adapters with fixtures, GPU runbook"}


def doctor(cwd: Path | None = None) -> dict[str, Any]:
    cwd = cwd or Path.cwd()
    gpu = gpu_report()
    tools = tools_report()
    optional = {m: importlib.util.find_spec(m) is not None for m in ("optuna", "numpy", "torch", "aiperf", "vllm")}
    return {
        "titan_version": __version__,
        "python_executable": sys.executable,
        "host": host_environment(),
        "software": software_versions(),
        "disk": _disk(cwd),
        "optional_python_modules": optional,
        "gpu": gpu,
        "tools": tools,
        "allowed_roots": [str(cwd.resolve())]
        + [p for p in os.environ.get("TITAN_ALLOWED_ROOTS", "").split(os.pathsep) if p],
        "lane": recommend_lane(gpu, tools),
        "notes": [
            "GPU evidence is graded: driver visibility != CUDA from this interpreter != a working serving backend.",
            "New paid compute is never started by TITAN; publication and remote pushes are never performed.",
        ],
    }
