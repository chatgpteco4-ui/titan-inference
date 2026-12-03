"""Live backends: a task-owned server (llama.cpp, vLLM) or an attached endpoint, driven by a load generator.

Per attempt, a task-owned server is started fresh on loopback with the candidate settings,
its readiness is polled, its *effective* settings are read back where the server exposes
them, the declared warm-up and the measured cohort run, an optional greedy-output quality
check runs, and the process group is stopped. Every process TITAN starts is registered in
the study database with ``(pid, start_ticks)`` so a later session can prove ownership before
touching it. Pre-existing servers are never stopped.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

from ..canonical import atomic_write_json, read_json, sha256_file
from ..config import (
    AIPerfLoadGenerator,
    LlamaCppBackendConfig,
    OpenAIEndpointBackendConfig,
    QualityCheck,
    StudyConfig,
    TimeoutsSection,
    VllmBackendConfig,
    allowed_roots,
    resolve_authorized_path,
)
from ..errors import BackendError, CapabilityError
from ..hostlock import loadavg
from ..procs import ManagedProcess
from ..provenance import host_environment
from ..records import AttemptOutcome
from ..workload import PlannedRequest, prompt_text
from . import LLAMACPP_RULES, VLLM_RULES, ParameterRule
from . import aiperf as aiperf_adapter
from .base import AttemptContext, Backend, BackendCapabilities
from .loadgen import EndpointTarget, run_cohort

QUALITY_REFERENCE = "quality_reference.json"


def free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_get_json(host: str, port: int, path: str, timeout: float = 2.0) -> tuple[int, Any]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read()
        try:
            return resp.status, json.loads(body or b"null")
        except json.JSONDecodeError:
            return resp.status, body.decode("utf-8", "replace")
    finally:
        conn.close()


def _vllm_non_default_args(log: str) -> dict[str, int]:
    """Integer settings from vLLM's start-up line ``non-default args: {...}`` (a dict repr).

    Checked against vLLM's source (``vllm/entrypoints/common/startup.py``), not against a GPU run.
    The line lists only arguments that differ from vLLM's defaults, as parsed — not as applied.
    """
    lines = [ln for ln in log.splitlines() if "non-default args:" in ln]
    if not lines:
        return {}
    tail = lines[-1].split("non-default args:", 1)[1]
    return {k: int(v) for k, v in re.findall(r"'(max_num_seqs|max_num_batched_tokens)':\s*(\d+)", tail)}


def _tail(path: Path, n: int = 2500) -> str:
    try:
        data = path.read_bytes()
    except OSError:
        return ""
    return data[-n:].decode("utf-8", "replace")


@dataclass
class RunningServer:
    host: str
    port: int
    model: str
    process: ManagedProcess | None
    proc_id: int | None
    startup_seconds: float
    effective: dict[str, Any] = field(default_factory=dict)
    verified: bool | None = None
    unverifiable: list[str] = field(default_factory=list)
    log_path: Path | None = None
    member_proc_ids: list[Any] = field(default_factory=list)


class LaunchContext(Protocol):
    """What a launcher reads from its caller: an attempt context, or the one-off preparation context."""

    @property
    def timeouts(self) -> TimeoutsSection: ...

    @property
    def cancel_event(self) -> threading.Event: ...

    @property
    def attempt_id(self) -> str | None: ...

    def register_process(self, info: dict[str, Any]) -> Any: ...

    def update_process(self, proc_id: Any, status: str, detail: Any = None) -> None: ...


class ServerLauncher(ABC):
    origin = "measured_local_cpu"
    controls_server = True

    @abstractmethod
    def rules(self) -> dict[str, ParameterRule]: ...

    @abstractmethod
    def preflight(self) -> list[str]: ...

    @abstractmethod
    def start(self, params: dict[str, Any], ctx: LaunchContext, log_path: Path) -> RunningServer: ...

    def stop(self, srv: RunningServer, ctx: LaunchContext | None) -> dict[str, Any]:
        if srv.process is None:
            return {"stopped": False, "reason": "TITAN does not own this endpoint"}
        t0 = time.monotonic()
        code = srv.process.terminate(grace_seconds=15.0)
        killed = list(srv.process.surviving_members)
        if ctx is not None and srv.proc_id is not None:
            ctx.update_process(srv.proc_id, "terminated", {"exit_code": code})
        if ctx is not None:
            for member_id in srv.member_proc_ids:
                ctx.update_process(member_id, "terminated", {"group_stopped_with_leader": True})
        out: dict[str, Any] = {
            "stopped": True,
            "exit_code": code,
            "teardown_seconds": round(time.monotonic() - t0, 6),
        }
        if killed:
            # Workers that outlived their leader's SIGTERM: they could have kept memory or a port.
            out["group_members_killed"] = killed
        return out

    @staticmethod
    def _register_members(proc: ManagedProcess, ctx: LaunchContext) -> list[Any]:
        """Record the server's worker processes (its process group) by ``(pid, start_ticks)``, so that
        ``resume`` can stop a worker that outlives its leader after a crash."""
        ids = []
        for pid, ticks in proc.group_snapshot():
            ids.append(
                ctx.register_process(
                    {
                        "attempt_id": ctx.attempt_id,
                        "pid": pid,
                        "start_ticks": ticks,
                        "purpose": f"{proc.purpose}:group-member",
                        "command_sha256": proc.command_sha256,
                        "detail": {"leader_pid": proc.pid},
                    }
                )
            )
        return ids

    def environment(self) -> dict[str, Any]:
        return {"host": host_environment()}

    def _wait_ready(
        self,
        proc: ManagedProcess,
        host: str,
        port: int,
        timeout_s: float,
        log_path: Path,
        cancel: threading.Event,
        path: str = "/health",
    ) -> float:
        t0 = time.monotonic()
        while True:
            code = proc.poll()
            if code is not None:
                tail = _tail(log_path)
                deterministic = re.search(
                    r"(out of memory|failed to allocate|error loading model|unknown argument|"
                    r"invalid argument|unrecognized arguments)",
                    tail,
                    re.IGNORECASE,
                )
                raise BackendError(
                    f"server exited with code {code} before becoming ready",
                    failure_class="deterministic" if deterministic else "unknown",
                    details=[tail[-600:]],
                )
            try:
                status, _ = http_get_json(host, port, path, timeout=1.0)
                if status == 200:
                    return time.monotonic() - t0
            except OSError:
                pass
            if time.monotonic() - t0 > timeout_s:
                raise BackendError(f"server not ready within startup timeout {timeout_s} s", failure_class="transient")
            if cancel.wait(0.2):
                raise BackendError("cancelled during server start-up", failure_class="transient")


def _resolve_binary(name_or_path: str) -> str:
    if os.sep in name_or_path or "/" in name_or_path:
        p = resolve_authorized_path(name_or_path, roots=allowed_roots())
        if not (p.is_file() and os.access(p, os.X_OK)):
            raise CapabilityError(f"server binary {p} is missing or not executable")
        return str(p)
    found = shutil.which(name_or_path)
    if not found:
        raise CapabilityError(f"{name_or_path!r} was not found on PATH")
    return found


class LlamaCppLauncher(ServerLauncher):
    """llama.cpp ``llama-server`` on CPU. Effective slots/context/threads are read back after start-up."""

    origin = "measured_local_cpu"
    REQUIRED_FLAGS = (
        "--model",
        "--host",
        "--port",
        "--alias",
        "--threads",
        "--parallel",
        "--ctx-size",
        "--batch-size",
        "--ubatch-size",
        "--no-cache-prompt",
    )

    def __init__(self, cfg: LlamaCppBackendConfig):
        self.cfg = cfg
        self.binary: str | None = None
        self.version: str | None = None
        self.model_path = resolve_authorized_path(cfg.model_path, roots=allowed_roots())

    def rules(self) -> dict[str, ParameterRule]:
        return LLAMACPP_RULES

    def preflight(self) -> list[str]:
        self.binary = _resolve_binary(self.cfg.server_binary)
        ver = subprocess.run([self.binary, "--version"], capture_output=True, text=True, timeout=60, check=False)
        self.version = (ver.stdout + ver.stderr).strip().splitlines()[0] if (ver.stdout + ver.stderr).strip() else None
        helptext = subprocess.run([self.binary, "--help"], capture_output=True, text=True, timeout=60, check=False)
        text = helptext.stdout + helptext.stderr
        missing = [f for f in self.REQUIRED_FLAGS if not re.search(rf"(^|[\s,]){re.escape(f)}\b", text)]
        if missing:
            raise CapabilityError("this llama-server build lacks required flags", details=missing)
        if not self.model_path.is_file():
            raise CapabilityError(f"model file not found: {self.model_path}")
        notes = [f"llama-server {self.version} at {self.binary}; required flags verified in --help"]
        if self.cfg.model_source.sha256:
            actual = sha256_file(self.model_path)
            if actual != self.cfg.model_source.sha256:
                raise CapabilityError(
                    "model file sha256 does not match model_source.sha256",
                    details=[f"expected {self.cfg.model_source.sha256}", f"actual   {actual}"],
                )
            notes.append(f"model sha256 verified ({actual[:16]}…)")
        else:
            st = self.model_path.stat()
            notes.append(
                f"model sha256 not declared: identity recorded by path, size and mtime "
                f"({st.st_size} bytes, mtime_ns {st.st_mtime_ns})"
            )
        return notes

    def args(self, params: dict[str, Any], port: int) -> list[str]:
        threads = int(params.get("threads", self.cfg.threads))
        parallel = int(params.get("parallel", 1))
        args = [
            self.binary or self.cfg.server_binary,
            "--model",
            str(self.model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--alias",
            self.cfg.model_alias,
            "--threads",
            str(threads),
            "--parallel",
            str(parallel),
            "--ctx-size",
            str(parallel * self.cfg.ctx_size_per_slot),
            "--no-cache-prompt",
        ]
        if "batch_size" in params:
            args += ["--batch-size", str(params["batch_size"])]
        if "ubatch_size" in params:
            args += ["--ubatch-size", str(params["ubatch_size"])]
        if "cache_type_k" in params:
            args += ["--cache-type-k", str(params["cache_type_k"])]
        return args + list(self.cfg.fixed_args)

    def start(self, params: dict[str, Any], ctx: LaunchContext, log_path: Path) -> RunningServer:
        if params.get("ubatch_size", 0) > params.get("batch_size", 1 << 30):
            raise BackendError(
                "ubatch_size larger than batch_size is rejected before launch", failure_class="deterministic"
            )
        port = free_loopback_port()
        proc = ManagedProcess(
            self.args(params, port),
            log_path=log_path,
            purpose="llama-server",
            cpu_affinity=self.cfg.server_cpu_affinity,
        )
        proc.start()
        proc_id = ctx.register_process(proc.registration(ctx.attempt_id))
        try:
            startup = self._wait_ready(
                proc, "127.0.0.1", port, ctx.timeouts.startup_seconds, log_path, ctx.cancel_event
            )
            srv = RunningServer("127.0.0.1", port, self.cfg.model_alias, proc, proc_id, startup, log_path=log_path)
            srv.member_proc_ids = self._register_members(proc, ctx)
            self._verify(srv, params)
            return srv
        except BaseException:
            proc.terminate(grace_seconds=5.0)
            if proc_id is not None:
                ctx.update_process(proc_id, "terminated", {"reason": "start-up failure"})
            raise

    def _verify(self, srv: RunningServer, params: dict[str, Any]) -> None:
        status, props = http_get_json(srv.host, srv.port, "/props")
        problems = []
        eff: dict[str, Any] = {}
        if status == 200 and isinstance(props, dict):
            eff["parallel"] = props.get("total_slots")
            eff["n_ctx_per_slot"] = (props.get("default_generation_settings") or {}).get("n_ctx")
            eff["build_info"] = props.get("build_info")
        log = _tail(srv.log_path, 200_000) if srv.log_path else ""
        m = re.search(r"n_threads = (\d+)", log)
        eff["threads"] = int(m.group(1)) if m else None
        want = {
            "parallel": int(params.get("parallel", 1)),
            "n_ctx_per_slot": self.cfg.ctx_size_per_slot,
            "threads": int(params.get("threads", self.cfg.threads)),
        }
        for k, v in want.items():
            if eff.get(k) is None:
                problems.append(f"{k} not observable")
            elif eff[k] != v:
                problems.append(f"{k}: requested {v}, server reports {eff[k]}")
        srv.effective = {**eff, "requested": params}
        srv.unverifiable = [k for k in ("batch_size", "ubatch_size") if k in params]
        if any("server reports" in p for p in problems):
            raise BackendError(
                "server did not apply the requested configuration", failure_class="deterministic", details=problems
            )
        srv.verified = not problems

    def environment(self) -> dict[str, Any]:
        return {
            "host": host_environment(),
            "server": "llama.cpp llama-server",
            "server_version": self.version,
            "model": {"path": str(self.model_path), **self.cfg.model_source.model_dump()},
            "hardware": {
                "kind": "cpu",
                "cpu_model": host_environment().get("cpu_model"),
                "server_cpu_affinity": self.cfg.server_cpu_affinity,
            },
        }


class VllmLauncher(ServerLauncher):
    """vLLM ``vllm serve`` on a GPU. Implemented and unit-tested against a fake executable only."""

    origin = "measured_local_gpu"
    BOOLEAN = {"enable_chunked_prefill", "enable_prefix_caching"}

    def __init__(self, cfg: VllmBackendConfig):
        self.cfg = cfg
        self.binary: str | None = None
        self.version: str | None = None
        self.gpu_check: str | None = None

    def rules(self) -> dict[str, ParameterRule]:
        return VLLM_RULES

    def preflight(self) -> list[str]:
        if os.environ.get("TITAN_SKIP_GPU_CHECK") == "1":
            # A run without a verified GPU would still be labelled measured_local_gpu: test suite only.
            if "PYTEST_CURRENT_TEST" not in os.environ:
                raise CapabilityError(
                    "TITAN_SKIP_GPU_CHECK is reserved for TITAN's own test suite",
                    details=["it would label results measured_local_gpu without a verified GPU; unset it"],
                )
            self.gpu_check = "skipped (test suite)"
        self.binary = _resolve_binary(self.cfg.executable)
        if os.environ.get("TITAN_SKIP_GPU_CHECK") != "1":
            self.gpu_check = "nvidia-smi -L"
            smi = shutil.which("nvidia-smi")
            ok = smi and subprocess.run([smi, "-L"], capture_output=True, timeout=30, check=False).returncode == 0
            if not ok:
                raise CapabilityError(
                    "the vLLM backend needs an NVIDIA GPU visible to this process",
                    details=["`titan doctor` reports what this environment can run", "see docs/gpu_runbook.md"],
                )
        ver = subprocess.run([self.binary, "--version"], capture_output=True, text=True, timeout=300, check=False)
        self.version = (ver.stdout + ver.stderr).strip().splitlines()[-1] if (ver.stdout + ver.stderr).strip() else None
        helptext = subprocess.run(
            [self.binary, "serve", "--help=all"], capture_output=True, text=True, timeout=300, check=False
        )
        text = helptext.stdout + helptext.stderr
        flags = {r.server_flag for r in VLLM_RULES.values() if r.server_flag} | {
            "--max-model-len",
            "--dtype",
            "--gpu-memory-utilization",
        }
        missing = sorted(f for f in flags if f not in text)
        if missing:
            raise CapabilityError("installed vLLM does not list required flags in `serve --help=all`", details=missing)
        return [f"vLLM {self.version} at {self.binary}; flags verified in serve --help=all"]

    def args(self, params: dict[str, Any], port: int) -> list[str]:
        args = [
            self.binary or self.cfg.executable,
            "serve",
            self.cfg.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--served-model-name",
            "titan-model",
            "--dtype",
            self.cfg.dtype,
            "--gpu-memory-utilization",
            str(self.cfg.gpu_memory_utilization),
            "--max-model-len",
            str(self.cfg.max_model_len),
        ]
        for k, v in params.items():
            flag = VLLM_RULES[k].server_flag
            if flag is None:  # explicit: asserts vanish under python -O
                raise BackendError(f"internal: vLLM parameter {k!r} has no server flag")
            if k in self.BOOLEAN:
                args.append(flag if v else flag.replace("--", "--no-", 1))
            else:
                args += [flag, str(v)]
        return args + list(self.cfg.fixed_args)

    def start(self, params: dict[str, Any], ctx: LaunchContext, log_path: Path) -> RunningServer:
        port = free_loopback_port()
        proc = ManagedProcess(self.args(params, port), log_path=log_path, purpose="vllm-serve")
        proc.start()
        proc_id = ctx.register_process(proc.registration(ctx.attempt_id))
        try:
            startup = self._wait_ready(
                proc, "127.0.0.1", port, ctx.timeouts.startup_seconds, log_path, ctx.cancel_event
            )
        except BaseException:
            proc.terminate(grace_seconds=10.0)
            if proc_id is not None:
                ctx.update_process(proc_id, "terminated", {"reason": "start-up failure"})
            raise
        srv = RunningServer("127.0.0.1", port, "titan-model", proc, proc_id, startup, log_path=log_path)
        srv.member_proc_ids = self._register_members(proc, ctx)
        log = _tail(log_path, 400_000)
        eff: dict[str, Any] = {}
        problems: list[str] = []
        observed_from: dict[str, str] = {}
        parsed = _vllm_non_default_args(log)
        for k in ("max_num_seqs", "max_num_batched_tokens"):
            m = re.search(rf"\b{k}=(\d+)", log)  # engine/scheduler lines carry the applied value
            if m:
                eff[k] = int(m.group(1))
                observed_from[k] = "engine or scheduler log line (applied value)"
            elif k in parsed:
                eff[k] = parsed[k]
                observed_from[k] = "vLLM 'non-default args' line (value as parsed; not proof of application)"
            else:
                eff[k] = None
            if k in params:
                if eff[k] is None:
                    problems.append(f"{k} not observable in the server log")
                elif eff[k] != params[k]:
                    problems.append(f"{k}: requested {params[k]}, server log reports {eff[k]}")
        srv.effective = {**eff, "requested": params, "observed_from": observed_from}
        srv.unverifiable = [k for k in params if k not in eff]
        if any("reports" in p for p in problems):
            self.stop(srv, ctx)
            raise BackendError(
                "server did not apply the requested configuration", failure_class="deterministic", details=problems
            )
        srv.verified = not problems
        return srv

    def environment(self) -> dict[str, Any]:
        smi = shutil.which("nvidia-smi")
        gpu = None
        if smi:
            q = subprocess.run(
                [smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            gpu = q.stdout.strip() if q.returncode == 0 else None
        return {
            "host": host_environment(),
            "server": "vllm",
            "server_version": self.version,
            "model": {"id": self.cfg.model, **self.cfg.model_source.model_dump()},
            "hardware": {"kind": "gpu", "nvidia_smi": gpu, "gpu_check": self.gpu_check},
        }


class AttachedEndpoint(ServerLauncher):
    """An existing OpenAI-compatible endpoint: observed, never configured, never stopped."""

    origin = "measured_remote_endpoint"
    controls_server = False

    def __init__(self, cfg: OpenAIEndpointBackendConfig):
        self.cfg = cfg
        u = urlparse(cfg.base_url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise CapabilityError(f"unsupported base_url {cfg.base_url!r}")
        self.host = u.hostname
        self.port = u.port or (443 if u.scheme == "https" else 80)
        self.tls = u.scheme == "https"

    def rules(self) -> dict[str, ParameterRule]:
        return {}

    def preflight(self) -> list[str]:
        if self.cfg.api_key_env and not os.environ.get(self.cfg.api_key_env):
            raise CapabilityError(f"environment variable {self.cfg.api_key_env} (API key) is not set")
        return [
            f"attached endpoint {self.host}:{self.port} (authorised by {self.cfg.authorization.authorized_by}; "
            f"hardware verified: {self.cfg.hardware_verified})"
        ]

    def start(self, params: dict[str, Any], ctx: LaunchContext, log_path: Path) -> RunningServer:
        return RunningServer(
            self.host,
            self.port,
            self.cfg.model,
            None,
            None,
            0.0,
            effective={"note": "endpoint configuration is not controlled or observed by TITAN"},
            verified=None,
        )

    def environment(self) -> dict[str, Any]:
        return {
            "client_host": host_environment(),
            "endpoint": f"{self.host}:{self.port}",
            "hardware": {"verified": self.cfg.hardware_verified, "description": self.cfg.hardware_description},
        }


# --------------------------------------------------------------------------- the backend
class LiveBackend(Backend):
    exclusive_host = True

    def __init__(self, cfg: StudyConfig, run_dir: Path, launcher: ServerLauncher):
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.launcher = launcher
        be = cfg.backend
        if not isinstance(be, (LlamaCppBackendConfig, VllmBackendConfig, OpenAIEndpointBackendConfig)):
            raise BackendError(f"internal: the live backend cannot serve backend kind {be.kind!r}")
        self.kind = be.kind
        self.loadgen = be.load_generator
        self.quality: QualityCheck | None = getattr(be, "quality_check", None)
        self.aiperf_version: str | None = None

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            kind=self.kind,
            measurement_origin=self.launcher.origin,
            verification_level="integration_tested",
            controls_server=self.launcher.controls_server,
            parameters=self.launcher.rules(),
            max_context_tokens=getattr(self.cfg.backend, "ctx_size_per_slot", None),
            notes=[f"load generator: {self.loadgen.kind}"],
        )

    def preflight(self) -> list[str]:
        notes = self.launcher.preflight()
        if isinstance(self.loadgen, AIPerfLoadGenerator):
            exe = _resolve_binary(self.loadgen.executable)
            self.aiperf_version = aiperf_adapter.aiperf_version(exe)
            note = f"AIPerf {self.aiperf_version} at {exe}"
            if self.aiperf_version not in aiperf_adapter.VERIFIED_VERSIONS:
                note += f" (parser verified against {aiperf_adapter.VERIFIED_VERSIONS}; schema checked at parse time)"
            notes.append(note)
            if self.cfg.workload.arrival.process == "closed_loop":
                raise CapabilityError("the AIPerf adapter replays open-loop schedules only")
        return notes

    # ---------------------------------------------------------------- quality
    def _quality_prompts(self) -> list[str]:
        q = self.quality
        return [prompt_text(f"quality-{i}", 24, salt=7919) for i in range(q.num_prompts)] if q else []

    def _complete(self, srv: RunningServer, prompts: list[str], max_tokens: int) -> list[str | None]:
        out: list[str | None] = [None] * len(prompts)

        def one(i: int) -> None:
            conn = http.client.HTTPConnection(srv.host, srv.port, timeout=60)
            try:
                body = {
                    "model": srv.model,
                    "prompt": prompts[i],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "ignore_eos": True,
                    "cache_prompt": False,
                }
                conn.request(
                    "POST", "/v1/completions", body=json.dumps(body), headers={"Content-Type": "application/json"}
                )
                resp = conn.getresponse()
                data = json.loads(resp.read())
                out[i] = data["choices"][0]["text"] if resp.status == 200 else None
            except (OSError, ValueError, KeyError, http.client.HTTPException):
                out[i] = None
            finally:
                conn.close()

        threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(len(prompts))]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=90)
        return out

    def prepare(
        self,
        run_dir: Path,
        log_event: Any,
        *,
        register_process: Any = None,
        update_process: Any = None,
    ) -> dict[str, Any] | None:
        """Generate greedy reference outputs once per study with the most conservative scheduling (1 slot)."""
        if not self.quality or not self.quality.enabled or not self.launcher.controls_server:
            return {"quality_reference": None, "reason": "quality check disabled or endpoint not controlled"}
        path = Path(run_dir) / QUALITY_REFERENCE
        if path.is_file():
            return {"quality_reference": QUALITY_REFERENCE, "reused": True}
        base = dict(self.cfg.baseline.params) if self.cfg.baseline else {}
        ref_params = {
            **base,
            **({"parallel": 1} if "parallel" in self.launcher.rules() else {}),
            **({"max_num_seqs": 1} if "max_num_seqs" in self.launcher.rules() else {}),
        }
        ctx = _PrepContext(self.cfg, Path(run_dir), register_process, update_process)
        t0 = time.monotonic()
        srv = self.launcher.start(ref_params, ctx, Path(run_dir) / "quality_reference_server.log")
        try:
            prompts = self._quality_prompts()
            outputs = [self._complete(srv, [p], self.quality.max_tokens)[0] for p in prompts]  # strictly sequential
        finally:
            self.launcher.stop(srv, ctx)  # marks the recorded process terminated
        if any(o is None for o in outputs):
            raise BackendError("quality reference generation failed", failure_class="unknown")
        doc = {
            "reference_params": ref_params,
            "prompts": prompts,
            "outputs": outputs,
            "max_tokens": self.quality.max_tokens,
            "decoding": "greedy (temperature 0), ignore_eos",
            "server_effective": srv.effective,
            "seconds": round(time.monotonic() - t0, 3),
        }
        atomic_write_json(path, doc)
        return {"quality_reference": QUALITY_REFERENCE, "seconds": doc["seconds"], "params": ref_params}

    def _quality_check(self, srv: RunningServer) -> dict[str, Any]:
        q = self.quality
        if not q or not q.enabled:
            return {"status": "not_assessed", "reason": "quality check disabled in configuration"}
        ref_path = self.run_dir / QUALITY_REFERENCE
        if not ref_path.is_file():
            return {"status": "not_assessed", "reason": "no reference outputs were generated"}
        ref = read_json(ref_path)
        got = self._complete(srv, ref["prompts"], ref["max_tokens"])  # concurrent: exercises batched numerics
        exact = [g == r for g, r in zip(got, ref["outputs"], strict=True)]
        rate = sum(exact) / len(exact)
        agreement = []
        for g, r in zip(got, ref["outputs"], strict=True):
            gw, rw = (g or "").split(), r.split()
            same = 0
            for a, b in zip(gw, rw, strict=False):
                if a != b:
                    break
                same += 1
            agreement.append(same / max(1, len(rw)))
        return {
            "status": "passed" if rate >= q.min_exact_match_rate else "failed",
            "metric": "greedy exact-match rate vs single-slot reference",
            "value": rate,
            "threshold": q.min_exact_match_rate,
            "mean_prefix_word_agreement": sum(agreement) / len(agreement),
            "n_prompts": len(exact),
            "note": "a smoke check of serving correctness, not a model-quality benchmark",
        }

    # ---------------------------------------------------------------- evaluation
    def evaluate(self, ctx: AttemptContext) -> AttemptOutcome:
        adir = ctx.attempt_dir
        env = self.launcher.environment()
        raw: dict[str, str] = {}
        log_path = adir / "server.log"
        try:
            srv = self.launcher.start(ctx.params, ctx, log_path)
        except BackendError as exc:
            if log_path.is_file():
                raw["server_log"] = str(log_path)
            return AttemptOutcome(
                execution_status="failed",
                measurement_origin=self.launcher.origin,
                failure_class=exc.failure_class,
                failure_message=exc.render()[:2000],
                environment=env,
                raw_files=raw,
            )
        warnings: list[str] = []
        try:
            target = EndpointTarget(srv.host, srv.port, srv.model, api_key=self._api_key())
            wl = ctx.workload
            t_w = time.monotonic()
            if wl.warmup:
                warm = run_cohort(
                    target,
                    wl.warmup,
                    self._prompt_for,
                    arrival_process="closed_loop",
                    concurrency=1,
                    request_timeout_s=ctx.timeouts.request_seconds,
                    force_output_length=wl.force_output_length,
                    retain_chunks=False,
                    cancel_event=ctx.cancel_event,
                    cpu_affinity=getattr(self.loadgen, "cpu_affinity", None),
                )
                bad = sum(1 for r in warm.records if r.status != "succeeded")
                if bad:
                    warnings.append(f"{bad} warm-up request(s) did not succeed")
            warmup_s = time.monotonic() - t_w
            load_before = loadavg()
            t_m = time.monotonic()
            if isinstance(self.loadgen, AIPerfLoadGenerator):
                records, client = self._aiperf_cohort(ctx, srv, raw)
            else:
                res = run_cohort(
                    target,
                    wl.requests,
                    self._prompt_for,
                    arrival_process=wl.arrival_process,
                    concurrency=wl.concurrency,
                    request_timeout_s=ctx.timeouts.request_seconds,
                    force_output_length=wl.force_output_length,
                    retain_chunks=ctx.measurement.retain_chunk_timestamps,
                    cancel_event=ctx.cancel_event,
                    cpu_affinity=self.loadgen.cpu_affinity,
                )
                records, client = res.records, {**res.client, "origin_wall_ns": res.origin_wall_ns}
            measurement_s = time.monotonic() - t_m
            env["loadavg_before_after_cohort"] = [load_before, loadavg()]
            if ctx.cancel_event.is_set():
                return AttemptOutcome(
                    execution_status="cancelled",
                    measurement_origin=self.launcher.origin,
                    failure_class="transient",
                    failure_message="cancelled during measurement",
                    environment=env,
                    raw_files=raw,
                )
            quality = (
                self._quality_check(srv)
                if self.launcher.controls_server
                else {"status": "not_assessed", "reason": "endpoint not controlled by TITAN"}
            )
        finally:
            stop = self.launcher.stop(srv, ctx)
            if log_path.is_file():
                raw["server_log"] = str(log_path)
        env.update({"client": client, "server_stop": stop, "unverifiable_settings": srv.unverifiable})
        return AttemptOutcome(
            execution_status="succeeded",
            measurement_origin=self.launcher.origin,
            requests=records,
            startup_seconds=round(srv.startup_seconds, 6),
            warmup_seconds=round(warmup_s, 6),
            measurement_seconds=round(measurement_s, 6),
            teardown_seconds=stop.get("teardown_seconds"),
            effective_config=srv.effective,
            effective_config_verified=srv.verified,
            environment=env,
            quality=quality,
            warnings=warnings,
            raw_files=raw,
        )

    def _api_key(self) -> str | None:
        name = getattr(self.cfg.backend, "api_key_env", None)
        return os.environ.get(name) if name else None

    @staticmethod
    def _prompt_for(req: PlannedRequest) -> str:
        return prompt_text(req.request_id, req.prompt_tokens)

    def _aiperf_cohort(
        self, ctx: AttemptContext, srv: RunningServer, raw: dict[str, str]
    ) -> tuple[list[Any], dict[str, Any]]:
        lg = self.loadgen
        if not isinstance(lg, AIPerfLoadGenerator):  # explicit: asserts vanish under python -O
            raise BackendError("internal: AIPerf cohort requested without an AIPerf load generator")
        adir = ctx.attempt_dir
        trace = adir / "aiperf_trace.jsonl"
        schedule = aiperf_adapter.write_trace(ctx.workload.requests, trace)
        art = adir / "aiperf"
        slos = self.cfg.request_slos
        cmd = aiperf_adapter.build_command(
            _resolve_binary(lg.executable),
            model=srv.model,
            url=f"http://{srv.host}:{srv.port}",
            tokenizer=lg.tokenizer,
            trace=trace,
            artifact_dir=art,
            seed=ctx.seed,
            request_timeout_s=ctx.timeouts.request_seconds,
            force_output_length=ctx.workload.force_output_length,
            goodput=aiperf_adapter.goodput_spec(
                slos.ttft_ms.maximum if slos.ttft_ms else None,
                slos.end_to_end_ms.maximum if slos.end_to_end_ms else None,
            ),
            workers_max=lg.workers_max,
            extra_args=lg.extra_args,
        )
        proc = ManagedProcess(cmd, log_path=adir / "aiperf.log", purpose="aiperf", cpu_affinity=lg.cpu_affinity)
        proc.start()
        pid = ctx.register_process(proc.registration(ctx.attempt_id))
        deadline = ctx.deadline_monotonic
        while True:
            code = proc.poll()
            if code is not None:
                break
            if ctx.cancel_event.wait(0.25) or time.monotonic() > deadline:
                code = proc.terminate(grace_seconds=10.0)
                break
        proc.terminate(grace_seconds=1.0)  # releases the log handle; no-op for an exited process
        ctx.update_process(pid, "exited", {"exit_code": code})
        raw["aiperf_trace"] = str(trace)
        raw["aiperf_log"] = str(adir / "aiperf.log")
        for name in ("profile_export.jsonl", "profile_export_aiperf.json"):
            if (art / name).is_file():
                raw[f"aiperf_{name}"] = str(art / name)
        records, stats = aiperf_adapter.parse_records(
            art / "profile_export.jsonl",
            ctx.workload.requests,
            schedule,
            retain_chunks=ctx.measurement.retain_chunk_timestamps,
        )
        client = {
            "kind": "aiperf",
            "version": self.aiperf_version,
            "exit_code": code,
            "command": cmd,
            "parse_stats": stats,
            "aiperf_original": aiperf_adapter.original_summary(art / "profile_export_aiperf.json"),
            "schedule_note": "AIPerf schedule origin reconstructed as min(credit_issued - scheduled)",
        }
        if code not in (0, None):
            client["warning"] = f"AIPerf exited with code {code}; per-request records were parsed anyway"
        return records, client


class _PrepContext:
    """Minimal attempt-like context for one-off study preparation (no budget, recorded as an event)."""

    def __init__(self, cfg: StudyConfig, run_dir: Path, register: Any = None, update: Any = None):
        self.timeouts = cfg.timeouts
        self.cancel_event = threading.Event()
        self.attempt_id = None
        self.run_dir = run_dir
        self._register = register
        self._update = update

    def register_process(self, info: dict[str, Any]) -> Any:
        # recorded without an attempt id: `titan resume` stops it after a crash like any owned server
        if self._register is None:
            return None
        return self._register({**info, "purpose": f"{info.get('purpose', 'server')} (preparation)"})

    def update_process(self, proc_id: Any, status: str, detail: Any = None) -> None:
        if self._update is not None:
            self._update(proc_id, status, detail)


def create_live_backend(cfg: StudyConfig, run_dir: Any) -> LiveBackend:
    be = cfg.backend
    if isinstance(be, LlamaCppBackendConfig):
        launcher: ServerLauncher = LlamaCppLauncher(be)
    elif isinstance(be, VllmBackendConfig):
        launcher = VllmLauncher(be)
    elif isinstance(be, OpenAIEndpointBackendConfig):
        launcher = AttachedEndpoint(be)
    else:  # pragma: no cover - guarded by the registry
        raise KeyError(be.kind)
    return LiveBackend(cfg, Path(run_dir), launcher)
