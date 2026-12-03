"""Task-owned process management with identity checks that survive PID reuse.

A PID alone cannot identify a process after a crash: the kernel may have
recycled it. On Linux, TITAN records ``(pid, start_ticks)`` where
``start_ticks`` is field 22 of ``/proc/<pid>/stat`` (process start time in
clock ticks since boot). A recorded process is treated as *ours* only if both
match. Elsewhere ownership is reported as ``unknown`` and TITAN does not kill
anything it cannot prove it owns.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

from .canonical import canonical_json, sha256_text


def start_ticks(pid: int) -> int | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    # The command name may contain spaces/parentheses; fields resume after the last ')'.
    rest = raw[raw.rfind(")") + 2 :].split()
    try:
        return int(rest[19])  # field 22 overall -> index 19 after pid and comm
    except (IndexError, ValueError):
        return None


def identity_status(pid: int, ticks: int | None) -> str:
    """Return ``alive_same``, ``alive_other`` (PID reused), ``exited`` or ``unknown``."""
    if not Path("/proc").is_dir():
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return "exited"
        except PermissionError:
            return "unknown"
        return "unknown"
    current = start_ticks(pid)
    if current is None:
        return "exited"
    if ticks is None:
        return "unknown"
    return "alive_same" if current == ticks else "alive_other"


class ManagedProcess:
    """A child process started by TITAN in its own process group, with a log file."""

    def __init__(
        self,
        args: list[str],
        *,
        log_path: Path,
        purpose: str,
        env: dict[str, str] | None = None,
        cwd: Path | None = None,
        cpu_affinity: list[int] | None = None,
    ):
        if not args or not all(isinstance(a, str) for a in args):
            raise ValueError("process arguments must be a non-empty list of strings (no shell strings)")
        self.args = list(args)
        self.log_path = Path(log_path)
        self.purpose = purpose
        self.env = env
        self.cwd = cwd
        self.cpu_affinity = list(cpu_affinity) if cpu_affinity else None
        self.proc: subprocess.Popen[bytes] | None = None
        self.ticks: int | None = None
        self._log_fh: Any = None

    @property
    def command_sha256(self) -> str:
        return sha256_text(canonical_json(self.args))

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = open(self.log_path, "ab")  # noqa: SIM115 - closed in terminate()
        affinity = self.cpu_affinity

        def _pre() -> None:  # runs in the child before exec
            if affinity and hasattr(os, "sched_setaffinity"):
                os.sched_setaffinity(0, set(affinity))

        self.proc = subprocess.Popen(  # noqa: S603 - argument array, no shell
            self.args,
            stdin=subprocess.DEVNULL,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            env=self.env,
            cwd=self.cwd,
            start_new_session=True,
            preexec_fn=_pre if affinity else None,  # noqa: PLW1509
        )
        self.ticks = start_ticks(self.proc.pid)

    @property
    def pid(self) -> int:
        if self.proc is None:
            raise RuntimeError("process not started")
        return self.proc.pid

    def poll(self) -> int | None:
        return None if self.proc is None else self.proc.poll()

    def registration(self, attempt_id: str | None) -> dict[str, Any]:
        return {
            "attempt_id": attempt_id,
            "pid": self.pid,
            "start_ticks": self.ticks,
            "purpose": self.purpose,
            "command_sha256": self.command_sha256,
            "detail": {"args": self.args, "log": str(self.log_path), "cpu_affinity": self.cpu_affinity},
        }

    def terminate(self, grace_seconds: float = 10.0) -> int | None:
        """SIGTERM the process group, then SIGKILL after ``grace_seconds``. Returns the exit code."""
        if self.proc is None:
            return None
        code = self.proc.poll()
        if code is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + grace_seconds
            while time.monotonic() < deadline:
                code = self.proc.poll()
                if code is not None:
                    break
                time.sleep(0.05)
            if code is None:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                code = self.proc.wait(timeout=10)
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None
        return code


def terminate_recorded(pid: int, ticks: int | None, grace_seconds: float = 10.0) -> str:
    """Terminate a recorded process from an earlier session only if its identity is proven."""
    status = identity_status(pid, ticks)
    if status != "alive_same":
        return status
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return "exited"
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        if identity_status(pid, ticks) != "alive_same":
            return "terminated"
        time.sleep(0.1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    return "killed"
