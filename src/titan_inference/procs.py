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


def _stat_fields(pid: int) -> list[str] | None:
    """Fields of ``/proc/<pid>/stat`` after the command name: ``[state, ppid, pgrp, session, ...]``."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    # The command name may contain spaces/parentheses; fields resume after the last ')'.
    return raw[raw.rfind(")") + 2 :].split()


def start_ticks(pid: int) -> int | None:
    rest = _stat_fields(pid)
    if rest is None:
        return None
    try:
        return int(rest[19])  # field 22 overall -> index 19 after pid and comm
    except (IndexError, ValueError):
        return None


def group_members(pgid: int, *, exclude: int | None = None) -> list[tuple[int, int]]:
    """Live (non-zombie) processes whose process group is ``pgid``, as sorted ``(pid, start_ticks)``.

    Multi-process engines (vLLM's engine core and tensor-parallel workers, MPI ranks) run their
    workers in the server's process group. Empty where ``/proc`` is unavailable.
    """
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return []
    out: list[tuple[int, int]] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == exclude:
            continue
        rest = _stat_fields(pid)
        if rest is None or len(rest) < 20 or rest[0] == "Z":
            continue
        try:
            if int(rest[2]) != pgid:
                continue
            out.append((pid, int(rest[19])))
        except ValueError:
            continue
    return sorted(out)


def pin_threads(pid: int, cpus: set[int]) -> None:
    """Restrict every thread of ``pid`` to ``cpus``; threads it starts later inherit the mask.

    Called right after the process starts. Threads are enumerated from ``/proc/<pid>/task`` until no
    new one appears, so a thread created while pinning is not missed.
    """
    seen: set[int] = set()
    for _ in range(5):
        try:
            tids = {int(t) for t in os.listdir(f"/proc/{pid}/task")}
        except OSError:
            tids = {pid}
        for tid in tids - seen:
            try:
                os.sched_setaffinity(tid, cpus)
            except OSError:  # the thread (or process) has already exited
                pass
        seen |= tids
        try:
            if {int(t) for t in os.listdir(f"/proc/{pid}/task")} <= seen:
                return
        except OSError:
            return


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
        self.surviving_members: list[int] = []

    @property
    def command_sha256(self) -> str:
        return sha256_text(canonical_json(self.args))

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = open(self.log_path, "ab")  # noqa: SIM115 - closed in terminate()
        # No preexec_fn: it is unsafe while TITAN runs threads (heartbeat, attempt worker) — the child
        # can deadlock before exec. The CPU affinity is applied to the started process instead.
        self.proc = subprocess.Popen(  # noqa: S603 - argument array, no shell
            self.args,
            stdin=subprocess.DEVNULL,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            env=self.env,
            cwd=self.cwd,
            start_new_session=True,
        )
        self.ticks = start_ticks(self.proc.pid)
        if self.cpu_affinity and hasattr(os, "sched_setaffinity"):
            pin_threads(self.proc.pid, set(self.cpu_affinity))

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

    def group_snapshot(self) -> list[tuple[int, int]]:
        """Current members of this process's group other than the leader, as ``(pid, start_ticks)``."""
        return [] if self.proc is None else group_members(self.proc.pid, exclude=self.proc.pid)

    def _leader_exited(self) -> bool:
        """Has the leader exited? Checked without reaping it where possible (``WNOWAIT``), so that
        its PID — and with it the process-group ID — cannot be reused while the group is cleaned up."""
        assert self.proc is not None
        if self.proc.returncode is not None:
            return True
        if hasattr(os, "waitid"):
            try:
                res = os.waitid(os.P_PID, self.proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            except ChildProcessError:
                return self.proc.poll() is not None
            return res is not None
        return self.proc.poll() is not None

    def _signal_group(self, sig: int) -> None:
        assert self.proc is not None
        try:
            os.killpg(self.proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def terminate(self, grace_seconds: float = 10.0) -> int | None:
        """Stop the whole process group: SIGTERM, then SIGKILL after ``grace_seconds``.

        The group is done only when the leader **and** every other member have exited: a worker
        that outlives its leader (and would keep, say, GPU memory) is killed too. Returns the
        leader's exit code; ``surviving_members`` lists members that needed SIGKILL.
        """
        self.surviving_members = []
        if self.proc is None:
            return None
        if self.proc.returncode is None:
            # Not reaped yet: until it is, the leader's PID (= the group ID) cannot be reused.
            self._signal_group(signal.SIGTERM)
            deadline = time.monotonic() + grace_seconds
            while time.monotonic() < deadline:
                if self._leader_exited() and not self.group_snapshot():
                    break
                time.sleep(0.05)
            members = self.group_snapshot()
            if members or not self._leader_exited():
                self.surviving_members = [pid for pid, _ in members]
                self._signal_group(signal.SIGKILL)
                end = time.monotonic() + 10.0
                while self.group_snapshot() and time.monotonic() < end:
                    time.sleep(0.05)
            code = self.proc.wait(timeout=10)
        else:
            # Reaped elsewhere: only members started after our leader can belong to its group.
            code = self.proc.returncode
            late = [pid for pid, ticks in self.group_snapshot() if self.ticks is None or ticks >= self.ticks]
            for sig in (signal.SIGTERM, signal.SIGKILL):
                for pid in late:
                    try:
                        os.kill(pid, sig)
                    except ProcessLookupError:
                        pass
                if not self.group_snapshot():
                    break
                time.sleep(min(grace_seconds, 2.0))
            self.surviving_members = late
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None
        return code


def terminate_recorded(pid: int, ticks: int | None, grace_seconds: float = 10.0) -> str:
    """Terminate a recorded process from an earlier session only if its identity is proven.

    A group leader is stopped with its whole process group. A recorded group *member* (a worker
    registered by its own ``(pid, start_ticks)``) is not a group leader, so it is signalled
    directly — including the final SIGKILL.
    """
    status = identity_status(pid, ticks)
    if status != "alive_same":
        return status
    rest = _stat_fields(pid)
    is_leader = rest is not None and len(rest) > 2 and rest[2] == str(pid)

    def send(sig: int) -> bool:
        try:
            if is_leader:
                os.killpg(pid, sig)
            else:
                os.kill(pid, sig)
        except (ProcessLookupError, PermissionError):
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                return False
        return True

    if not send(signal.SIGTERM):
        return "exited"
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        if identity_status(pid, ticks) != "alive_same":
            return "terminated"
        time.sleep(0.1)
    if identity_status(pid, ticks) == "alive_same":
        send(signal.SIGKILL)
    return "killed"
