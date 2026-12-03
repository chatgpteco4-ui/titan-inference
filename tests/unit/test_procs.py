"""Process identity: TITAN signals a recorded process only if its PID *and* start time still match."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

import pytest

from titan_inference.procs import ManagedProcess, group_members, identity_status, start_ticks, terminate_recorded

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc identity is Linux-only")


def _sleeper(argv0: str = "sleep") -> subprocess.Popen:
    return subprocess.Popen([argv0, "30"], start_new_session=True)


def _gone(p: subprocess.Popen) -> bool:
    for _ in range(50):
        if p.poll() is not None:
            return True
        time.sleep(0.05)
    return False


def test_start_ticks_identifies_a_live_process_and_rejects_a_missing_one():
    assert isinstance(start_ticks(os.getpid()), int)
    p = _sleeper()
    p.kill()
    p.wait()
    assert start_ticks(p.pid) is None  # reaped: no /proc entry


def test_start_ticks_parses_command_names_with_spaces_and_parentheses(tmp_path):
    odd = tmp_path / "a) b (c"  # /proc/<pid>/stat wraps the command name in parentheses
    os.symlink(shutil.which("sleep"), odd)
    p = _sleeper(str(odd))
    try:
        ticks = start_ticks(p.pid)
        assert isinstance(ticks, int) and ticks > 0
        assert identity_status(p.pid, ticks) == "alive_same"
    finally:
        p.kill()
        p.wait()


def test_a_reused_pid_is_never_signalled():
    p = _sleeper()
    try:
        ticks = start_ticks(p.pid)
        assert ticks is not None
        # The recorded start time differs: the PID now belongs to a different process.
        assert identity_status(p.pid, ticks + 1) == "alive_other"
        assert terminate_recorded(p.pid, ticks + 1, grace_seconds=0.5) == "alive_other"
        assert p.poll() is None  # untouched
        assert identity_status(p.pid, None) == "unknown"
        assert terminate_recorded(p.pid, None, grace_seconds=0.5) == "unknown"
        assert p.poll() is None  # an unproven identity is never signalled either
        # With the proven identity, the recorded process (and its group) is stopped.
        assert terminate_recorded(p.pid, ticks, grace_seconds=1) in ("terminated", "killed")  # zombie until reaped
        assert _gone(p)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


# A leader that exits on SIGTERM and a forked worker in its process group that ignores SIGTERM: the
# shape of a multi-process engine (vLLM's engine core / tensor-parallel workers, MPI ranks) whose
# worker outlives the leader (audit M-2).
_LEADER_WITH_STUBBORN_WORKER = r"""
import os, signal, sys, time
child = os.fork()
if child == 0:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    with open(sys.argv[1] + ".tmp", "w") as f:
        f.write(str(os.getpid()))
    os.replace(sys.argv[1] + ".tmp", sys.argv[1])
    while True:
        time.sleep(0.05)
signal.signal(signal.SIGTERM, lambda *a: os._exit(0))
while True:
    time.sleep(0.05)
"""


def _live(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            raw = f.read()
    except OSError:
        return False
    return raw[raw.rfind(")") + 2 :].split()[0] != "Z"


def _start_leader(tmp_path) -> tuple[ManagedProcess, int]:
    script = tmp_path / "leader.py"
    script.write_text(_LEADER_WITH_STUBBORN_WORKER, encoding="utf-8")
    pidfile = tmp_path / "worker.pid"
    proc = ManagedProcess(
        [sys.executable, "-I", str(script), str(pidfile)], log_path=tmp_path / "l.log", purpose="test"
    )
    proc.start()
    deadline = time.monotonic() + 20
    while not pidfile.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    worker = int(pidfile.read_text(encoding="utf-8"))
    return proc, worker


def test_terminate_kills_group_members_that_outlive_the_leader(tmp_path):
    proc, worker = _start_leader(tmp_path)
    try:
        assert (worker, start_ticks(worker)) in proc.group_snapshot()
        code = proc.terminate(grace_seconds=1.0)
        assert code is not None
        assert proc.surviving_members == [worker]  # it ignored SIGTERM, so it needed SIGKILL
        assert not _live(worker)
        assert group_members(proc.pid, exclude=proc.pid) == []
    finally:
        if _live(worker):
            os.kill(worker, 9)


def test_terminate_recorded_kills_a_registered_group_member_that_ignores_sigterm(tmp_path):
    proc, worker = _start_leader(tmp_path)
    try:
        ticks = start_ticks(worker)
        assert (
            terminate_recorded(worker, ticks, grace_seconds=0.5) == "killed"
        )  # not a group leader: signalled directly
        for _ in range(100):
            if not _live(worker):
                break
            time.sleep(0.05)
        assert not _live(worker)
        assert identity_status(proc.pid, proc.ticks) == "alive_same"  # the leader was not touched
    finally:
        proc.terminate(grace_seconds=1.0)
        if _live(worker):
            os.kill(worker, 9)


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity") or len(os.sched_getaffinity(0)) < 2, reason="needs 2+ CPUs")
def test_cpu_affinity_is_applied_to_every_thread_without_preexec_fn(tmp_path):
    """Audit m-12: affinity is set on the started process (all of its threads), not in a preexec_fn."""
    cpu = min(os.sched_getaffinity(0))
    script = tmp_path / "threads.py"
    script.write_text(
        "import threading, time\n"
        "for _ in range(3):\n"
        "    threading.Thread(target=time.sleep, args=(30,), daemon=True).start()\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    proc = ManagedProcess(
        [sys.executable, "-I", str(script)], log_path=tmp_path / "t.log", purpose="test", cpu_affinity=[cpu]
    )
    proc.start()
    try:
        time.sleep(0.5)  # threads started after pinning inherit the mask
        tids = [int(t) for t in os.listdir(f"/proc/{proc.pid}/task")]
        assert len(tids) >= 4
        assert all(os.sched_getaffinity(tid) == {cpu} for tid in tids)
    finally:
        proc.terminate(grace_seconds=1.0)
