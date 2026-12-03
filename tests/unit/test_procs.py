"""Process identity: TITAN signals a recorded process only if its PID *and* start time still match."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

import pytest

from titan_inference.procs import identity_status, start_ticks, terminate_recorded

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
