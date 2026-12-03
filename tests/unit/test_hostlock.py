"""Host-wide measurement lock (DECISIONS D11): live attempts exclusive, everything else shared."""

from __future__ import annotations

import subprocess
import sys
import time

import pytest

from titan_inference.errors import BackendError
from titan_inference.hostlock import host_lock, lock_path

# A second process holds the lock until it reads a line from stdin.
HOLDER = """
import sys
from titan_inference.hostlock import host_lock
with host_lock(exclusive=sys.argv[1] == "exclusive", timeout_s=5):
    print("ready", flush=True)
    sys.stdin.readline()
"""


@pytest.fixture
def lock_file(tmp_path, monkeypatch):
    path = tmp_path / "host.lock"
    monkeypatch.setenv("TITAN_HOST_LOCK", str(path))
    return path


def _holder(exclusive: bool) -> subprocess.Popen:
    mode = "exclusive" if exclusive else "shared"
    p = subprocess.Popen([sys.executable, "-c", HOLDER, mode], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert p.stdout is not None and p.stdout.readline().strip() == "ready", "holder never acquired the lock"
    return p


def _release(p: subprocess.Popen) -> None:
    if p.stdin is not None:
        p.stdin.write("\n")
        p.stdin.close()
    p.wait(10)


def test_lock_location_follows_the_environment(lock_file, monkeypatch):
    assert lock_path() == lock_file
    monkeypatch.setenv("TITAN_HOST_LOCK", "off")
    assert lock_path() is None


def test_shared_holders_coexist_but_exclude_a_live_measurement(lock_file):
    p = _holder(exclusive=False)
    try:
        with host_lock(exclusive=False, timeout_s=1) as waited:  # another simulated attempt: allowed
            assert waited < 1
        t0 = time.monotonic()
        with pytest.raises(BackendError, match="host busy") as exc:  # a live attempt waits, then gives up
            with host_lock(exclusive=True, timeout_s=0.6):
                pass
        assert exc.value.failure_class == "transient" and time.monotonic() - t0 >= 0.6
    finally:
        _release(p)
    with host_lock(exclusive=True, timeout_s=1):  # released: the live attempt proceeds
        pass


def test_a_live_measurement_excludes_everything_else(lock_file):
    p = _holder(exclusive=True)
    try:
        with pytest.raises(BackendError, match="host busy"):
            with host_lock(exclusive=False, timeout_s=0.5):
                pass
    finally:
        _release(p)
