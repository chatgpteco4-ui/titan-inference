"""Host-level measurement lock: one live measurement window at a time per host.

Live attempts with a task-owned server take the lock *exclusively* from server start to
server stop; every other TITAN attempt (synthetic, replay) takes it *shared*. Two TITAN
measurements can therefore never overlap, and simulated work never runs inside a live
measurement window. The lock cannot police unrelated processes, so live attempts also record
``/proc/loadavg`` before and after the cohort as a contamination indicator.

Location: ``$TITAN_HOST_LOCK`` (set it to ``off`` to disable), default
``~/.cache/titan/host-measurement.lock``. Local filesystem only (``flock``).
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .errors import BackendError


def lock_path() -> Path | None:
    raw = os.environ.get("TITAN_HOST_LOCK", "")
    if raw.lower() == "off":
        return None
    return Path(raw).expanduser() if raw else Path.home() / ".cache" / "titan" / "host-measurement.lock"


@contextmanager
def host_lock(*, exclusive: bool, timeout_s: float) -> Iterator[float]:
    """Hold the host lock; yields the seconds spent waiting. Raises a transient BackendError on timeout."""
    path = lock_path()
    if path is None:
        yield 0.0
        return
    try:
        import fcntl
    except ImportError:  # pragma: no cover - non-POSIX: no host lock, documented limitation
        yield 0.0
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+")  # noqa: SIM115 - held for the duration of the context
    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    t0 = time.monotonic()
    try:
        while True:
            try:
                fcntl.flock(fh.fileno(), mode | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if time.monotonic() - t0 > timeout_s:
                    raise BackendError(
                        f"host busy: another TITAN measurement or study held {path} for more than {timeout_s:.0f} s",
                        failure_class="transient",
                    ) from exc
                time.sleep(0.25)
        try:
            yield time.monotonic() - t0
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    finally:
        fh.close()


def loadavg() -> str | None:
    try:
        return Path("/proc/loadavg").read_text().strip()
    except OSError:
        return None
