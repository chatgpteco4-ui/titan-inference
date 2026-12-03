"""Durable study state: one SQLite database (single writer) plus immutable per-attempt artifacts.

Durability assumptions (documented in docs/architecture.md):

* The study directory lives on a local POSIX filesystem with working
  ``fsync``/``rename`` and ``flock`` semantics. Network or sync folders
  (NFS, SMB, OneDrive, Dropbox) are *not* supported for the writer.
* Exactly one process writes a study at a time. This is enforced with an
  exclusive ``flock`` on ``study.lock``; the kernel releases it when the owner
  dies, so a crashed run never leaves a stale lock behind.
* Every state transition is its own transaction with ``synchronous=FULL``
  and a rollback journal (``journal_mode=DELETE``), the most portable choice.
* Artifacts are written atomically *before* the terminal record that
  references them, and the terminal record stores their SHA-256.
"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .canonical import atomic_write_json, canonical_json, read_json
from .errors import ResumeIncompatibleError, StateError, StudyLockedError, TerminalConflictError

STATE_SCHEMA_VERSION = 1
DB_NAME = "study.sqlite"
LOCK_NAME = "study.lock"
HEARTBEAT_NAME = "heartbeat.json"
MANIFEST_NAME = "manifest.json"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    seq INTEGER NOT NULL UNIQUE,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    active_seconds REAL,
    end_reason TEXT,
    pid INTEGER NOT NULL,
    host TEXT NOT NULL,
    command TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trials (
    trial_id TEXT PRIMARY KEY,
    seq INTEGER NOT NULL UNIQUE,
    phase TEXT NOT NULL CHECK (phase IN ('search','confirmation')),
    arm TEXT,
    candidate_id TEXT NOT NULL,
    params_json TEXT NOT NULL,
    proposal_source TEXT NOT NULL,
    proposal_meta_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running','complete','failed','interrupted','incomplete')),
    created_at TEXT NOT NULL,
    finished_at TEXT,
    feasibility TEXT CHECK (feasibility IN ('feasible','infeasible','unknown')),
    objective_value REAL,
    eligible INTEGER,
    aggregate_json TEXT,
    note TEXT
);
CREATE TABLE IF NOT EXISTS attempts (
    attempt_id TEXT PRIMARY KEY,
    seq INTEGER NOT NULL UNIQUE,
    trial_id TEXT NOT NULL REFERENCES trials(trial_id),
    repetition_index INTEGER NOT NULL,
    retry_of TEXT REFERENCES attempts(attempt_id),
    status TEXT NOT NULL CHECK (status IN ('pending','running','succeeded','failed','interrupted','cancelled','skipped')),
    consumed INTEGER NOT NULL DEFAULT 0,
    session_id TEXT,
    seed INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    started_at TEXT,
    ended_at TEXT,
    duration_s REAL,
    failure_class TEXT,
    failure_message TEXT,
    measurement_origin TEXT,
    outcome_path TEXT,
    outcome_sha256 TEXT,
    requests_path TEXT,
    requests_sha256 TEXT,
    quality_status TEXT,
    metrics_json TEXT,
    budget_before_json TEXT,
    budget_after_json TEXT
);
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    session_id TEXT,
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS processes (
    proc_id INTEGER PRIMARY KEY AUTOINCREMENT,
    attempt_id TEXT,
    pid INTEGER NOT NULL,
    start_ticks INTEGER,
    purpose TEXT NOT NULL,
    command_sha256 TEXT NOT NULL,
    status TEXT NOT NULL,
    registered_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    detail_json TEXT NOT NULL
);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _lock_file(fh: Any) -> None:
    if sys.platform == "win32":  # pragma: no cover - Windows fallback, untested in CI
        import msvcrt

        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


class StudyStore:
    """Access to one study directory. Writers must hold :meth:`writer_lock`."""

    def __init__(self, run_dir: Path, *, readonly: bool = False):
        self.run_dir = Path(run_dir)
        self.readonly = readonly
        db = self.run_dir / DB_NAME
        if readonly:
            # as_uri() percent-encodes '#', '?' and '%': a raw path would let them cut off "?mode=ro"
            # (the database would then be opened read-write, or a stray file created).
            uri = db.resolve().as_uri() + "?mode=ro"
            self.conn = sqlite3.connect(uri, uri=True, isolation_level=None, check_same_thread=False)
        else:
            self.conn = sqlite3.connect(db, isolation_level=None, check_same_thread=False)
            self.conn.execute("PRAGMA journal_mode=DELETE")
            self.conn.execute("PRAGMA synchronous=FULL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.row_factory = sqlite3.Row
        self._lock_fh: Any = None
        self._tx_lock = threading.RLock()
        self.session_id: str | None = None
        self._session_started_mono: float | None = None
        self._hb_stop = threading.Event()
        self._hb_thread: threading.Thread | None = None

    # ------------------------------------------------------------------ lifecycle
    @classmethod
    def create(cls, run_dir: Path, meta: dict[str, Any]) -> StudyStore:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        store = cls(run_dir)
        store.conn.executescript(_SCHEMA)
        with store.transaction() as cur:
            cur.execute("INSERT INTO meta(key, value) VALUES ('state_schema_version', ?)", (str(STATE_SCHEMA_VERSION),))
            for k, v in meta.items():
                cur.execute("INSERT INTO meta(key, value) VALUES (?, ?)", (k, canonical_json(v)))
        return store

    @classmethod
    def open(cls, run_dir: Path, *, readonly: bool = False) -> StudyStore:
        run_dir = Path(run_dir)
        if not (run_dir / DB_NAME).is_file():
            raise ResumeIncompatibleError(f"{run_dir} is not a TITAN study directory (missing {DB_NAME})")
        try:
            store = cls(run_dir, readonly=readonly)
        except sqlite3.Error as exc:
            raise StateError(f"{run_dir}: the study database cannot be opened: {exc}") from exc
        try:
            version = store.get_raw_meta("state_schema_version")
        except sqlite3.Error as exc:
            store.close()
            raise StateError(f"{run_dir}: the study database is unreadable: {exc}") from exc
        if version != str(STATE_SCHEMA_VERSION):
            store.close()
            raise ResumeIncompatibleError(
                f"study state schema {version!r} is not supported by this TITAN release (expects {STATE_SCHEMA_VERSION})"
            )
        return store

    def close(self) -> None:
        self.stop_heartbeat()
        try:
            self.conn.close()
        finally:
            if self._lock_fh is not None:
                self._lock_fh.close()
                self._lock_fh = None

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Cursor]:
        if self.readonly:
            raise StateError("read-only study handle cannot write")
        with self._tx_lock:  # backends may log from their worker thread
            cur = self.conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                yield cur
            except BaseException:
                cur.execute("ROLLBACK")
                raise
            else:
                cur.execute("COMMIT")

    # ------------------------------------------------------------------ locking & sessions
    def acquire_writer_lock(self) -> None:
        """Take the study's exclusive writer lock (idempotent for this handle)."""
        if self._lock_fh is not None:
            return
        path = self.run_dir / LOCK_NAME
        fh = open(path, "a+", encoding="utf-8")  # noqa: SIM115 - lifetime spans the session
        try:
            _lock_file(fh)
        except OSError as exc:
            fh.close()
            holder = ""
            try:
                holder = path.read_text(encoding="utf-8").strip()
            except OSError:
                pass
            raise StudyLockedError(
                f"study {self.run_dir} is being written by another live process", details=[holder] if holder else []
            ) from exc
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "locked_at": utcnow()}) + "\n")
        fh.flush()
        self._lock_fh = fh

    def start_session(self, command: str) -> str:
        with self.transaction() as cur:
            row = cur.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM sessions").fetchone()
            seq = int(row[0])
            sid = f"S{seq:04d}"
            cur.execute(
                "INSERT INTO sessions(session_id, seq, started_at, pid, host, command) VALUES (?,?,?,?,?,?)",
                (sid, seq, utcnow(), os.getpid(), socket.gethostname(), command),
            )
        self.session_id = sid
        self._session_started_mono = time.monotonic()
        self._write_heartbeat()
        self._hb_stop.clear()
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, name="titan-heartbeat", daemon=True)
        self._hb_thread.start()
        return sid

    def session_elapsed(self) -> float:
        if self._session_started_mono is None:
            return 0.0
        return time.monotonic() - self._session_started_mono

    def _write_heartbeat(self) -> None:
        atomic_write_json(
            self.run_dir / HEARTBEAT_NAME,
            {
                "session_id": self.session_id,
                "pid": os.getpid(),
                "active_seconds": round(self.session_elapsed(), 6),
                "written_at": utcnow(),
            },
        )

    def _heartbeat_loop(self) -> None:
        while not self._hb_stop.wait(1.0):
            try:
                self._write_heartbeat()
            except OSError:  # pragma: no cover - disk full etc.; the session end record still bounds time
                pass

    def stop_heartbeat(self) -> None:
        self._hb_stop.set()
        if self._hb_thread is not None:
            self._hb_thread.join(timeout=5)
            self._hb_thread = None

    def end_session(self, reason: str) -> None:
        if self.session_id is None:
            return
        self.stop_heartbeat()
        active = self.session_elapsed()
        with self.transaction() as cur:
            cur.execute(
                "UPDATE sessions SET ended_at=?, active_seconds=?, end_reason=? WHERE session_id=? AND ended_at IS NULL",
                (utcnow(), active, reason, self.session_id),
            )
        self.session_id = None
        self._session_started_mono = None

    # ------------------------------------------------------------------ meta & events
    def get_raw_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return None if row is None else row[0]

    def get_meta(self, key: str, default: Any = None) -> Any:
        raw = self.get_raw_meta(key)
        return default if raw is None else json.loads(raw)

    def set_meta(self, key: str, value: Any, cur: sqlite3.Cursor | None = None) -> None:
        sql = "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value"
        if cur is not None:
            cur.execute(sql, (key, canonical_json(value)))
        else:
            with self.transaction() as c:
                c.execute(sql, (key, canonical_json(value)))

    def event(self, kind: str, payload: dict[str, Any] | None = None, cur: sqlite3.Cursor | None = None) -> None:
        sql = "INSERT INTO events(ts, session_id, kind, payload_json) VALUES (?,?,?,?)"
        args = (utcnow(), self.session_id, kind, canonical_json(payload or {}))
        if cur is not None:
            cur.execute(sql, args)
        else:
            with self.transaction() as c:
                c.execute(sql, args)

    # ------------------------------------------------------------------ trials
    def allocate_trial(
        self,
        *,
        phase: str,
        arm: str | None,
        candidate_id: str,
        params: dict[str, Any],
        proposal_source: str,
        proposal_meta: dict[str, Any],
    ) -> str:
        with self.transaction() as cur:
            seq = int(cur.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM trials").fetchone()[0])
            tid = f"T{seq:04d}"
            cur.execute(
                "INSERT INTO trials(trial_id, seq, phase, arm, candidate_id, params_json, proposal_source, "
                "proposal_meta_json, status, created_at) VALUES (?,?,?,?,?,?,?,?, 'running', ?)",
                (
                    tid,
                    seq,
                    phase,
                    arm,
                    candidate_id,
                    canonical_json(params),
                    proposal_source,
                    canonical_json(proposal_meta),
                    utcnow(),
                ),
            )
            self.event(
                "trial_allocated",
                {"trial_id": tid, "phase": phase, "candidate_id": candidate_id, "proposal_source": proposal_source},
                cur,
            )
        return tid

    def finish_trial(
        self,
        trial_id: str,
        *,
        status: str,
        feasibility: str | None,
        objective_value: float | None,
        eligible: bool,
        aggregate: dict[str, Any] | None,
        note: str | None = None,
    ) -> None:
        with self.transaction() as cur:
            n = cur.execute(
                "UPDATE trials SET status=?, finished_at=?, feasibility=?, objective_value=?, eligible=?, "
                "aggregate_json=?, note=? WHERE trial_id=? AND status='running'",
                (
                    status,
                    utcnow(),
                    feasibility,
                    objective_value,
                    int(eligible),
                    None if aggregate is None else canonical_json(aggregate),
                    note,
                    trial_id,
                ),
            ).rowcount
            if n != 1:
                raise TerminalConflictError(
                    f"trial {trial_id} is not running; refusing to overwrite its terminal record"
                )
            self.event(
                "trial_finished",
                {
                    "trial_id": trial_id,
                    "status": status,
                    "feasibility": feasibility,
                    "objective_value": objective_value,
                    "eligible": eligible,
                },
                cur,
            )

    def trials(self, phase: str | None = None) -> list[sqlite3.Row]:
        if phase is None:
            return list(self.conn.execute("SELECT * FROM trials ORDER BY seq"))
        return list(self.conn.execute("SELECT * FROM trials WHERE phase=? ORDER BY seq", (phase,)))

    def trial(self, trial_id: str) -> sqlite3.Row:
        row = self.conn.execute("SELECT * FROM trials WHERE trial_id=?", (trial_id,)).fetchone()
        if row is None:
            raise StateError(f"unknown trial {trial_id}")
        return row

    # ------------------------------------------------------------------ attempts
    def allocate_attempt(self, *, trial_id: str, repetition_index: int, retry_of: str | None, seed: int) -> str:
        with self.transaction() as cur:
            seq = int(cur.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM attempts").fetchone()[0])
            aid = f"A{seq:05d}"
            cur.execute(
                "INSERT INTO attempts(attempt_id, seq, trial_id, repetition_index, retry_of, status, consumed, seed, "
                "created_at) VALUES (?,?,?,?,?, 'pending', 0, ?, ?)",
                (aid, seq, trial_id, repetition_index, retry_of, seed, utcnow()),
            )
            self.event(
                "attempt_allocated",
                {"attempt_id": aid, "trial_id": trial_id, "repetition_index": repetition_index, "retry_of": retry_of},
                cur,
            )
        return aid

    def mark_running(self, attempt_id: str, *, budget_before: dict[str, Any]) -> None:
        """The budget charge point: an attempt is *consumed* when it is committed to launch."""
        with self.transaction() as cur:
            n = cur.execute(
                "UPDATE attempts SET status='running', consumed=1, session_id=?, started_at=?, budget_before_json=? "
                "WHERE attempt_id=? AND status='pending'",
                (self.session_id, utcnow(), canonical_json(budget_before), attempt_id),
            ).rowcount
            if n != 1:
                raise StateError(f"attempt {attempt_id} is not pending")
            self.event("attempt_running", {"attempt_id": attempt_id}, cur)

    def commit_terminal(
        self,
        attempt_id: str,
        *,
        status: str,
        duration_s: float | None,
        failure_class: str | None,
        failure_message: str | None,
        measurement_origin: str | None,
        outcome_path: str | None,
        outcome_sha256: str | None,
        requests_path: str | None,
        requests_sha256: str | None,
        metrics: dict[str, Any] | None,
        budget_after: dict[str, Any],
        quality_status: str | None = None,
    ) -> None:
        """Commit an attempt's terminal record exactly once.

        A later, *different* terminal record (e.g. a late success after a timeout
        was committed) is refused with :class:`TerminalConflictError`; re-committing
        an identical record is a no-op, so ingestion is idempotent.
        """
        conflict: str | None = None
        with self.transaction() as cur:
            row = cur.execute(
                "SELECT status, outcome_sha256 FROM attempts WHERE attempt_id=?", (attempt_id,)
            ).fetchone()
            if row is None:
                raise StateError(f"unknown attempt {attempt_id}")
            if row["status"] != "running":
                if row["status"] == status and row["outcome_sha256"] == outcome_sha256:
                    return
                conflict = row["status"]
            else:
                cur.execute(
                    "UPDATE attempts SET status=?, ended_at=?, duration_s=?, failure_class=?, failure_message=?, "
                    "measurement_origin=?, outcome_path=?, outcome_sha256=?, requests_path=?, requests_sha256=?, "
                    "metrics_json=?, budget_after_json=?, quality_status=? WHERE attempt_id=?",
                    (
                        status,
                        utcnow(),
                        duration_s,
                        failure_class,
                        failure_message,
                        measurement_origin,
                        outcome_path,
                        outcome_sha256,
                        requests_path,
                        requests_sha256,
                        None if metrics is None else canonical_json(metrics),
                        canonical_json(budget_after),
                        quality_status,
                        attempt_id,
                    ),
                )
                self.event(
                    "attempt_terminal",
                    {"attempt_id": attempt_id, "status": status, "failure_class": failure_class},
                    cur,
                )
        if conflict is not None:
            # Logged in its own committed transaction so the refusal itself is durable evidence.
            self.event(
                "late_result_rejected",
                {"attempt_id": attempt_id, "existing_status": conflict, "rejected_status": status},
            )
            raise TerminalConflictError(
                f"attempt {attempt_id} already ended as {conflict}; refusing late {status} result"
            )

    def cancel_pending(self, attempt_id: str, reason: str) -> None:
        with self.transaction() as cur:
            cur.execute(
                "UPDATE attempts SET status='cancelled', ended_at=?, failure_message=? "
                "WHERE attempt_id=? AND status='pending'",
                (utcnow(), reason, attempt_id),
            )
            self.event("attempt_cancelled_unlaunched", {"attempt_id": attempt_id, "reason": reason}, cur)

    def attempts(self, trial_id: str | None = None) -> list[sqlite3.Row]:
        if trial_id is None:
            return list(self.conn.execute("SELECT * FROM attempts ORDER BY seq"))
        return list(self.conn.execute("SELECT * FROM attempts WHERE trial_id=? ORDER BY seq", (trial_id,)))

    # ------------------------------------------------------------------ processes
    def register_process(self, info: dict[str, Any]) -> int:
        with self.transaction() as cur:
            cur.execute(
                "INSERT INTO processes(attempt_id, pid, start_ticks, purpose, command_sha256, status, registered_at, "
                "updated_at, detail_json) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    info.get("attempt_id"),
                    info["pid"],
                    info.get("start_ticks"),
                    info["purpose"],
                    info["command_sha256"],
                    info.get("status", "running"),
                    utcnow(),
                    utcnow(),
                    canonical_json(info.get("detail", {})),
                ),
            )
            return int(cur.lastrowid)  # type: ignore[arg-type]

    def update_process(self, proc_id: int, status: str, detail: dict[str, Any] | None = None) -> None:
        with self.transaction() as cur:
            if detail is None:
                cur.execute("UPDATE processes SET status=?, updated_at=? WHERE proc_id=?", (status, utcnow(), proc_id))
            else:
                cur.execute(
                    "UPDATE processes SET status=?, updated_at=?, detail_json=? WHERE proc_id=?",
                    (status, utcnow(), canonical_json(detail), proc_id),
                )

    def running_processes(self) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM processes WHERE status='running' ORDER BY proc_id"))

    # ------------------------------------------------------------------ accounting queries
    def consumed_attempts(self, phase: str | None = None) -> int:
        if phase is None:
            return int(self.conn.execute("SELECT COUNT(*) FROM attempts WHERE consumed=1").fetchone()[0])
        return int(
            self.conn.execute(
                "SELECT COUNT(*) FROM attempts a JOIN trials t ON a.trial_id=t.trial_id WHERE a.consumed=1 AND t.phase=?",
                (phase,),
            ).fetchone()[0]
        )

    def closed_sessions_active_seconds(self) -> float:
        row = self.conn.execute(
            "SELECT COALESCE(SUM(active_seconds), 0) FROM sessions WHERE ended_at IS NOT NULL"
        ).fetchone()
        return float(row[0])

    def sessions(self) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM sessions ORDER BY seq"))

    def events(self, kind: str | None = None) -> list[sqlite3.Row]:
        if kind is None:
            return list(self.conn.execute("SELECT * FROM events ORDER BY seq"))
        return list(self.conn.execute("SELECT * FROM events WHERE kind=? ORDER BY seq", (kind,)))

    def consecutive_failures(self) -> int:
        """Trailing run of consumed search attempts that failed to execute (interruptions excluded)."""
        rows = self.conn.execute(
            "SELECT a.status FROM attempts a JOIN trials t ON a.trial_id=t.trial_id "
            "WHERE a.consumed=1 AND t.phase='search' ORDER BY a.seq DESC"
        ).fetchall()
        n = 0
        for r in rows:
            if r["status"] == "failed":
                n += 1
            elif r["status"] == "interrupted":
                continue
            else:
                break
        return n

    # ------------------------------------------------------------------ manifest
    def write_manifest(self, manifest: dict[str, Any]) -> None:
        atomic_write_json(self.run_dir / MANIFEST_NAME, manifest)

    def read_manifest(self) -> dict[str, Any]:
        return read_json(self.run_dir / MANIFEST_NAME)
