"""Interruption and recovery with real process deaths (fault injection, SIGKILL, SIGINT)."""

from __future__ import annotations

import json
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import run_cli, write_config
from titan_inference.config import load_config
from titan_inference.study import Study
from titan_inference.verify import verify_study

pytestmark = pytest.mark.slow


def trial_sequence(run: Path) -> list[tuple]:
    with sqlite3.connect(run / "study.sqlite") as con:
        return con.execute(
            "SELECT phase, arm, proposal_source, candidate_id, status, feasibility, "
            "round(objective_value, 9) FROM trials ORDER BY seq"
        ).fetchall()


def consumed(run: Path) -> int:
    with sqlite3.connect(run / "study.sqlite") as con:
        return con.execute("SELECT COUNT(*) FROM attempts WHERE consumed=1").fetchone()[0]


@pytest.fixture
def reference(project) -> Path:
    r = run_cli(["optimize", "--config", "configs/demo.yaml", "--output", "runs/reference", "--no-report"], project)
    assert r.returncode == 0, r.stderr
    return project / "runs" / "reference"


@pytest.mark.parametrize(
    "point",
    [
        "after_trial_allocated:3",
        "after_attempt_allocated:5",
        "after_attempt_running:5",
        "after_artifacts_written:5",
        "after_attempt_committed:5",
        "after_trial_committed:3",
        "after_confirmation_arms_allocated:1",
    ],
)
def test_crash_and_resume_preserves_evidence_and_budget(project, reference, point):
    out = f"runs/crash-{point.split(':')[0]}"
    r = run_cli(
        ["optimize", "--config", "configs/demo.yaml", "--output", out, "--no-report"],
        project,
        {"TITAN_FAULT_INJECT": point},
    )
    assert r.returncode == 86, (r.stdout, r.stderr)  # abrupt death, no cleanup
    run = project / out
    spent_before = consumed(run)
    r2 = run_cli(["resume", "--run", out, "--json"], project)
    assert r2.returncode == 0, r2.stderr
    summary = json.loads(r2.stdout)["summary"]
    assert summary["status"] == "completed" and summary["sessions"] == 2
    assert consumed(run) >= spent_before  # resume never refunds consumed attempts
    assert consumed(run) <= 24
    res = verify_study(run)
    assert res["ok"], [c for c in res["checks"] if c["status"] != "pass"]
    with sqlite3.connect(run / "study.sqlite") as con:
        sessions = con.execute("SELECT end_reason FROM sessions ORDER BY seq").fetchall()
        statuses = [s for (s,) in con.execute("SELECT status FROM attempts")]
    assert sessions[0][0].startswith("abandoned (reconciled")
    if point.startswith(("after_attempt_running", "after_artifacts_written")):
        assert "interrupted" in statuses  # the in-flight attempt is never relabelled success
    if point.startswith("after_attempt_allocated"):
        assert "cancelled" in statuses  # allocated but never launched: not charged
    if point.startswith("after_confirmation_arms_allocated"):
        # the arms allocated before the crash are adopted, never duplicated
        assert [p for (p, *_rest) in trial_sequence(run)].count("confirmation") == 2
    if point.startswith(
        ("after_trial_committed", "after_attempt_committed", "after_trial_allocated", "after_confirmation_arms")
    ):
        # crash at a clean boundary: the resumed study is indistinguishable from the uninterrupted one
        assert trial_sequence(run) == trial_sequence(reference)


def wait_for_running_attempt(db: Path, timeout: float = 60) -> None:
    """Block until the study database shows an attempt in the ``running`` state."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        if db.exists():
            try:
                with sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=1) as con:
                    if con.execute("SELECT COUNT(*) FROM attempts WHERE status='running'").fetchone()[0]:
                        return
            except sqlite3.OperationalError:
                pass  # schema not created yet, or the writer holds the lock
        time.sleep(0.02)
    raise TimeoutError(f"no running attempt in {db}")


def slow_config(project, demo_doc, seconds: float = 0.25) -> str:
    demo_doc["backend"]["simulated_wall_seconds_per_attempt"] = seconds
    write_config(project / "configs" / "slow.yaml", demo_doc)
    return "configs/slow.yaml"


def wait_for(path: Path, timeout: float = 20) -> None:
    t0 = time.time()
    while not path.exists():
        if time.time() - t0 > timeout:
            raise TimeoutError(path)
        time.sleep(0.05)


def test_sigkill_resume_bounds_active_time_by_heartbeat(project, demo_doc):
    cfg = slow_config(project, demo_doc)
    p = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "titan_inference.cli",
            "optimize",
            "--config",
            cfg,
            "--output",
            "runs/kill",
            "--no-report",
        ],
        cwd=project,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    wait_for(project / "runs" / "kill" / "heartbeat.json")
    time.sleep(2.4)
    p.kill()
    p.wait()
    r = run_cli(["resume", "--run", "runs/kill", "--json"], project)
    assert r.returncode == 0, r.stderr
    run = project / "runs" / "kill"
    with sqlite3.connect(run / "study.sqlite") as con:
        first = con.execute("SELECT active_seconds, end_reason FROM sessions WHERE seq=1").fetchone()
        interrupted = con.execute("SELECT COUNT(*) FROM attempts WHERE status='interrupted'").fetchone()[0]
    assert 0.5 <= first[0] <= 3.5 and "heartbeat" in first[1]
    assert interrupted == 1
    assert verify_study(run)["ok"]


@pytest.mark.parametrize(
    "sig, reason, who",
    [
        (signal.SIGINT, "interrupted_by_user", "the user"),
        # kill, docker stop, CI timeouts and closed terminals take the same checkpointed path (audit F-06)
        (signal.SIGTERM, "interrupted_by_signal:SIGTERM", "SIGTERM"),
        (signal.SIGHUP, "interrupted_by_signal:SIGHUP", "SIGHUP"),
    ],
)
def test_interrupt_signals_checkpoint_and_exit_130(project, demo_doc, sig, reason, who):
    cfg = slow_config(project, demo_doc, seconds=1.0)
    p = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "titan_inference.cli",
            "optimize",
            "--config",
            cfg,
            "--output",
            "runs/int",
            "--no-report",
        ],
        cwd=project,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    # Signal only once an attempt is running (a fixed sleep failed on slow runs: audit m-6), and a
    # little later, so that the signal lands inside the 1-second simulated attempt rather than in
    # the millisecond between marking it running and starting its worker (that window is valid
    # too, but the attempt is then reconciled by `resume` instead of being recorded as interrupted).
    wait_for_running_attempt(project / "runs" / "int" / "study.sqlite")
    time.sleep(0.3)
    p.send_signal(sig)
    _, err = p.communicate(timeout=30)
    assert p.returncode == 130, err
    with sqlite3.connect(project / "runs" / "int" / "study.sqlite") as con:
        end_reason = con.execute("SELECT end_reason FROM sessions WHERE seq=1").fetchone()[0]
        n_int = con.execute(
            "SELECT COUNT(*) FROM attempts WHERE status='interrupted' AND failure_message=?", (f"interrupted by {who}",)
        ).fetchone()[0]
    assert end_reason == reason and n_int == 1
    r = run_cli(["resume", "--run", "runs/int"], project)
    assert r.returncode == 0, r.stderr
    assert verify_study(project / "runs" / "int")["ok"]


def test_concurrent_writer_rejected_while_study_runs(project, demo_doc):
    cfg = slow_config(project, demo_doc, seconds=0.3)
    p = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "titan_inference.cli",
            "optimize",
            "--config",
            cfg,
            "--output",
            "runs/busy",
            "--no-report",
        ],
        cwd=project,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_for(project / "runs" / "busy" / "heartbeat.json")
        r = run_cli(["resume", "--run", "runs/busy"], project)
        assert r.returncode == 7, r.stderr
    finally:
        p.wait(timeout=60)
    assert p.returncode == 0


def test_resume_takes_the_writer_lock_before_writing_anything(project, reference, monkeypatch):
    """A refused resume leaves the study untouched: the lock comes before the source-change record (F-10)."""
    from titan_inference import study as study_mod
    from titan_inference.errors import StudyLockedError
    from titan_inference.storage import StudyStore

    holder = StudyStore.open(reference)
    holder.acquire_writer_lock()  # another live writer
    try:
        monkeypatch.setattr(study_mod, "source_tree_hash", lambda: "0" * 64)  # would be recorded as a change
        with pytest.raises(StudyLockedError):
            study_mod.Study.resume(reference, command="test", accept_source_change=True)
    finally:
        holder.close()
    ro = StudyStore.open(reference, readonly=True)
    try:
        assert ro.get_meta("source_changes") is None
    finally:
        ro.close()


def test_resume_refuses_protocol_and_source_changes(project, reference):
    run = reference
    eff = run / "effective_config.json"
    original = eff.read_text()
    doc = json.loads(original)
    doc["budget"]["max_trial_attempts"] = 99
    eff.write_text(json.dumps(doc))
    assert run_cli(["resume", "--run", str(run)], project).returncode == 6
    eff.write_text(original)
    with sqlite3.connect(run / "study.sqlite") as con:
        prov = json.loads(con.execute("SELECT value FROM meta WHERE key='provenance'").fetchone()[0])
        prov["source_tree_sha256"] = "0" * 64
        con.execute(
            "UPDATE meta SET value=? WHERE key='provenance'", (json.dumps(prov, sort_keys=True, separators=(",", ":")),)
        )
    r = run_cli(["resume", "--run", str(run)], project)
    assert r.returncode == 6 and "source code changed" in r.stderr
    r = run_cli(["resume", "--run", str(run), "--accept-source-change"], project)
    assert r.returncode == 0, r.stderr
    with sqlite3.connect(run / "study.sqlite") as con:
        changes = json.loads(con.execute("SELECT value FROM meta WHERE key='source_changes'").fetchone()[0])
    assert changes and changes[0]["from"] == "0" * 64


def test_trial_timeout_and_late_result_rejection(project, demo_doc):
    demo_doc["backend"]["simulated_wall_seconds_per_attempt"] = 3.0
    demo_doc["timeouts"] = {"startup_seconds": 0.5, "request_seconds": 1.0, "trial_seconds": 1.0}
    demo_doc["budget"].update(
        {"max_trial_attempts": 4, "confirmation_attempts_reserved": 0, "max_consecutive_failures": 2}
    )
    demo_doc["optimizer"]["repeats_per_candidate"] = 1
    lc = load_config(document=demo_doc, output_directory="runs/timeout")
    study = Study.create(lc, command="test")
    try:
        summary = study.run()
        events = [e["kind"] for e in study.store.events()]
        atts = study.store.attempts()
    finally:
        study.close()
    assert summary["outcome"] == "no_feasible_configuration"
    assert summary["search_stop_reason"] == "consecutive_failure_limit"
    assert all(a["status"] == "failed" and a["failure_message"].startswith("trial timeout") for a in atts)
    assert events.count("late_result_rejected") == len(atts)
