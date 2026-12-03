"""Synthetic backend behaviour and state-store invariants."""

from __future__ import annotations

import random
import threading
import time
from pathlib import Path

import pytest

from titan_inference.backends.base import AttemptContext
from titan_inference.backends.synthetic import Scenario, SyntheticBackend, simulate
from titan_inference.config import load_config
from titan_inference.errors import StateError, StudyLockedError, TerminalConflictError
from titan_inference.metrics import aggregate_candidate
from titan_inference.records import validate_request_records
from titan_inference.storage import StudyStore
from titan_inference.workload import build_workload


def ctx_for(cfg, params, seed=1, retry=0, tmp: Path | None = None) -> AttemptContext:
    w = build_workload(cfg.workload)
    return AttemptContext(
        study_id="s",
        trial_id="T",
        attempt_id="A",
        phase="search",
        repetition_index=0,
        candidate_id="c",
        params=params,
        workload=w,
        seed=seed,
        timeouts=cfg.timeouts,
        measurement=cfg.measurement,
        attempt_dir=tmp or Path("."),
        cancel_event=threading.Event(),
        deadline_monotonic=time.monotonic() + 60,
        retry_index=retry,
    )


def test_simulation_is_seeded_and_records_are_valid(project, demo_doc):
    cfg = load_config(document=demo_doc).config
    be = SyntheticBackend(cfg.backend)
    a = be.evaluate(ctx_for(cfg, {"batch_cap": 12, "scheduler_window": 4}, seed=5))
    b = be.evaluate(ctx_for(cfg, {"batch_cap": 12, "scheduler_window": 4}, seed=5))
    c = be.evaluate(ctx_for(cfg, {"batch_cap": 12, "scheduler_window": 4}, seed=6))
    if a.execution_status == "succeeded" and c.execution_status == "succeeded":
        assert [r.to_dict() for r in a.requests] == [r.to_dict() for r in b.requests]
        assert [r.to_dict() for r in a.requests] != [r.to_dict() for r in c.requests]
        assert validate_request_records(a.requests) == []
    assert a.measurement_origin == "simulated"


def test_deterministic_failure_region_is_not_transient(project, demo_doc):
    cfg = load_config(document=demo_doc).config
    out = SyntheticBackend(cfg.backend).evaluate(ctx_for(cfg, {"batch_cap": 16, "scheduler_window": 1}))
    assert out.execution_status == "failed" and out.failure_class == "deterministic"


def test_transient_faults_can_clear_on_retry(project, demo_doc):
    demo_doc["backend"]["transient_startup_failure_rate"] = 0.5
    cfg = load_config(document=demo_doc).config
    be = SyntheticBackend(cfg.backend)
    outcomes = {
        r: be.evaluate(ctx_for(cfg, {"batch_cap": 12, "scheduler_window": 4}, seed=9, retry=r)).execution_status
        for r in range(6)
    }
    assert "failed" in outcomes.values() and "succeeded" in outcomes.values()


def test_surface_has_an_independently_known_feasible_optimum(project, demo_doc):
    """Exhaustive noise-free evaluation (an oracle independent of any optimizer)."""
    cfg = load_config(document=demo_doc).config
    w = build_workload(cfg.workload)
    feasible = []
    max_seq = max(r.prompt_tokens + r.max_output_tokens for r in w.requests)
    for c in cfg.space().enumerate():
        if c["batch_cap"] * max_seq > cfg.backend.kv_capacity_tokens:
            continue
        recs = simulate(
            w.requests,
            batch_cap=c["batch_cap"],
            scheduler_window=c["scheduler_window"],
            kv_capacity_tokens=cfg.backend.kv_capacity_tokens,
            request_timeout_s=15,
            rng=random.Random(0),
            noise_sigma=0.0,
            request_error_rate=0.0,
            scenario=Scenario(),
        )
        agg = aggregate_candidate([recs], cfg.request_slos, cfg.constraints, executed_all=True, required_repetitions=1)
        if agg["feasibility"] == "feasible":
            feasible.append((agg["pooled"]["request_goodput"], c))
    assert feasible, "the demo surface must contain a feasible configuration"
    assert {"batch_cap": 4, "scheduler_window": 1} not in [c for _, c in feasible]  # the default is infeasible


def make_store(tmp_path: Path) -> StudyStore:
    store = StudyStore.create(tmp_path / "run", {"study_id": "x"})
    store.acquire_writer_lock()
    store.start_session("test")
    return store


def test_terminal_record_is_written_once_and_late_results_are_refused(tmp_path):
    store = make_store(tmp_path)
    tid = store.allocate_trial(
        phase="search", arm=None, candidate_id="c", params={}, proposal_source="t", proposal_meta={}
    )
    aid = store.allocate_attempt(trial_id=tid, repetition_index=0, retry_of=None, seed=1)
    store.mark_running(aid, budget_before={"consumed_total": 0})
    kw = dict(
        duration_s=1.0,
        failure_class="unknown",
        failure_message="trial timeout",
        measurement_origin="simulated",
        outcome_path=None,
        outcome_sha256="abc",
        requests_path=None,
        requests_sha256=None,
        metrics=None,
        budget_after={},
    )
    store.commit_terminal(aid, status="failed", **kw)
    store.commit_terminal(aid, status="failed", **kw)  # identical re-commit: idempotent no-op
    with pytest.raises(TerminalConflictError):
        store.commit_terminal(aid, status="succeeded", **{**kw, "outcome_sha256": "late"})
    assert [e["kind"] for e in store.events("late_result_rejected")] == ["late_result_rejected"]
    assert store.attempts()[0]["status"] == "failed"
    with pytest.raises(StateError):
        store.mark_running(aid, budget_before={})  # cannot relaunch a terminal attempt
    store.end_session("done")
    store.close()


def test_second_writer_is_rejected(tmp_path):
    store = make_store(tmp_path)
    other = StudyStore.open(tmp_path / "run")
    with pytest.raises(StudyLockedError):
        other.acquire_writer_lock()
    other.close()
    store.end_session("done")
    store.close()
    again = StudyStore.open(tmp_path / "run")
    again.acquire_writer_lock()  # released when the owner closes
    again.close()
