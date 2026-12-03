"""The study engine: create, run, interrupt, resume and confirm a budgeted configuration search.

State machine (persisted in ``meta.study_status``)::

    created -> searching -> confirming -> completed
                    \\-> completed (benchmark mode, no confirmation)

Phase rules
-----------
* Search: baseline (if configured) first, then the optimizer's proposals.
  Each candidate is a *trial* with ``repeats_per_candidate`` repetitions; each
  launch (including retries) is an *attempt* with its own identity.
* Retries: only ``transient`` failures (and interruptions) are retried, at
  most ``max_retries_per_repetition`` times; every retry is a new consumed
  attempt. ``deterministic`` and ``unknown`` failures end the trial.
* Incumbent: the best *eligible* feasible search trial — complete, measured
  with the backend's declared evaluation origin, never predicted.
* Confirmation: fresh workload sample (independent seed, same distribution),
  baseline and incumbent measured in interleaved order. A selection that was
  not confirmed is reported as provisional.

Fault injection (tests only): ``TITAN_FAULT_INJECT=<point>[:<occurrence>]``
makes the process exit abruptly (``os._exit``) at a named point, exercising
crash recovery without mocks. Points: ``after_trial_allocated``,
``after_attempt_allocated``, ``after_attempt_running``,
``after_artifacts_written``, ``after_attempt_committed``,
``after_trial_committed``.
"""

from __future__ import annotations

import json
import os
import random
import secrets
import threading
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .backends import create_backend
from .backends.base import AttemptContext, Backend
from .budgets import BudgetSnapshot, search_stop_reason, time_allows_launch
from .canonical import (
    atomic_write_json,
    canonical_hash,
    derive_seed,
    read_json,
    read_jsonl,
    sha256_file,
    write_jsonl,
)
from .config import LoadedConfig, StudyConfig, allowed_roots, parse_config, protocol_hash, resolve_authorized_path
from .confirmation import confirmation_arms, confirmation_verdict
from .errors import (
    BackendError,
    CapabilityError,
    MetricError,
    OutputExistsError,
    ResumeIncompatibleError,
    StateError,
    TerminalConflictError,
    interruption_label,
)
from .hostlock import host_lock
from .metrics import aggregate_candidate, cohort_metrics, constraint_vector
from .optimizers import Observation, Proposal, SuggestContext, create_optimizer, shared_initial_design
from .procs import terminate_recorded
from .provenance import collect as collect_provenance
from .provenance import source_tree_hash
from .records import AttemptOutcome, RequestRecord
from .searchspace import candidate_id
from .storage import HEARTBEAT_NAME, StudyStore, utcnow
from .workload import Workload, build_workload

EFFECTIVE_CONFIG = "effective_config.json"
WORKLOAD_DIR = "workloads"
ATTEMPT_DIR = "attempts"
FAULT_ENV = "TITAN_FAULT_INJECT"
# How long an interrupted session waits for the backend to stop the server it owns (see _evaluate).
_INTERRUPT_STOP_WAIT_S = 40.0


class StudyInterrupted(Exception):
    """Raised after a user interrupt has been checkpointed (the CLI exits with code 130)."""


class _Faults:
    def __init__(self) -> None:
        spec = os.environ.get(FAULT_ENV, "")
        self.point, _, occ = spec.partition(":")
        self.occurrence = int(occ) if occ else 1
        self.seen = 0

    def hit(self, point: str) -> None:
        if not self.point or point != self.point:
            return
        self.seen += 1
        if self.seen == self.occurrence:
            os._exit(86)  # abrupt: no finally blocks, no session end record


@dataclass
class StudyPaths:
    run_dir: Path

    @property
    def effective_config(self) -> Path:
        return self.run_dir / EFFECTIVE_CONFIG

    def workload(self, purpose: str) -> Path:
        return self.run_dir / WORKLOAD_DIR / f"{purpose}.json"

    def attempt_dir(self, attempt_id: str) -> Path:
        return self.run_dir / ATTEMPT_DIR / attempt_id


def _compact_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _workload_from_document(doc: dict[str, Any]) -> Workload:
    from .workload import PlannedRequest

    return Workload(
        spec_id=doc["spec_id"],
        purpose=doc["purpose"],
        seed=doc["seed"],
        origin=doc["origin"],
        arrival_process=doc["arrival"]["process"],
        rate_per_s=doc["arrival"]["rate_per_s"],
        concurrency=doc["arrival"]["concurrency"],
        force_output_length=doc["force_output_length"],
        streaming=doc["streaming"],
        requests=tuple(PlannedRequest(**r) for r in doc["requests"]),
        warmup=tuple(PlannedRequest(**r) for r in doc["warmup"]),
    )


class Study:
    """A study bound to its directory. Use :meth:`create` or :meth:`resume`, then :meth:`run`."""

    def __init__(self, store: StudyStore, effective: dict[str, Any], *, command: str, backend: Backend | None = None):
        self.store = store
        self.paths = StudyPaths(store.run_dir)
        self.effective = effective
        self.cfg: StudyConfig = parse_config(effective)
        self.space = self.cfg.space()
        self.command = command
        self.study_id: str = store.get_meta("study_id")
        self.mode: str = store.get_meta("mode", "optimize")
        self.backend = backend or create_backend(self.cfg, store.run_dir)
        self.optimizer = create_optimizer(self.cfg, run_dir=store.run_dir) if self.mode == "optimize" else None
        self.workloads = {
            p: _workload_from_document(read_json(self.paths.workload(p))) for p in ("search", "confirmation")
        }
        base = self.cfg.baseline
        exclude = {candidate_id(base.params)} if base is not None else set()
        n_init = self.cfg.optimizer.n_initial if self.cfg.optimizer.initial_design == "shared" else 0
        self.initial_design = shared_initial_design(self.space, self.cfg.optimizer.seed, n_init, exclude)
        self.faults = _Faults()
        self.origin = self.backend.capabilities().measurement_origin

    # ------------------------------------------------------------------ creation / resumption
    @classmethod
    def create(cls, loaded: LoadedConfig, *, command: str, mode: str = "optimize") -> Study:
        cfg = loaded.config
        if mode == "benchmark" and cfg.baseline is None:
            raise StateError("benchmark mode measures the configured baseline; add a baseline section")
        run_dir = resolve_authorized_path(cfg.artifacts.output_directory, roots=allowed_roots())
        if run_dir.exists() and any(run_dir.iterdir()):
            raise OutputExistsError(
                f"output directory {run_dir} already exists and is not empty; TITAN never overwrites a study",
                details=["choose a new --output path, or use `titan resume --run` to continue that study"],
            )
        backend = create_backend(cfg, run_dir)
        preflight_notes = backend.preflight()  # fail early, before creating any state
        optimizer = create_optimizer(cfg) if mode == "optimize" else None
        run_dir.mkdir(parents=True, exist_ok=True)
        paths = StudyPaths(run_dir)
        study_id = f"{cfg.study.name}-{_compact_utc()}-{secrets.token_hex(3)}"
        atomic_write_json(paths.effective_config, loaded.effective)
        workloads = {}
        for purpose in ("search", "confirmation"):
            w = build_workload(cfg.workload, purpose=purpose)
            atomic_write_json(paths.workload(purpose), w.to_document())
            workloads[purpose] = {"checksum": w.checksum, "file_sha256": sha256_file(paths.workload(purpose))}
        provenance = collect_provenance()
        meta = {
            "study_id": study_id,
            "mode": mode,
            "created_at": utcnow(),
            "titan_version": provenance["titan_version"],
            "protocol_hash": loaded.protocol_hash,
            "config_hash": loaded.config_hash,
            "config_source": {
                "path": loaded.source_path,
                "sha256": loaded.source_sha256,
                "overrides": loaded.overrides,
            },
            "workloads": workloads,
            "provenance": provenance,
            "backend_capabilities": backend.capabilities().to_dict(),
            "backend_preflight": preflight_notes,
            "optimizer": optimizer.describe() if optimizer else {"name": "none (benchmark mode)"},
            "study_status": "created",
            "config_warnings": loaded.warnings,
        }
        store = StudyStore.create(run_dir, meta)
        store.write_manifest(
            {
                "kind": "titan-study",
                "state_schema_version": 1,
                "study_id": study_id,
                "created_at": meta["created_at"],
                "effective_config": {"file": EFFECTIVE_CONFIG, "sha256": sha256_file(paths.effective_config)},
                "workloads": {p: {"file": f"{WORKLOAD_DIR}/{p}.json", **v} for p, v in workloads.items()},
                "protocol_hash": loaded.protocol_hash,
                "measurement_origin": backend.capabilities().measurement_origin,
                "note": "the SQLite database is the authoritative record; this manifest identifies static inputs",
            }
        )
        store.event("study_created", {"study_id": study_id, "mode": mode, "command": command})
        return cls(store, loaded.effective, command=command, backend=backend)

    @classmethod
    def resume(cls, run_dir: str | os.PathLike[str], *, command: str, accept_source_change: bool = False) -> Study:
        run_dir = Path(run_dir)
        store = StudyStore.open(run_dir)
        try:
            # Exclusive before any write (source-change record, sessions): a concurrent writer is refused
            # here, not after this process has already changed the study.
            store.acquire_writer_lock()
            paths = StudyPaths(run_dir)
            if not paths.effective_config.is_file():
                raise ResumeIncompatibleError(f"{paths.effective_config} is missing")
            effective = read_json(paths.effective_config)
            if canonical_hash(effective) != store.get_meta("config_hash"):
                raise ResumeIncompatibleError("effective_config.json no longer matches the recorded configuration hash")
            if protocol_hash(effective) != store.get_meta("protocol_hash"):
                raise ResumeIncompatibleError("the study protocol changed since creation; resume refused")
            try:
                parse_config(effective)
            except Exception as exc:  # noqa: BLE001 - reported verbatim
                raise ResumeIncompatibleError(
                    f"recorded configuration is not valid for this TITAN release: {exc}"
                ) from exc
            for purpose, rec in (store.get_meta("workloads") or {}).items():
                p = paths.workload(purpose)
                if not p.is_file() or sha256_file(p) != rec["file_sha256"]:
                    raise ResumeIncompatibleError(f"workload file {p.name} is missing or was modified")
            recorded_src = (store.get_meta("provenance") or {}).get("source_tree_sha256")
            current_src = source_tree_hash()
            if recorded_src != current_src:
                if not accept_source_change:
                    raise ResumeIncompatibleError(
                        "TITAN's source code changed since this study was created; resuming could mix "
                        "measurement semantics",
                        details=[
                            f"recorded source tree: {recorded_src}",
                            f"current source tree:  {current_src}",
                            "re-run with --accept-source-change to continue anyway (recorded in the study)",
                        ],
                    )
                store.set_meta(
                    "source_changes",
                    (store.get_meta("source_changes") or [])
                    + [{"from": recorded_src, "to": current_src, "at": utcnow()}],
                )
            study = cls(store, effective, command=command)
            if store.get_meta("study_status") != "completed":
                # the engine, model and tools must still be the ones the study was created with
                recorded_pre = store.get_meta("backend_preflight") or []
                current_pre = study.backend.preflight()
                if current_pre != recorded_pre:
                    raise ResumeIncompatibleError(
                        "the backend's preflight evidence changed since this study was created (engine binary, "
                        "model file or tool versions); resuming would mix measurement conditions",
                        details=[f"recorded: {n}" for n in recorded_pre if n not in current_pre]
                        + [f"current:  {n}" for n in current_pre if n not in recorded_pre],
                    )
        except BaseException:
            store.close()
            raise
        return study

    # ------------------------------------------------------------------ budget helpers
    def budget(self) -> BudgetSnapshot:
        b = self.cfg.budget
        return BudgetSnapshot(
            max_trial_attempts=b.max_trial_attempts,
            confirmation_reserved=b.confirmation_attempts_reserved if self.mode == "optimize" else 0,
            consumed_total=self.store.consumed_attempts(),
            consumed_search=self.store.consumed_attempts("search"),
            consumed_confirmation=self.store.consumed_attempts("confirmation"),
            max_active_seconds=b.max_active_study_seconds,
            active_seconds_used=self.store.closed_sessions_active_seconds() + self.store.session_elapsed(),
            max_consecutive_failures=b.max_consecutive_failures,
            consecutive_failures=self.store.consecutive_failures(),
        )

    def _worst_attempt_seconds(self) -> float | None:
        rows = [a["duration_s"] for a in self.store.attempts() if a["duration_s"] is not None]
        return max(rows) if rows else None

    # ------------------------------------------------------------------ run
    def run(self) -> dict[str, Any]:
        self.store.acquire_writer_lock()
        self._reconcile_sessions()
        self.store.start_session(self.command)
        end_reason = "error"
        try:
            self._reconcile_attempts_and_processes()
            if self.store.get_meta("backend_prepared") is None:
                t0 = time.monotonic()
                try:
                    # preparation may start a server (quality reference): it takes the same host lock as attempts
                    with host_lock(exclusive=self.backend.exclusive_host, timeout_s=self.cfg.timeouts.startup_seconds):
                        info = self.backend.prepare(
                            self.store.run_dir,
                            lambda kind, payload: self.store.event(kind, payload),
                            register_process=self.store.register_process,
                            update_process=self._update_process,
                        )
                except BackendError as exc:
                    # Fatal before any budget is spent: a declared check (e.g. the quality reference) cannot
                    # run, and silently continuing would select configurations without it. Nothing is marked
                    # prepared, so `titan resume` retries the preparation once the cause is fixed.
                    info = {"error": exc.render()[:1000], "failure_class": exc.failure_class}
                    self.store.event("backend_prepare_failed", info)
                    raise CapabilityError(
                        "backend preparation failed before any attempt was charged",
                        details=[
                            exc.render()[:500],
                            "fix the server or model and run `titan resume` (preparation is retried)",
                            "or set backend.quality_check.enabled: false in a new study to run without the "
                            "quality check (attempts are then recorded as quality not assessed)",
                        ],
                    ) from exc
                self.store.set_meta("backend_prepared", {"info": info, "seconds": round(time.monotonic() - t0, 3)})
                self.store.event("backend_prepared", {"info": info})
            status = self.store.get_meta("study_status")
            if status == "completed":
                end_reason = "nothing_to_do"
                return self.summary()
            if status in ("created", "searching"):
                self.store.set_meta("study_status", "searching")
                self._search()
                self.store.set_meta("study_status", "confirming" if self.mode == "optimize" else "finalizing")
            if self.mode == "optimize" and self.store.get_meta("study_status") == "confirming":
                self._confirm()
            self._finalize()
            end_reason = "completed"
            return self.summary()
        except KeyboardInterrupt as exc:
            who = interruption_label(exc)
            end_reason = "interrupted_by_user" if who == "the user" else f"interrupted_by_signal:{who}"
            raise StudyInterrupted("interrupted; state checkpointed — continue with `titan resume`") from None
        except BaseException as exc:
            end_reason = f"error: {type(exc).__name__}"
            raise
        finally:
            self.store.end_session(end_reason)
            self.backend.close()

    def close(self) -> None:
        self.store.close()

    # ------------------------------------------------------------------ reconciliation
    def _reconcile_sessions(self) -> None:
        hb_path = self.store.run_dir / HEARTBEAT_NAME
        hb = read_json(hb_path) if hb_path.is_file() else {}
        for s in self.store.sessions():
            if s["ended_at"] is not None:
                continue
            active = float(hb.get("active_seconds", 0.0)) if hb.get("session_id") == s["session_id"] else 0.0
            note = (
                "bounded by last heartbeat" if hb.get("session_id") == s["session_id"] else "no heartbeat: 0 s counted"
            )
            with self.store.transaction() as cur:
                cur.execute(
                    "UPDATE sessions SET ended_at=?, active_seconds=?, end_reason=? WHERE session_id=?",
                    (utcnow(), active, f"abandoned (reconciled: {note})", s["session_id"]),
                )
                self.store.event(
                    "session_reconciled", {"session_id": s["session_id"], "active_seconds": active, "note": note}, cur
                )

    def _reconcile_attempts_and_processes(self) -> None:
        for a in self.store.attempts():
            if a["status"] == "running":
                with self.store.transaction() as cur:
                    cur.execute(
                        "UPDATE attempts SET status='interrupted', ended_at=?, failure_class='transient', "
                        "failure_message=? WHERE attempt_id=? AND status='running'",
                        (
                            utcnow(),
                            "session ended before a terminal record was committed; outcome unknown",
                            a["attempt_id"],
                        ),
                    )
                    partial = self.paths.attempt_dir(a["attempt_id"])
                    files = sorted(p.name for p in partial.iterdir()) if partial.is_dir() else []
                    self.store.event(
                        "attempt_reconciled_interrupted",
                        {"attempt_id": a["attempt_id"], "partial_artifacts": files},
                        cur,
                    )
            elif a["status"] == "pending":
                self.store.cancel_pending(a["attempt_id"], "allocated but never launched (reconciled on resume)")
        for p in self.store.running_processes():
            result = terminate_recorded(int(p["pid"]), p["start_ticks"])
            self.store.update_process(int(p["proc_id"]), f"reconciled:{result}")
            self.store.event("process_reconciled", {"pid": p["pid"], "purpose": p["purpose"], "result": result})

    # ------------------------------------------------------------------ search
    def _observations(self) -> list[Observation]:
        out = []
        for t in self.store.trials("search"):
            agg = None if t["aggregate_json"] is None else json.loads(t["aggregate_json"])
            executed = t["status"] == "complete" and t["objective_value"] is not None
            vec = tuple(constraint_vector(agg)) if (agg and executed) else tuple()
            # execution entry: satisfied only when the trial measured the declared protocol
            execution = (-1.0 if t["feasibility"] != "unknown" else 1.0) if executed else 1e6
            out.append(
                Observation(
                    trial_id=t["trial_id"],
                    params=json.loads(t["params_json"]),
                    candidate_id=t["candidate_id"],
                    proposal_source=t["proposal_source"],
                    status=t["status"],
                    feasibility=t["feasibility"],
                    objective=t["objective_value"],
                    violations=vec + (execution,),
                    eligible=bool(t["eligible"]),
                )
            )
        return out

    def _next_proposal(self) -> Proposal | None:
        trials = self.store.trials("search")
        visited = {t["candidate_id"] for t in trials}
        base = self.cfg.baseline
        if base is not None and candidate_id(base.params) not in visited:
            return Proposal(dict(base.params), "baseline", {"label": base.label, "rationale": base.rationale})
        if self.mode == "benchmark" or self.optimizer is None:
            return None
        ctx = SuggestContext(
            space=self.space,
            seed=self.cfg.optimizer.seed,
            history=self._observations(),
            visited=visited,
            n_suggested=sum(1 for t in trials if t["proposal_source"] != "baseline"),
            direction=self.cfg.study.direction,
            initial_design=self.initial_design,
            target_descriptor=read_json(self.paths.workload("search"))["descriptor"],
        )
        t0 = time.monotonic()
        proposal = self.optimizer.suggest(ctx)
        if proposal is not None:
            proposal.meta["suggest_seconds"] = round(time.monotonic() - t0, 6)
        return proposal

    def _search(self) -> None:
        reps = self.cfg.optimizer.repeats_per_candidate
        while True:
            open_trials = [t for t in self.store.trials("search") if t["status"] == "running"]
            if open_trials:
                trial = open_trials[0]
            else:
                snap = self.budget()
                reason = search_stop_reason(
                    snap,
                    attempts_needed=reps,
                    worst_attempt_seconds=self._worst_attempt_seconds(),
                    trial_seconds=self.cfg.timeouts.trial_seconds,
                )
                if reason:
                    self._stop_search(reason)
                    return
                proposal = self._next_proposal()
                if proposal is None:
                    self._stop_search("benchmark_complete" if self.mode == "benchmark" else "search_space_exhausted")
                    return
                problems = self.space.validate_candidate(proposal.params) + self.backend.validate_candidate(
                    proposal.params
                )
                if problems:
                    raise StateError(f"optimizer proposed an illegal candidate: {problems}")
                tid = self.store.allocate_trial(
                    phase="search",
                    arm=None,
                    candidate_id=proposal.candidate_id,
                    params=proposal.params,
                    proposal_source=proposal.source,
                    proposal_meta=proposal.meta,
                )
                self.faults.hit("after_trial_allocated")
                trial = self.store.trial(tid)
            result = "done"
            for rep in range(reps):
                result = self._ensure_repetition(trial, rep, "search", self.workloads["search"])
                if result != "done":
                    break
            self._finish_trial(trial, reps, result)
            self.faults.hit("after_trial_committed")
            if result == "budget":
                self._stop_search("attempt_or_time_budget_exhausted_mid_trial")
                return

    def _stop_search(self, reason: str) -> None:
        self.store.set_meta("search_stop_reason", reason)
        self.store.event("search_stopped", {"reason": reason, "budget": self.budget().to_dict()})

    # ------------------------------------------------------------------ attempts
    def _attempt_seed(self, trial: Any, rep: int, workload: Workload) -> int:
        return derive_seed(self.cfg.study.seed, trial["phase"], trial["candidate_id"], rep, workload.checksum)

    def _ensure_repetition(self, trial: Any, rep: int, phase: str, workload: Workload) -> str:
        """Run attempts until repetition ``rep`` succeeds. Returns 'done', 'failed' or 'budget'."""
        max_retries = self.cfg.budget.max_retries_per_repetition
        while True:
            atts = [a for a in self.store.attempts(trial["trial_id"]) if a["repetition_index"] == rep]
            if any(a["status"] == "succeeded" for a in atts):
                return "done"
            spent = [a for a in atts if a["status"] in ("failed", "interrupted")]
            if spent:
                last = spent[-1]
                if last["status"] == "failed" and last["failure_class"] != "transient":
                    return "failed"
                if len(spent) > max_retries:
                    return "failed"
            snap = self.budget()
            worst = self._worst_attempt_seconds()
            tsec = self.cfg.timeouts.trial_seconds
            if phase == "search":
                ok = snap.search_remaining >= 1 and time_allows_launch(
                    snap,
                    worst_attempt_seconds=worst,
                    confirmation_attempts_still_reserved=snap.confirmation_reserved,
                    trial_seconds=tsec,
                )
            else:
                ok = snap.total_remaining >= 1 and time_allows_launch(
                    snap, worst_attempt_seconds=worst, confirmation_attempts_still_reserved=0, trial_seconds=tsec
                )
            if not ok:
                return "budget"
            aid = self.store.allocate_attempt(
                trial_id=trial["trial_id"],
                repetition_index=rep,
                retry_of=spent[-1]["attempt_id"] if spent else None,
                seed=self._attempt_seed(trial, rep, workload),
            )
            self.faults.hit("after_attempt_allocated")
            self._execute_attempt(aid, trial, rep, phase, workload, retry_index=len(spent))

    def _update_process(self, proc_id: Any, status: str, detail: Any = None) -> None:
        self.store.update_process(proc_id, status, detail)

    def _evaluate(self, ctx: AttemptContext) -> tuple[AttemptOutcome, threading.Thread | None, dict[str, Any]]:
        box: dict[str, Any] = {}
        # Completion is signalled through an Event, never observed with Thread.join: on CPython < 3.13 a
        # join interrupted by a signal (Ctrl-C, SIGTERM) marks the still-running thread as stopped, so a
        # second join returns at once and TITAN would exit before the backend has stopped its server.
        done = threading.Event()

        def target() -> None:
            try:
                with host_lock(exclusive=self.backend.exclusive_host, timeout_s=self.cfg.timeouts.startup_seconds) as w:
                    box["outcome"] = self.backend.evaluate(ctx)
                box["outcome"].environment["host_lock_wait_s"] = round(w, 3)
            except BackendError as exc:
                box["outcome"] = AttemptOutcome(
                    execution_status="failed",
                    measurement_origin=self.origin,
                    failure_class=exc.failure_class,
                    failure_message=exc.render(),
                )
            except Exception as exc:  # noqa: BLE001 - a backend bug must become a recorded failure
                box["traceback"] = traceback.format_exc()
                box["outcome"] = AttemptOutcome(
                    execution_status="failed",
                    measurement_origin=self.origin,
                    failure_class="unknown",
                    failure_message=f"{type(exc).__name__}: {exc}",
                )
            finally:
                done.set()

        th = threading.Thread(target=target, name=f"titan-attempt-{ctx.attempt_id}", daemon=True)
        th.start()
        try:
            finished = done.wait(timeout=max(0.0, ctx.deadline_monotonic - time.monotonic()))
            if not finished:
                ctx.cancel_event.set()
                done.wait(timeout=10.0)
        except KeyboardInterrupt:
            # Give the backend a bounded chance to stop the processes it owns before we exit. The bound
            # covers a server stop (15 s SIGTERM grace, then SIGKILL and reaping); in-flight requests
            # are abandoned on cancellation, not drained. Whatever still runs is stopped by `resume`.
            ctx.cancel_event.set()
            done.wait(timeout=_INTERRUPT_STOP_WAIT_S)
            raise
        if not finished:
            msg = f"trial timeout: attempt exceeded timeouts.trial_seconds={self.cfg.timeouts.trial_seconds}"
            timeout_outcome = AttemptOutcome(
                execution_status="failed", measurement_origin=self.origin, failure_class="unknown", failure_message=msg
            )
            return timeout_outcome, th, box
        return box["outcome"], None, box

    def _execute_attempt(
        self, attempt_id: str, trial: Any, rep: int, phase: str, workload: Workload, retry_index: int = 0
    ) -> None:
        self.store.mark_running(attempt_id, budget_before=self.budget().to_dict())
        self.faults.hit("after_attempt_running")
        adir = self.paths.attempt_dir(attempt_id)
        adir.mkdir(parents=True, exist_ok=True)
        params = json.loads(trial["params_json"])
        ctx = AttemptContext(
            study_id=self.study_id,
            trial_id=trial["trial_id"],
            attempt_id=attempt_id,
            phase=phase,
            repetition_index=rep,
            candidate_id=trial["candidate_id"],
            params=params,
            workload=workload,
            seed=self._attempt_seed(trial, rep, workload),
            timeouts=self.cfg.timeouts,
            measurement=self.cfg.measurement,
            attempt_dir=adir,
            cancel_event=threading.Event(),
            deadline_monotonic=time.monotonic() + self.cfg.timeouts.trial_seconds,
            retry_index=retry_index,
            register_process=lambda info: self.store.register_process(info),
            update_process=self._update_process,
            log_event=lambda kind, payload: self.store.event(kind, {"attempt_id": attempt_id, **payload}),
        )
        t0 = time.monotonic()
        interrupted: KeyboardInterrupt | None = None
        late_thread = None
        box: dict[str, Any] = {}
        try:
            outcome, late_thread, box = self._evaluate(ctx)
        except KeyboardInterrupt as exc:
            ctx.cancel_event.set()
            interrupted = exc
            outcome = AttemptOutcome(
                execution_status="cancelled",
                measurement_origin=self.origin,
                failure_class="transient",
                failure_message=f"interrupted by {interruption_label(exc)}",
            )
        duration = time.monotonic() - t0
        if "traceback" in box:
            (adir / "backend_traceback.txt").write_text(box["traceback"], encoding="utf-8")

        metrics = None
        status = {"succeeded": "succeeded", "failed": "failed", "cancelled": "interrupted"}[outcome.execution_status]
        if status == "succeeded":
            try:
                metrics = cohort_metrics(
                    outcome.requests, self.cfg.request_slos, max_client_lag_ms=self.cfg.measurement.max_client_lag_ms
                )
            except MetricError as exc:
                status = "failed"
                outcome.failure_class = "deterministic"
                outcome.failure_message = f"backend returned records that cannot support metrics: {exc.render()}"
        req_rel = req_sha = None
        if outcome.requests:
            name = "requests.jsonl.gz" if self.cfg.artifacts.compress_request_records else "requests.jsonl"
            write_jsonl(
                adir / name,
                (r.to_dict() for r in outcome.requests),
                compress=self.cfg.artifacts.compress_request_records,
            )
            req_rel = f"{ATTEMPT_DIR}/{attempt_id}/{name}"
            req_sha = sha256_file(adir / name)
        artifacts = []
        for name, path in sorted(outcome.raw_files.items()):
            p = Path(path)
            if p.is_file():
                rel = p.resolve().relative_to(self.store.run_dir.resolve()).as_posix()
                artifacts.append({"name": name, "path": rel, "sha256": sha256_file(p), "bytes": p.stat().st_size})
        doc = {
            "attempt_id": attempt_id,
            "trial_id": trial["trial_id"],
            "phase": phase,
            "repetition_index": rep,
            "candidate_id": trial["candidate_id"],
            "params": params,
            "workload_checksum": workload.checksum,
            "execution_status": status,
            "duration_s": round(duration, 6),
            "outcome": outcome.summary_dict(),
            "metrics": metrics,
            "requests": {"path": req_rel, "sha256": req_sha, "count": len(outcome.requests)},
            "raw_artifacts": artifacts,
            "written_at": utcnow(),
        }
        atomic_write_json(adir / "outcome.json", doc)
        self.faults.hit("after_artifacts_written")
        self.store.commit_terminal(
            attempt_id,
            status=status,
            duration_s=duration,
            failure_class=outcome.failure_class,
            failure_message=outcome.failure_message,
            measurement_origin=outcome.measurement_origin,
            outcome_path=f"{ATTEMPT_DIR}/{attempt_id}/outcome.json",
            outcome_sha256=sha256_file(adir / "outcome.json"),
            requests_path=req_rel,
            requests_sha256=req_sha,
            metrics=metrics,
            budget_after=self.budget().to_dict(),
            quality_status=(outcome.quality or {}).get("status") if status == "succeeded" else None,
        )
        self.faults.hit("after_attempt_committed")
        if late_thread is not None:
            self._ingest_late_result(attempt_id, late_thread, box)
        if interrupted is not None:
            raise interrupted

    def _ingest_late_result(self, attempt_id: str, thread: threading.Thread, box: dict[str, Any]) -> None:
        """A backend that finishes after its attempt was terminated must not overwrite the record."""
        thread.join(timeout=0.5)
        late = box.get("outcome")
        if late is None:
            self.store.event("late_worker_still_running", {"attempt_id": attempt_id})
            return
        status = {"succeeded": "succeeded", "failed": "failed", "cancelled": "interrupted"}[late.execution_status]
        try:
            self.store.commit_terminal(
                attempt_id,
                status=status,
                duration_s=None,
                failure_class=late.failure_class,
                failure_message=late.failure_message,
                measurement_origin=late.measurement_origin,
                outcome_path=None,
                outcome_sha256=None,
                requests_path=None,
                requests_sha256=None,
                metrics=None,
                budget_after=self.budget().to_dict(),
            )
        except TerminalConflictError:
            pass  # refused and recorded as a late_result_rejected event by the store

    # ------------------------------------------------------------------ trial aggregation
    def _load_records(self, attempt: Any) -> list[RequestRecord]:
        rel = attempt["requests_path"]
        if rel is None:
            return []
        p = self.store.run_dir / rel
        if sha256_file(p) != attempt["requests_sha256"]:
            raise StateError(f"request records of {attempt['attempt_id']} do not match their recorded checksum")
        return [RequestRecord.from_dict(d) for d in read_jsonl(p)]

    def _finish_trial(self, trial: Any, reps: int, result: str) -> None:
        tid = trial["trial_id"]
        atts = self.store.attempts(tid)
        succeeded = {}
        for a in atts:
            if a["status"] == "succeeded":
                succeeded[a["repetition_index"]] = a
        executed_all = all(r in succeeded for r in range(reps))
        aggregate = None
        feasibility = None
        objective = None
        origins = {a["measurement_origin"] for a in atts if a["status"] == "succeeded"}
        if succeeded:
            recs = [self._load_records(succeeded[r]) for r in sorted(succeeded)]
            aggregate = aggregate_candidate(
                recs, self.cfg.request_slos, self.cfg.constraints, executed_all=executed_all, required_repetitions=reps
            )
            aggregate["attempt_ids"] = [succeeded[r]["attempt_id"] for r in sorted(succeeded)]
            aggregate["measurement_origins"] = sorted(o for o in origins if o)
            feasibility = aggregate["feasibility"]
            if executed_all:
                objective = aggregate["pooled"].get(self.cfg.study.objective)
        if executed_all:
            status = "complete"
        elif result == "budget":
            status = "incomplete"
        elif any(a["status"] == "interrupted" for a in atts) and not any(a["status"] == "failed" for a in atts):
            status = "interrupted"
        else:
            status = "failed"
        quality_failed = any(a["quality_status"] == "failed" for a in atts if a["status"] == "succeeded")
        if aggregate is not None:
            aggregate["quality_statuses"] = sorted(
                {str(a["quality_status"]) for a in atts if a["status"] == "succeeded"}
            )
        eligible = (
            trial["phase"] == "search"
            and status == "complete"
            and feasibility == "feasible"
            and origins == {self.origin}
            and self.origin != "predicted"
            and not quality_failed
        )
        note = None
        if not executed_all:
            last = [a for a in atts if a["status"] in ("failed", "interrupted")]
            note = last[-1]["failure_message"] if last else f"stopped: {result}"
        self.store.finish_trial(
            tid,
            status=status,
            feasibility=feasibility if executed_all else "unknown",
            objective_value=objective,
            eligible=eligible,
            aggregate=aggregate,
            note=note,
        )
        if not self.cfg.artifacts.retain_request_records:
            for a in atts:
                if a["requests_path"]:
                    (self.store.run_dir / a["requests_path"]).unlink(missing_ok=True)
            self.store.event("request_records_discarded", {"trial_id": tid, "policy": "retain_request_records=false"})

    # ------------------------------------------------------------------ incumbent & confirmation
    def select_incumbent(self) -> Any | None:
        rows = [
            t
            for t in self.store.trials("search")
            if t["eligible"] and t["feasibility"] == "feasible" and t["objective_value"] is not None
        ]
        if not rows:
            return None
        rows.sort(key=lambda t: (-float(t["objective_value"]), t["seq"]))
        return rows[0]

    def _confirm(self) -> None:
        reserved = self.cfg.budget.confirmation_attempts_reserved
        incumbent = self.select_incumbent()
        if reserved == 0:
            self.store.set_meta(
                "confirmation", {"status": "not_configured", "reason": "budget.confirmation_attempts_reserved is 0"}
            )
            self.store.set_meta("study_status", "finalizing")
            return
        if incumbent is None:
            self.store.set_meta("confirmation", {"status": "skipped", "reason": "no feasible eligible incumbent"})
            self.store.set_meta("study_status", "finalizing")
            return
        plan = self.store.get_meta("confirmation_plan")
        if plan is None:
            plan = self._make_confirmation_plan(incumbent, reserved)
            self.faults.hit("after_confirmation_arms_allocated")
            self.store.set_meta("confirmation_plan", plan)
        workload = self.workloads["confirmation"]
        stopped = None
        for step in plan["order"]:
            trial = self.store.trial(step["trial_id"])
            if trial["status"] != "running":
                continue
            res = self._ensure_repetition(trial, step["rep"], "confirmation", workload)
            if res == "budget":
                stopped = "budget"
                break
            if res == "failed":
                continue  # recorded; the arm will be finished as failed
        for arm in plan["arms"]:
            trial = self.store.trial(arm["trial_id"])
            if trial["status"] == "running":
                self._finish_trial(trial, arm["repetitions"], stopped or "done")
        self.store.set_meta("confirmation", self._confirmation_result(plan, stopped))
        self.store.set_meta("study_status", "finalizing")

    def _make_confirmation_plan(self, incumbent: Any, reserved: int) -> dict[str, Any]:
        arms = [("incumbent", json.loads(incumbent["params_json"]), incumbent["trial_id"])]
        base = self.cfg.baseline
        if base is not None and candidate_id(base.params) != incumbent["candidate_id"]:
            arms.append(("baseline", dict(base.params), None))
        per_arm = reserved // len(arms)
        rng = random.Random(derive_seed("confirmation_order", self.cfg.study.seed))
        if len(arms) == 2 and self.cfg.measurement.interleave_confirmation and rng.random() < 0.5:
            arms.reverse()
        # Idempotent: a crash between allocating the arms and saving the plan leaves allocated (still
        # attempt-less) confirmation trials behind; they are adopted here instead of being duplicated.
        existing = {t["arm"]: t for t in self.store.trials("confirmation")}
        out_arms = []
        for label, params, source_trial in arms:
            prior = existing.get(label)
            if prior is not None and prior["candidate_id"] == candidate_id(params):
                tid = prior["trial_id"]
                self.store.event("confirmation_arm_adopted", {"trial_id": tid, "arm": label})
            else:
                tid = self.store.allocate_trial(
                    phase="confirmation",
                    arm=label,
                    candidate_id=candidate_id(params),
                    params=params,
                    proposal_source="confirmation",
                    proposal_meta={
                        "source_trial": source_trial,
                        "baseline_label": base.label if (label == "baseline" and base) else None,
                    },
                )
            out_arms.append({"arm": label, "trial_id": tid, "repetitions": per_arm, "source_trial": source_trial})
        if self.cfg.measurement.interleave_confirmation:
            order = [{"trial_id": a["trial_id"], "arm": a["arm"], "rep": r} for r in range(per_arm) for a in out_arms]
        else:
            order = [{"trial_id": a["trial_id"], "arm": a["arm"], "rep": r} for a in out_arms for r in range(per_arm)]
        return {
            "arms": out_arms,
            "order": order,
            "workload": "confirmation",
            "policy": "fresh workload sample; arms interleaved in seeded order",
        }

    def _confirmation_result(self, plan: dict[str, Any], stopped: str | None) -> dict[str, Any]:
        out = confirmation_verdict(
            confirmation_arms(self.store, plan),
            stopped=stopped,
            tolerance=self.cfg.measurement.parity_tolerance,
            baseline_declared=self.cfg.baseline is not None,
        )
        out["objective"] = self.cfg.study.objective
        return out

    def _finalize(self) -> None:
        inc = self.select_incumbent()
        conf = self.store.get_meta("confirmation") or {}
        if self.mode == "benchmark":
            outcome = "benchmark_measured"
        elif inc is None:
            outcome = "no_feasible_configuration"
        else:
            outcome = conf.get("verdict") or "provisional"
        self.store.set_meta("incumbent_trial_id", None if inc is None else inc["trial_id"])
        self.store.set_meta("outcome", outcome)
        self.store.set_meta("study_status", "completed")
        self.store.set_meta("completed_at", utcnow())
        self.store.event("study_completed", {"outcome": outcome, "budget": self.budget().to_dict()})

    # ------------------------------------------------------------------ summary
    def summary(self) -> dict[str, Any]:
        return summarize_study(self.store)


def summarize_study(store: StudyStore) -> dict[str, Any]:
    trials = store.trials()
    inc_id = store.get_meta("incumbent_trial_id")
    inc = None
    if inc_id:
        t = store.trial(inc_id)
        inc = {
            "trial_id": t["trial_id"],
            "params": json.loads(t["params_json"]),
            "objective": t["objective_value"],
            "proposal_source": t["proposal_source"],
        }
    effective = read_json(store.run_dir / EFFECTIVE_CONFIG)
    b = effective["budget"]
    return {
        "study_id": store.get_meta("study_id"),
        "run_dir": str(store.run_dir),
        "mode": store.get_meta("mode"),
        "status": store.get_meta("study_status"),
        "outcome": store.get_meta("outcome"),
        "objective": effective["study"]["objective"],
        "measurement_origin": (store.get_meta("backend_capabilities") or {}).get("measurement_origin"),
        "search_stop_reason": store.get_meta("search_stop_reason"),
        "trials": {
            "search": sum(1 for t in trials if t["phase"] == "search"),
            "confirmation": sum(1 for t in trials if t["phase"] == "confirmation"),
            "feasible": sum(1 for t in trials if t["phase"] == "search" and t["feasibility"] == "feasible"),
            "failed": sum(1 for t in trials if t["status"] == "failed"),
        },
        "attempts_consumed": store.consumed_attempts(),
        "attempt_budget": b["max_trial_attempts"],
        "active_seconds_used": round(store.closed_sessions_active_seconds() + store.session_elapsed(), 3),
        "sessions": len(store.sessions()),
        "incumbent": inc,
        "confirmation": store.get_meta("confirmation"),
    }


def resolve_run(path: str, *, root: Path | None = None) -> Path:
    """Resolve ``latest`` to the newest study under ``runs/`` deterministically; else the given path."""
    if path != "latest":
        return Path(path)
    base = (root or Path.cwd()) / "runs"
    candidates = []
    for d in base.iterdir() if base.is_dir() else []:
        m = d / "manifest.json"
        if m.is_file():
            try:
                created = read_json(m).get("created_at", "")
            except (OSError, ValueError):
                continue
            candidates.append((created, d.name, d))
    if not candidates:
        raise StateError(f"no studies found under {base}")
    candidates.sort()
    return candidates[-1][2]
