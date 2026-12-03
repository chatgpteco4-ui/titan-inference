"""``titan verify``: recompute everything that can be recomputed and compare it with what was recorded.

A verification *fails* when evidence is missing, altered, internally
inconsistent or not reproducible from raw records; it *warns* about
legitimate-but-notable states (e.g. an unreconciled crash awaiting resume).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .canonical import canonical_hash, read_json, read_jsonl, sha256_file
from .config import parse_config, protocol_hash
from .confirmation import confirmation_arms, confirmation_verdict
from .errors import TitanError
from .metrics import aggregate_candidate, cohort_metrics
from .records import RequestRecord
from .searchspace import candidate_id
from .storage import LOCK_NAME, StudyStore
from .workload import build_workload


@dataclass
class Check:
    name: str
    status: str  # pass | warn | fail
    details: list[str] = field(default_factory=list)


def _close(a: Any, b: Any, path: str = "$", out: list[str] | None = None, rel: float = 1e-9) -> list[str]:
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}.{k}: present on one side only")
            else:
                _close(a[k], b[k], f"{path}.{k}", out, rel)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                _close(x, y, f"{path}[{i}]", out, rel)
    elif isinstance(a, float) or isinstance(b, float):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))) or not math.isclose(
            float(a), float(b), rel_tol=rel, abs_tol=1e-12
        ):
            out.append(f"{path}: {a!r} != {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")
    return out


def _without_tool_version(data: Any) -> Any:
    if not isinstance(data, dict):
        return data
    return {k: v for k, v in data.items() if k != "titan_version_at_generation"}


def _col(row: Any, name: str) -> Any:
    """A column of a sqlite3.Row, or None for state files written before the column existed."""
    return row[name] if name in row.keys() else None


def _lock_is_free(run_dir: Path) -> bool:
    try:
        import fcntl
    except ImportError:  # pragma: no cover
        return True
    p = run_dir / LOCK_NAME
    if not p.exists():
        return True
    with open(p, "a+") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    return True


def verify_study(run_dir: str | Path, *, check_report: bool = True) -> dict[str, Any]:
    run_dir = Path(run_dir)
    checks: list[Check] = []
    try:
        store = StudyStore.open(run_dir, readonly=True)
    except TitanError as exc:
        return {"run_dir": str(run_dir), "ok": False, "checks": [asdict(Check("state_schema", "fail", [exc.render()]))]}
    try:
        _run_checks(store, run_dir, checks, check_report)
    finally:
        store.close()
    ok = all(c.status != "fail" for c in checks)
    return {
        "run_dir": str(run_dir),
        "study_id": None if not checks else _safe_meta(run_dir, "study_id"),
        "ok": ok,
        "summary": {s: sum(1 for c in checks if c.status == s) for s in ("pass", "warn", "fail")},
        "checks": [asdict(c) for c in checks],
    }


def _safe_meta(run_dir: Path, key: str) -> Any:
    try:
        s = StudyStore.open(run_dir, readonly=True)
        try:
            return s.get_meta(key)
        finally:
            s.close()
    except TitanError:
        return None


def _run_checks(store: StudyStore, run_dir: Path, checks: list[Check], check_report: bool) -> None:
    checks.append(Check("state_schema", "pass", ["state schema version supported"]))

    # manifest & configuration identity --------------------------------------------------------
    problems: list[str] = []
    try:
        manifest = read_json(run_dir / "manifest.json")
    except (OSError, ValueError) as exc:
        checks.append(Check("manifest", "fail", [f"manifest unreadable: {exc}"]))
        return
    if manifest.get("study_id") != store.get_meta("study_id"):
        problems.append("manifest study_id does not match the database")
    eff_path = run_dir / "effective_config.json"
    if not eff_path.is_file():
        checks.append(Check("configuration_identity", "fail", ["effective_config.json is missing"]))
        return
    if sha256_file(eff_path) != manifest["effective_config"]["sha256"]:
        problems.append("effective_config.json sha256 differs from the manifest")
    effective = read_json(eff_path)
    if canonical_hash(effective) != store.get_meta("config_hash"):
        problems.append("effective configuration hash differs from the recorded config_hash")
    if protocol_hash(effective) != store.get_meta("protocol_hash"):
        problems.append("protocol hash differs from the recorded protocol_hash")
    try:
        cfg = parse_config(effective)
    except TitanError as exc:
        problems.append(f"recorded configuration no longer validates: {exc.render()}")
        cfg = None
    checks.append(
        Check(
            "configuration_identity",
            "fail" if problems else "pass",
            problems or ["manifest, effective configuration and protocol hashes agree"],
        )
    )
    if cfg is None:
        return

    # workloads -----------------------------------------------------------------------------------
    problems = []
    for purpose, rec in (manifest.get("workloads") or {}).items():
        p = run_dir / rec["file"]
        if not p.is_file():
            problems.append(f"{rec['file']} missing")
            continue
        if sha256_file(p) != rec["file_sha256"]:
            problems.append(f"{rec['file']} sha256 differs from the manifest")
        doc = read_json(p)
        regenerated = build_workload(cfg.workload, purpose=purpose)
        if regenerated.checksum != rec["checksum"] or doc.get("checksum") != rec["checksum"]:
            problems.append(f"{purpose} workload does not regenerate identically from its declared spec")
    checks.append(
        Check(
            "workloads",
            "fail" if problems else "pass",
            problems or ["workload files match the manifest and regenerate identically"],
        )
    )

    status = store.get_meta("study_status")
    attempts = store.attempts()
    trials = store.trials()

    # terminal outcomes ------------------------------------------------------------------------------
    open_atts = [a["attempt_id"] for a in attempts if a["status"] in ("pending", "running")]
    open_trials = [t["trial_id"] for t in trials if t["status"] == "running"]
    if status == "completed" and (open_atts or open_trials):
        checks.append(
            Check(
                "terminal_outcomes", "fail", [f"completed study has open attempts {open_atts} / trials {open_trials}"]
            )
        )
    elif open_atts and _lock_is_free(run_dir):
        checks.append(
            Check(
                "terminal_outcomes",
                "warn",
                [
                    f"unreconciled attempts {open_atts}: no live writer holds the lock; "
                    "`titan resume` will record them as interrupted"
                ],
            )
        )
    else:
        checks.append(Check("terminal_outcomes", "pass", [f"study status {status}; no missing terminal outcomes"]))

    # artifacts & metric recomputation ------------------------------------------------------------
    art_problems: list[str] = []
    metric_problems: list[str] = []
    warn_notes: list[str] = []
    records_by_attempt: dict[str, list[RequestRecord]] = {}
    for a in attempts:
        aid = a["attempt_id"]
        if a["outcome_path"]:
            p = run_dir / a["outcome_path"]
            if not p.is_file():
                art_problems.append(f"{aid}: outcome file {a['outcome_path']} missing (broken reference)")
            elif sha256_file(p) != a["outcome_sha256"]:
                art_problems.append(f"{aid}: outcome.json sha256 mismatch")
        elif a["status"] in ("succeeded", "failed"):
            art_problems.append(f"{aid}: terminal attempt without an outcome artifact")
        if a["requests_path"]:
            p = run_dir / a["requests_path"]
            if not p.is_file():
                if cfg.artifacts.retain_request_records:
                    art_problems.append(f"{aid}: request records {a['requests_path']} missing (broken reference)")
                else:
                    warn_notes.append(f"{aid}: request records discarded by policy; metrics not re-derivable")
                continue
            if sha256_file(p) != a["requests_sha256"]:
                art_problems.append(f"{aid}: request records sha256 mismatch")
                continue
            try:
                recs = [RequestRecord.from_dict(d) for d in read_jsonl(p)]
            except (ValueError, TypeError) as exc:
                art_problems.append(f"{aid}: request records unreadable: {exc}")
                continue
            records_by_attempt[aid] = recs
            if a["status"] == "succeeded":
                stored = json.loads(a["metrics_json"]) if a["metrics_json"] else None
                try:
                    recomputed = cohort_metrics(
                        recs, cfg.request_slos, max_client_lag_ms=cfg.measurement.max_client_lag_ms
                    )
                except TitanError as exc:
                    metric_problems.append(f"{aid}: metrics cannot be recomputed: {exc.render()}")
                    continue
                diffs = _close(stored, recomputed)
                if diffs:
                    metric_problems.append(f"{aid}: stored metrics differ from recomputation: {diffs[:3]}")
    checks.append(
        Check(
            "artifact_integrity",
            "fail" if art_problems else ("warn" if warn_notes else "pass"),
            art_problems
            or warn_notes
            or [f"{len(attempts)} attempt records; all referenced artifacts present with matching sha256"],
        )
    )
    n_succ = sum(1 for a in attempts if a["status"] == "succeeded")
    n_checked = sum(1 for a in attempts if a["status"] == "succeeded" and a["attempt_id"] in records_by_attempt)
    checks.append(
        Check(
            "metric_recomputation",
            "fail" if metric_problems else ("pass" if n_checked == n_succ else "warn"),
            metric_problems
            or [
                f"{n_checked} of {n_succ} succeeded attempts recomputed exactly from raw records"
                + ("" if n_checked == n_succ else f"; {n_succ - n_checked} not re-derivable here (records discarded)")
            ],
        )
    )

    # trial aggregates ---------------------------------------------------------------------------------
    agg_problems = []
    reps_search = cfg.optimizer.repeats_per_candidate
    plan = store.get_meta("confirmation_plan") or {}
    conf_reps = {a["trial_id"]: a["repetitions"] for a in plan.get("arms", [])}
    n_complete = n_recomputed = 0
    for t in trials:
        if t["status"] != "complete":
            continue
        n_complete += 1
        succ = sorted(
            (a for a in attempts if a["trial_id"] == t["trial_id"] and a["status"] == "succeeded"),
            key=lambda a: a["repetition_index"],
        )
        if any(a["attempt_id"] not in records_by_attempt for a in succ):
            continue  # already reported above (missing/discarded records); counted as not recomputed
        n_recomputed += 1
        reps = conf_reps.get(t["trial_id"], reps_search)
        recomputed = aggregate_candidate(
            [records_by_attempt[a["attempt_id"]] for a in succ],
            cfg.request_slos,
            cfg.constraints,
            executed_all=len(succ) == reps,
            required_repetitions=reps,
        )
        stored = json.loads(t["aggregate_json"])
        for key in ("feasibility", "pooled", "constraints"):
            diffs = _close(stored.get(key), recomputed.get(key))
            if diffs:
                agg_problems.append(f"{t['trial_id']}: aggregate '{key}' differs: {diffs[:2]}")
        if t["feasibility"] != recomputed["feasibility"]:
            agg_problems.append(f"{t['trial_id']}: feasibility column differs from recomputation")
        obj = recomputed["pooled"].get(cfg.study.objective)
        if not (
            (obj is None and t["objective_value"] is None)
            or (
                obj is not None
                and t["objective_value"] is not None
                and math.isclose(obj, t["objective_value"], rel_tol=1e-9)
            )
        ):
            agg_problems.append(f"{t['trial_id']}: objective {t['objective_value']} != recomputed {obj}")
    # A trial whose records were discarded cannot be re-derived here: say so (WARN) rather than
    # passing vacuously.
    checks.append(
        Check(
            "trial_aggregates",
            "fail" if agg_problems else ("pass" if n_recomputed == n_complete else "warn"),
            agg_problems
            or [
                f"{n_recomputed} of {n_complete} complete trials: pooled aggregate and feasibility recomputed exactly"
                + (
                    ""
                    if n_recomputed == n_complete
                    else f"; {n_complete - n_recomputed} not re-derivable here (records discarded)"
                )
            ],
        )
    )

    # budget ledger -----------------------------------------------------------------------------------------
    b_problems = []
    consumed = [a for a in attempts if a["consumed"]]
    if len(consumed) > cfg.budget.max_trial_attempts:
        b_problems.append(f"{len(consumed)} consumed attempts exceed the budget {cfg.budget.max_trial_attempts}")
    allowance = cfg.budget.max_trial_attempts - (
        cfg.budget.confirmation_attempts_reserved if store.get_meta("mode") == "optimize" else 0
    )
    search_ids = {t["trial_id"] for t in trials if t["phase"] == "search"}
    n_search = sum(1 for a in consumed if a["trial_id"] in search_ids)
    if n_search > allowance:
        b_problems.append(f"search consumed {n_search} attempts, above its allowance {allowance}")
    for a in attempts:
        launched = a["started_at"] is not None
        if a["status"] in ("running", "succeeded", "failed", "interrupted") and not (a["consumed"] and launched):
            b_problems.append(f"{a['attempt_id']}: launched/terminal attempt not charged to the budget")
        if a["status"] == "cancelled" and not launched and a["consumed"]:
            b_problems.append(f"{a['attempt_id']}: never-launched attempt was charged")
    prev = -1
    for a in sorted(consumed, key=lambda r: r["seq"]):
        if a["budget_before_json"]:
            before = json.loads(a["budget_before_json"])["consumed_total"]
            if before < prev:
                b_problems.append(f"{a['attempt_id']}: budget counter went backwards ({before} < {prev})")
            prev = before
    checks.append(
        Check(
            "budget_ledger",
            "fail" if b_problems else "pass",
            b_problems or [f"{len(consumed)} consumed attempts within budget; ledger monotone"],
        )
    )

    # provenance & incumbent eligibility -------------------------------------------------------------
    p_problems = []
    origin = (store.get_meta("backend_capabilities") or {}).get("measurement_origin")
    for a in attempts:
        mo = a["measurement_origin"]
        if mo == "predicted":
            p_problems.append(f"{a['attempt_id']}: predicted values recorded as an attempt observation")
        if a["status"] == "succeeded" and mo != origin:
            p_problems.append(f"{a['attempt_id']}: origin {mo} differs from the backend's declared origin {origin}")
    eligible = [t for t in trials if t["phase"] == "search" and t["eligible"]]
    for t in eligible:
        if t["status"] != "complete" or t["feasibility"] != "feasible":
            p_problems.append(f"{t['trial_id']}: marked eligible but not complete+feasible")
    # re-derive eligibility in both directions (a wrongly *ineligible* trial could hide a better incumbent)
    for t in trials:
        if t["phase"] != "search":
            continue
        succ = [a for a in attempts if a["trial_id"] == t["trial_id"] and a["status"] == "succeeded"]
        expected_eligible = (
            t["status"] == "complete"
            and t["feasibility"] == "feasible"
            and {a["measurement_origin"] for a in succ} == {origin}
            and origin != "predicted"
            and not any(_col(a, "quality_status") == "failed" for a in succ)
        )
        if bool(t["eligible"]) != expected_eligible:
            p_problems.append(
                f"{t['trial_id']}: eligible={bool(t['eligible'])} but the eligibility rule gives {expected_eligible}"
            )
    inc_id = store.get_meta("incumbent_trial_id")
    best = sorted(
        (t for t in eligible if t["objective_value"] is not None),
        key=lambda t: (-float(t["objective_value"]), t["seq"]),
    )
    expected = best[0]["trial_id"] if best else None
    if status == "completed" and store.get_meta("mode") == "optimize" and inc_id != expected:
        p_problems.append(f"recorded incumbent {inc_id} differs from re-derived selection {expected}")
    if plan:
        for arm in plan.get("arms", []):
            t = store.trial(arm["trial_id"])
            if arm["arm"] == "incumbent" and inc_id and t["candidate_id"] != store.trial(inc_id)["candidate_id"]:
                p_problems.append("confirmation incumbent arm does not measure the selected configuration")
            if arm["arm"] == "baseline" and cfg.baseline and t["candidate_id"] != candidate_id(cfg.baseline.params):
                p_problems.append("confirmation baseline arm does not measure the declared baseline")
        stored = store.get_meta("confirmation") or {}
        if status == "completed" and stored.get("verdict"):
            arms = confirmation_arms(store, plan)
            stopped = "budget" if any(a["status"] == "incomplete" for a in arms.values()) else None
            derived = confirmation_verdict(
                arms,
                stopped=stopped,
                tolerance=cfg.measurement.parity_tolerance,
                baseline_declared=cfg.baseline is not None,
            )
            if (derived["verdict"], derived["status"]) != (stored.get("verdict"), stored.get("status")):
                p_problems.append(
                    f"stored confirmation verdict {stored.get('verdict')!r} ({stored.get('status')}) differs from "
                    f"the verdict re-derived from the arms: {derived['verdict']!r} ({derived['status']})"
                )
            if _close(stored.get("ratio_incumbent_over_baseline"), derived.get("ratio_incumbent_over_baseline")):
                p_problems.append("stored confirmation ratio differs from the arms' recorded objectives")
        if (
            inc_id
            and status == "completed"
            and store.get_meta("mode") == "optimize"
            and store.get_meta("outcome") not in (stored.get("verdict"), "provisional")
        ):
            p_problems.append(f"study outcome {store.get_meta('outcome')!r} does not match the confirmation verdict")
    checks.append(
        Check(
            "provenance_and_selection",
            "fail" if p_problems else "pass",
            p_problems or [f"all observations carry origin '{origin}'; incumbent re-derived as {expected}"],
        )
    )

    # orphans ------------------------------------------------------------------------------------------
    adir = run_dir / "attempts"
    known = {a["attempt_id"] for a in attempts}
    orphans = sorted(d.name for d in adir.iterdir() if d.is_dir() and d.name not in known) if adir.is_dir() else []
    checks.append(
        Check(
            "orphan_artifacts",
            "warn" if orphans else "pass",
            [f"attempt directories without records: {orphans}"] if orphans else ["none"],
        )
    )

    # report -------------------------------------------------------------------------------------------
    rpath = run_dir / "report" / "report_data.json"
    if check_report and rpath.is_file():
        from .reporting import REPORT_SCHEMA_VERSION, build_report_data

        saved = read_json(rpath).get("data")
        saved_schema = (saved or {}).get("report_schema_version")
        if saved_schema != REPORT_SCHEMA_VERSION:
            # a report written by an older report format is stale, not wrong: the evidence is unaffected
            checks.append(
                Check(
                    "report_consistency",
                    "warn",
                    [
                        f"report uses report schema {saved_schema}; this TITAN writes schema {REPORT_SCHEMA_VERSION} "
                        "(regenerate it with `titan report`; the study evidence is unaffected)"
                    ],
                )
            )
        else:
            current = build_report_data(run_dir)
            # Which TITAN version wrote the report is metadata, not evidence: a newer TITAN must still be
            # able to verify a study published by an older one (the published v0.1.0 evidence included).
            written_by = (saved or {}).get("titan_version_at_generation")
            diffs = _close(_without_tool_version(saved), _without_tool_version(current))
            same_tool = written_by == current.get("titan_version_at_generation")
            checks.append(
                Check(
                    "report_consistency",
                    "fail" if diffs else "pass",
                    [f"report differs from saved artifacts (regenerate with `titan report`): {diffs[:3]}"]
                    if diffs
                    else [
                        "report_data.json equals a fresh rebuild from artifacts"
                        + (
                            ""
                            if same_tool
                            else f" (written by TITAN {written_by}; checked by TITAN {current.get('titan_version_at_generation')})"
                        )
                    ],
                )
            )
    elif check_report:
        checks.append(Check("report_consistency", "warn", ["no report generated yet"]))

    late = store.events("late_result_rejected")
    if late:
        checks.append(Check("late_results", "pass", [f"{len(late)} late backend result(s) were refused and logged"]))
