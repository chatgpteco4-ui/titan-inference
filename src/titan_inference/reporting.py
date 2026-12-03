"""Reports rebuilt entirely from saved study artifacts (no experiment is ever re-run).

``build_report_data`` reads the study database and files read-only and returns
one JSON-safe document; Markdown and HTML are both rendered from it, and the
document itself is saved as ``report/report_data.json`` so that ``titan verify``
can recompute it and detect drift or tampering.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any

from . import __version__, svgplot
from .canonical import atomic_write_json, atomic_write_text, read_json, sha256_file
from .storage import StudyStore, utcnow

REPORT_DIR = "report"
SIMULATED_BANNER = (
    "Synthetic software demonstration — every performance number in this report is SIMULATED by a "
    "discrete-event model. It verifies TITAN's software behaviour; it is not evidence about any "
    "inference engine or GPU."
)

REPORT_SCHEMA_VERSION = 2  # 2: per-attempt evidence (quality, settings read-back, client lag, warnings)

_ORIGIN_TEXT = {
    "simulated": "simulated (discrete-event model; not a physical measurement)",
    "measured_local_cpu": "measured on the recorded local CPU environment",
    "measured_local_gpu": "measured on the recorded local GPU environment",
    "measured_remote_endpoint": "measured against a remote endpoint (hardware verification recorded separately)",
    "replayed_measured": "replayed historical measurements (original evidence attached)",
}


def _loads(s: str | None) -> Any:
    return None if s is None else json.loads(s)


def build_report_data(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    store = StudyStore.open(run_dir, readonly=True)
    try:
        return _build(store, run_dir)
    finally:
        store.close()


def _build(store: StudyStore, run_dir: Path) -> dict[str, Any]:
    eff = read_json(run_dir / "effective_config.json")
    caps = store.get_meta("backend_capabilities") or {}
    origin = caps.get("measurement_origin")
    objective = eff["study"]["objective"]
    trials = store.trials()
    attempts = store.attempts()
    att_by_trial: dict[str, list[Any]] = {}
    for a in attempts:
        att_by_trial.setdefault(a["trial_id"], []).append(a)

    trial_rows = []
    for t in trials:
        agg = _loads(t["aggregate_json"]) or {}
        pooled = agg.get("pooled") or {}
        lat = (pooled.get("latency") or {}).get("ttft_failure_censored") or {}
        atts = att_by_trial.get(t["trial_id"], [])
        trial_rows.append(
            {
                "seq": t["seq"],
                "trial_id": t["trial_id"],
                "phase": t["phase"],
                "arm": t["arm"],
                "proposal_source": t["proposal_source"],
                "params": _loads(t["params_json"]),
                "candidate_id": t["candidate_id"],
                "status": t["status"],
                "feasibility": t["feasibility"],
                "objective": t["objective_value"],
                "issued_request_attainment": pooled.get("issued_request_attainment"),
                "p95_ttft_ms_failure_censored": lat.get("p95_ms"),
                "p95_ttft_censored": lat.get("p95_ms_censored"),
                "constraints": agg.get("constraints"),
                "eligible": bool(t["eligible"]),
                "attempt_ids": [a["attempt_id"] for a in atts],
                "consumed_attempts": sum(1 for a in atts if a["consumed"]),
                "per_repetition": agg.get("per_repetition"),
                "note": t["note"],
            }
        )

    def _evidence(a: Any) -> dict[str, Any]:
        """Per-attempt evidence a reader must see next to the numbers (schema v2)."""
        try:
            doc = read_json(run_dir / a["outcome_path"]) if a["outcome_path"] else {}
        except (OSError, ValueError):
            doc = {}  # a missing or damaged outcome file is reported by verify's artifact_integrity check
        out = doc.get("outcome") or {}
        env = out.get("environment") or {}
        lag = ((doc.get("metrics") or {}).get("client_scheduling_lag_ms") or {}).get("max")
        return {
            "quality_status": a["quality_status"] if "quality_status" in a.keys() else None,
            "effective_config_verified": out.get("effective_config_verified"),
            "unverifiable_settings": env.get("unverifiable_settings") or [],
            "client_lag_max_ms": lag,
            "outcome_warnings": out.get("warnings") or [],
        }

    attempt_rows = [
        {
            **_evidence(a),
            "attempt_id": a["attempt_id"],
            "trial_id": a["trial_id"],
            "repetition_index": a["repetition_index"],
            "retry_of": a["retry_of"],
            "status": a["status"],
            "consumed": bool(a["consumed"]),
            "session_id": a["session_id"],
            "duration_s": a["duration_s"],
            "failure_class": a["failure_class"],
            "failure_message": a["failure_message"],
            "measurement_origin": a["measurement_origin"],
            "outcome_path": a["outcome_path"],
            "outcome_sha256": a["outcome_sha256"],
            "requests_path": a["requests_path"],
            "requests_sha256": a["requests_sha256"],
            "metric_warnings": (_loads(a["metrics_json"]) or {}).get("warnings", []),
        }
        for a in attempts
    ]

    # search progress: best feasible eligible objective vs cumulative consumed attempts
    progress = []
    best = None
    consumed = 0
    for row in [r for r in trial_rows if r["phase"] == "search"]:
        consumed += row["consumed_attempts"]
        if row["eligible"] and row["objective"] is not None and (best is None or row["objective"] > best):
            best = row["objective"]
        state = "failed" if row["status"] != "complete" else (row["feasibility"] or "unknown")
        progress.append(
            {
                "trial_id": row["trial_id"],
                "cumulative_attempts": consumed,
                "objective": row["objective"],
                "state": state,
                "best_feasible_so_far": best,
            }
        )
    first_feasible = next((p for p in progress if p["best_feasible_so_far"] is not None), None)

    sessions = [
        {
            "session_id": s["session_id"],
            "started_at": s["started_at"],
            "ended_at": s["ended_at"],
            "active_seconds": s["active_seconds"],
            "end_reason": s["end_reason"],
            "command": s["command"],
        }
        for s in store.sessions()
    ]
    notable = [
        {"seq": e["seq"], "ts": e["ts"], "kind": e["kind"], "payload": _loads(e["payload_json"])}
        for e in store.events()
        if e["kind"]
        in (
            "attempt_reconciled_interrupted",
            "session_reconciled",
            "late_result_rejected",
            "process_reconciled",
            "search_stopped",
            "attempt_cancelled_unlaunched",
            "request_records_discarded",
            "late_worker_still_running",
        )
    ]
    failures: dict[str, int] = {}
    for ar in attempt_rows:
        if ar["status"] in ("failed", "interrupted"):
            key = f"{ar['status']}: {ar['failure_class'] or 'unclassified'}"
            failures[key] = failures.get(key, 0) + 1
    req_status: dict[str, int] = {}
    for a in attempts:
        m = _loads(a["metrics_json"])
        if not m:
            continue
        for k in ("failed", "timeout", "not_issued", "cancelled"):
            req_status[k] = req_status.get(k, 0) + m["counts"].get(k, 0)

    inc_id = store.get_meta("incumbent_trial_id")
    incumbent = next((r for r in trial_rows if r["trial_id"] == inc_id), None)
    baseline_row = next((r for r in trial_rows if r["phase"] == "search" and r["proposal_source"] == "baseline"), None)
    manifest = store.read_manifest()
    budget = eff["budget"]
    active_used = sum((s["active_seconds"] or 0.0) for s in sessions if s["ended_at"] is not None)

    limitations = _limitations(origin, eff, trial_rows, store)
    return {
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "titan_version_at_generation": __version__,
        "study_id": store.get_meta("study_id"),
        "mode": store.get_meta("mode"),
        "status": store.get_meta("study_status"),
        "outcome": store.get_meta("outcome"),
        "search_stop_reason": store.get_meta("search_stop_reason"),
        "measurement_origin": origin,
        "measurement_origin_text": _ORIGIN_TEXT.get(origin or "", origin),
        "simulated": origin == "simulated",
        "question": {
            "objective": objective,
            "direction": eff["study"]["direction"],
            "request_slos": eff["request_slos"],
            "constraints": eff["constraints"],
            "search_space": eff["search_space"],
            "baseline": eff.get("baseline"),
            "optimizer": eff["optimizer"],
            "measurement": eff["measurement"],
            "timeouts": eff["timeouts"],
        },
        "workload": {
            k: v
            for k, v in read_json(run_dir / "workloads" / "search.json").items()
            if k
            in (
                "spec_id",
                "origin",
                "checksum",
                "summary",
                "descriptor",
                "arrival",
                "seed",
                "force_output_length",
                "streaming",
            )
        },
        "confirmation_workload_checksum": read_json(run_dir / "workloads" / "confirmation.json")["checksum"],
        "backend": {"config": eff["backend"], "capabilities": caps, "preflight": store.get_meta("backend_preflight")},
        "provenance": store.get_meta("provenance"),
        "source_changes": store.get_meta("source_changes") or [],
        "optimizer_description": store.get_meta("optimizer"),
        "budget": {
            "max_trial_attempts": budget["max_trial_attempts"],
            "confirmation_attempts_reserved": budget["confirmation_attempts_reserved"],
            "consumed_total": store.consumed_attempts(),
            "consumed_search": store.consumed_attempts("search"),
            "consumed_confirmation": store.consumed_attempts("confirmation"),
            "max_active_study_seconds": budget["max_active_study_seconds"],
            "active_seconds_used_closed_sessions": round(active_used, 6),
        },
        "sessions": sessions,
        "trials": trial_rows,
        "attempts": attempt_rows,
        "progress": progress,
        "first_feasible": first_feasible,
        "incumbent": incumbent,
        "baseline_search_trial": baseline_row,
        "confirmation": store.get_meta("confirmation"),
        "confirmation_plan": store.get_meta("confirmation_plan"),
        "failure_breakdown": dict(sorted(failures.items())),
        "request_outcomes": dict(sorted(req_status.items())),
        "notable_events": notable,
        "limitations": limitations,
        "evidence": {
            "manifest_sha256": sha256_file(run_dir / "manifest.json"),
            "effective_config_sha256": manifest["effective_config"]["sha256"],
            "workloads": manifest["workloads"],
            "database": "study.sqlite",
        },
    }


def _limitations(origin: str | None, eff: dict[str, Any], trials: list[dict[str, Any]], store: StudyStore) -> list[str]:
    out = []
    if origin == "simulated":
        out.append(
            "All performance values are simulated. They demonstrate orchestration, accounting, recovery and "
            "reporting; they do not support any claim about real inference performance or about which "
            "optimizer is better on real systems."
        )
    if origin == "measured_local_cpu":
        out.append("Measurements come from a CPU environment; they say nothing about GPU performance.")
    reps = eff["optimizer"]["repeats_per_candidate"]
    out.append(
        f"Each candidate was measured with {reps} repetition(s); differences between candidates are "
        "descriptive, and no significance test is claimed."
    )
    conf = store.get_meta("confirmation") or {}
    if conf.get("verdict") in (None, "provisional"):
        out.append("The selected configuration was not independently confirmed; treat it as provisional.")
    else:
        plan = store.get_meta("confirmation_plan") or {}
        per_arm = (plan.get("arms") or [{}])[0].get("repetitions")
        out.append(
            f"Confirmation used {per_arm} fresh repetition(s) per arm on an independent workload sample; "
            "it reduces but does not eliminate winner's-curse bias."
        )
    small = [t for t in trials if t["phase"] == "search" and t["status"] == "complete"]
    if small:
        n = min((sum(r["counts"]["issued"] for r in (t["per_repetition"] or [])) for t in small), default=0)
        if n and n < 100:
            out.append(
                f"Some candidates pooled only {n} issued requests; nearest-rank p99 equals the maximum below "
                "n=100 and tail estimates are coarse."
            )
    if store.get_meta("source_changes"):
        out.append("TITAN source code changed during this study (accepted explicitly on resume); see source_changes.")
    if eff["study"]["kind"] == "performance_only":
        out.append(
            "Performance-only study: model, precision and numerics were held fixed; output quality beyond "
            "the recorded checks was not assessed."
        )
    return out


# --------------------------------------------------------------------------- rendering
def _fmtv(v: Any, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.{digits}g}"
    return str(v)


def _params(p: dict[str, Any] | None) -> str:
    if not p:
        return "—"
    return ", ".join(f"{k}={v}" for k, v in p.items())


def _charts(data: dict[str, Any]) -> dict[str, str]:
    obj = data["question"]["objective"]
    unit = {"request_goodput": "requests/s", "request_throughput": "requests/s"}.get(obj, "tokens/s")
    origin_note = "SIMULATED" if data["simulated"] else data["measurement_origin"]
    charts = {}
    pts = [
        {
            "x": p["cumulative_attempts"],
            "y": p["objective"],
            "state": p["state"],
            "tip": f"{p['trial_id']}: {p['state']}, objective {svgplot.fmt(p['objective'], 4)}",
        }
        for p in data["progress"]
    ]
    curve = [(p["cumulative_attempts"], p["best_feasible_so_far"]) for p in data["progress"]]
    if pts:
        charts["search_progress"] = svgplot.search_progress(
            pts,
            curve,
            title=f"Search progress — {obj} ({origin_note})",
            subtitle=f"n = {len(pts)} search trials; failures drawn on the baseline; infeasible values are not eligible",
            y_label=f"{obj} [{unit}]",
        )
    conf = data.get("confirmation") or {}
    plan = data.get("confirmation_plan") or {}
    if plan and conf.get("arms"):
        arms = []
        slots = {"baseline": "s1", "incumbent": "s2"}
        for a in plan["arms"]:
            row = next(t for t in data["trials"] if t["trial_id"] == a["trial_id"])
            reps = [r.get(obj) for r in (row["per_repetition"] or [])]
            arms.append(
                {
                    "label": f"{a['arm']} ({_params(row['params'])})",
                    "pooled": row["objective"],
                    "reps": reps,
                    "slot": slots.get(a["arm"], "s3"),
                    "tip": f"{a['arm']} pooled {svgplot.fmt(row['objective'], 4)}",
                }
            )
        arms.sort(key=lambda a: 0 if a["label"].startswith("baseline") else 1)
        charts["confirmation"] = svgplot.arm_comparison(
            arms,
            title=f"Independent confirmation — {obj} ({origin_note})",
            subtitle=f"fresh workload sample; verdict: {conf.get('verdict')}; dots are individual repetitions",
            x_label=f"{obj} [{unit}]",
        )
    fb = data.get("failure_breakdown") or {}
    if fb:
        rows = [(k, float(v), f"{k}: {v} attempt(s)") for k, v in fb.items()]
        charts["failures"] = svgplot.hbars(
            rows,
            title="Attempt failures by class",
            subtitle="every consumed attempt that did not produce a measurement",
            x_label="attempts",
        )
    return charts


def render_markdown(data: dict[str, Any], figure_dir: str = "figures") -> str:
    q = data["question"]
    lines = [f"# TITAN study report — {data['study_id']}", ""]
    if data["simulated"]:
        lines += [f"> **{SIMULATED_BANNER}**", ""]
    lines += [
        f"- **Status:** {data['status']} · **Outcome:** `{data['outcome']}` · **Mode:** {data['mode']}",
        f"- **Measurement origin:** {data['measurement_origin_text']}",
        f"- **Search stopped because:** `{data['search_stop_reason']}`",
        f"- **Budget:** {data['budget']['consumed_total']}/{data['budget']['max_trial_attempts']} attempts consumed "
        f"({data['budget']['consumed_search']} search, {data['budget']['consumed_confirmation']} confirmation); "
        f"{data['budget']['active_seconds_used_closed_sessions']:.1f} s active across {len(data['sessions'])} session(s)",
        "",
        "## Question and protocol",
        "",
        f"Maximise **{q['objective']}** subject to the declared constraints, within the attempt and time budget.",
        "",
        f"- Request SLOs (per-request goodput rule, inclusive): `{json.dumps(q['request_slos'], sort_keys=True)}`",
        f"- Feasibility constraints (pooled, failure-censored tails): `{json.dumps(q['constraints'], sort_keys=True)}`",
        f"- Optimizer: `{q['optimizer']['kind']}` (seed {q['optimizer']['seed']}, "
        f"{q['optimizer']['repeats_per_candidate']} repetition(s)/candidate, initial design "
        f"{q['optimizer']['initial_design']} × {q['optimizer']['n_initial']})",
        f"- Measurement policies: `{json.dumps(q['measurement'], sort_keys=True)}`",
        f"- Workload `{data['workload']['spec_id']}` ({data['workload']['origin']}), checksum "
        f"`{data['workload']['checksum'][:16]}…`; confirmation sample `{data['confirmation_workload_checksum'][:16]}…`",
        f"- Baseline: `{_params((q.get('baseline') or {}).get('params'))}` — {(q.get('baseline') or {}).get('rationale', '')}",
        "",
        "## Environment and provenance",
        "",
    ]
    prov = data.get("provenance") or {}
    host = prov.get("host") or {}
    git = prov.get("git") or {}
    lines += [
        f"- TITAN {prov.get('titan_version')} · source tree `{(prov.get('source_tree_sha256') or '')[:16]}…` · git "
        f"`{git.get('commit') or 'n/a'}` (dirty: {git.get('dirty')}){' — ' + git['reason'] if git.get('reason') else ''}",
        f"- Python {host.get('python')} on {host.get('platform')}; CPU: {host.get('cpu_model')} "
        f"({host.get('logical_cpus')} logical, affinity {host.get('process_cpu_affinity')}); memory "
        f"{host.get('memory_total_mib')} MiB",
        f"- Backend: `{data['backend']['config']['kind']}` — preflight: {'; '.join(data['backend']['preflight'] or [])}",
        "",
        "## Outcome",
        "",
    ]
    inc = data.get("incumbent")
    if inc:
        lines.append(
            f"- **Selected configuration:** `{_params(inc['params'])}` ({inc['trial_id']}, proposed by "
            f"`{inc['proposal_source']}`), search objective {_fmtv(inc['objective'])}"
        )
    else:
        lines.append("- **No feasible configuration was found** within the budget. See the trial table for why.")
    if data.get("first_feasible"):
        ff = data["first_feasible"]
        lines.append(
            f"- First feasible configuration after {ff['cumulative_attempts']} consumed attempt(s) ({ff['trial_id']})."
        )
    conf = data.get("confirmation") or {}
    if conf:
        lines.append(
            f"- **Confirmation:** status `{conf.get('status')}`, verdict `{conf.get('verdict')}`"
            + (
                f", incumbent/baseline ratio {_fmtv(conf.get('ratio_incumbent_over_baseline'))}"
                if conf.get("ratio_incumbent_over_baseline") is not None
                else ""
            )
            + (f" — {conf.get('reason')}" if conf.get("reason") else "")
        )
        for arm, v in (conf.get("arms") or {}).items():
            lines.append(
                f"  - {arm}: {v['trial_id']} status {v['status']}, feasibility {v['feasibility']}, "
                f"objective {_fmtv(v['objective'])}"
            )
    lines += ["", "## Figures", ""]
    for name in ("search_progress", "confirmation", "failures"):
        lines.append(f"![{name}]({figure_dir}/{name}.svg)")
        lines.append("")
    lines += [
        "## Trials",
        "",
        "| # | trial | phase | source | configuration | status | feasibility | objective | attainment | "
        "p95 TTFT ms (failure-censored) | eligible | attempts |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t in data["trials"]:
        p95 = "∞ (censored)" if t["p95_ttft_censored"] else _fmtv(t["p95_ttft_ms_failure_censored"])
        lines.append(
            f"| {t['seq']} | {t['trial_id']} | {t['phase']}{'/' + t['arm'] if t['arm'] else ''} | "
            f"{t['proposal_source']} | `{_params(t['params'])}` | {t['status']} | {t['feasibility'] or '—'} | "
            f"{_fmtv(t['objective'])} | {_fmtv(t['issued_request_attainment'])} | {p95} | "
            f"{_fmtv(t['eligible'])} | {', '.join(t['attempt_ids'])} |"
        )
    lines += [
        "",
        "## Attempt evidence",
        "",
        "Quality = greedy exact-match smoke check against the single-slot reference (live backends); "
        "settings = whether the requested server settings were read back from the running server; "
        "lag = largest gap between scheduled and actual request issue.",
        "",
        "| attempt | trial | status | quality | settings read back | unverifiable settings | max client lag ms | warnings |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for a in data["attempts"]:
        lines.append(
            f"| {a['attempt_id']} | {a['trial_id']} | {a['status']} | {a.get('quality_status') or '—'} | "
            f"{_fmtv(a.get('effective_config_verified'))} | {', '.join(a.get('unverifiable_settings') or []) or '—'} | "
            f"{_fmtv(a.get('client_lag_max_ms'))} | "
            f"{len(a.get('metric_warnings') or []) + len(a.get('outcome_warnings') or [])} |"
        )
    lines += ["", "## Failures, interruptions and recovery", ""]
    for a in data["attempts"]:
        if a["status"] in ("failed", "interrupted", "cancelled"):
            lines.append(
                f"- {a['attempt_id']} ({a['trial_id']}, rep {a['repetition_index']}): **{a['status']}** "
                f"[{a['failure_class']}] {a['failure_message']}"
            )
    for a in data["attempts"]:
        for w in (a.get("metric_warnings") or []) + (a.get("outcome_warnings") or []):
            lines.append(f"- {a['attempt_id']} warning: {w}")
    if data["request_outcomes"]:
        lines.append(f"- Request-level non-successes across all attempts: `{json.dumps(data['request_outcomes'])}`")
    for e in data["notable_events"]:
        lines.append(f"- event {e['seq']} `{e['kind']}`: `{json.dumps(e['payload'], sort_keys=True)}`")
    lines += [
        "",
        "## Sessions",
        "",
        "| session | started | ended | active s | end reason | command |",
        "|---|---|---|---|---|---|",
    ]
    for s in data["sessions"]:
        lines.append(
            f"| {s['session_id']} | {s['started_at']} | {s['ended_at']} | {_fmtv(s['active_seconds'])} | "
            f"{s['end_reason']} | `{s['command']}` |"
        )
    lines += ["", "## Limitations", ""] + [f"- {x}" for x in data["limitations"]]
    lines += [
        "",
        "## Evidence index",
        "",
        f"- Study database: `{data['evidence']['database']}` (authoritative); manifest sha256 "
        f"`{data['evidence']['manifest_sha256']}`",
        f"- Effective configuration sha256 `{data['evidence']['effective_config_sha256']}`",
    ]
    for a in data["attempts"]:
        if a["outcome_path"]:
            lines.append(
                f"- {a['attempt_id']}: `{a['outcome_path']}` sha256 `{a['outcome_sha256'][:16]}…`; requests "
                f"`{a['requests_path']}`" + (f" sha256 `{a['requests_sha256'][:16]}…`" if a["requests_sha256"] else "")
            )
    lines += [
        "",
        "_Generated from saved artifacts only. Regenerate with `titan report --run <dir>`; check with "
        "`titan verify --run <dir>`._",
        "",
    ]
    return "\n".join(lines)


_CSS = """
:root{color-scheme:light dark}
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;background:#f9f9f9;color:#191919;line-height:1.5}
main{max-width:1080px;margin:0 auto;padding:24px}
h1{font-size:22px;margin:8px 0 4px} h2{font-size:17px;margin:28px 0 8px;border-bottom:1px solid #e7e7e7;padding-bottom:4px}
.banner{background:#fff4e0;border:1px solid #f2a600;border-radius:8px;padding:12px 14px;font-weight:600}
.card{background:#fff;border:1px solid rgba(11,11,11,.1);border-radius:8px;padding:12px 16px;margin:10px 0}
table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums;background:#fff}
th,td{border-bottom:1px solid #e7e7e7;padding:5px 6px;text-align:left;vertical-align:top}
th{color:#666;font-weight:600} code{font-size:12px;background:rgba(127,127,127,.12);padding:1px 4px;border-radius:4px}
figure{margin:12px 0} svg{max-width:100%;height:auto;border-radius:8px}
.muted{color:#666}
@media (prefers-color-scheme: dark){body{background:#0b0b0b;color:#efefef}.card,table{background:#191919}
th,td{border-color:#303030}th,.muted{color:#9c9c9c}.banner{background:#3a2a00;border-color:#d28e05}h2{border-color:#303030}}
"""


def render_html(data: dict[str, Any], charts: dict[str, str]) -> str:
    q = data["question"]
    esc = escape
    parts = [
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
        f"content='width=device-width,initial-scale=1'><title>TITAN report — {esc(data['study_id'])}</title>"
        f"<style>{_CSS}</style></head><body><main>"
    ]
    parts.append(f"<h1>TITAN study report</h1><div class='muted'>{esc(data['study_id'])}</div>")
    if data["simulated"]:
        parts.append(f"<p class='banner'>{esc(SIMULATED_BANNER)}</p>")
    inc = data.get("incumbent")
    conf = data.get("confirmation") or {}
    parts.append("<div class='card'>")
    parts.append(
        f"<p><b>Outcome:</b> <code>{esc(str(data['outcome']))}</code> · <b>status</b> {esc(str(data['status']))}"
        f" · <b>measurement origin:</b> {esc(str(data['measurement_origin_text']))}</p>"
    )
    if inc:
        parts.append(
            f"<p><b>Selected configuration:</b> <code>{esc(_params(inc['params']))}</code> "
            f"({esc(inc['trial_id'])}, via <code>{esc(inc['proposal_source'])}</code>); search objective "
            f"{esc(_fmtv(inc['objective']))} ({esc(q['objective'])}).</p>"
        )
    else:
        parts.append("<p><b>No feasible configuration was found within the budget.</b></p>")
    if conf:
        parts.append(
            f"<p><b>Confirmation:</b> verdict <code>{esc(str(conf.get('verdict')))}</code>"
            + (
                f", incumbent/baseline = {esc(_fmtv(conf.get('ratio_incumbent_over_baseline')))}"
                if conf.get("ratio_incumbent_over_baseline") is not None
                else ""
            )
            + ".</p>"
        )
    b = data["budget"]
    parts.append(
        f"<p><b>Budget:</b> {b['consumed_total']}/{b['max_trial_attempts']} attempts "
        f"({b['consumed_search']} search, {b['consumed_confirmation']} confirmation) · "
        f"{b['active_seconds_used_closed_sessions']:.1f} s active · {len(data['sessions'])} session(s) · "
        f"search stop: <code>{esc(str(data['search_stop_reason']))}</code></p></div>"
    )
    parts.append("<h2>Question and protocol</h2><div class='card'>")
    parts.append(
        f"<p>Maximise <b>{esc(q['objective'])}</b>. Request SLOs (inclusive): "
        f"<code>{esc(json.dumps(q['request_slos'], sort_keys=True))}</code>. Constraints (pooled, "
        f"failure-censored tails): <code>{esc(json.dumps(q['constraints'], sort_keys=True))}</code>.</p>"
    )
    parts.append(
        f"<p>Optimizer <code>{esc(q['optimizer']['kind'])}</code>, seed {q['optimizer']['seed']}, "
        f"{q['optimizer']['repeats_per_candidate']} repetition(s)/candidate. Workload "
        f"<code>{esc(data['workload']['spec_id'])}</code> ({esc(data['workload']['origin'])}), checksum "
        f"<code>{esc(data['workload']['checksum'][:16])}…</code>.</p></div>"
    )
    parts.append("<h2>Figures</h2>")
    for name in ("search_progress", "confirmation", "failures"):
        if name in charts:
            parts.append(f"<figure>{charts[name]}</figure>")
    parts.append(
        "<h2>Trials</h2><table><tr><th>#</th><th>trial</th><th>phase</th><th>source</th><th>configuration</th>"
        "<th>status</th><th>feasibility</th><th>objective</th><th>attainment</th><th>p95 TTFT ms</th>"
        "<th>eligible</th><th>attempts</th></tr>"
    )
    for t in data["trials"]:
        p95 = "∞ (censored)" if t["p95_ttft_censored"] else _fmtv(t["p95_ttft_ms_failure_censored"])
        parts.append(
            f"<tr><td>{t['seq']}</td><td>{esc(t['trial_id'])}</td><td>{esc(t['phase'])}"
            f"{'/' + esc(t['arm']) if t['arm'] else ''}</td><td>{esc(t['proposal_source'])}</td>"
            f"<td><code>{esc(_params(t['params']))}</code></td><td>{esc(t['status'])}</td>"
            f"<td>{esc(str(t['feasibility'] or '—'))}</td><td>{esc(_fmtv(t['objective']))}</td>"
            f"<td>{esc(_fmtv(t['issued_request_attainment']))}</td><td>{esc(p95)}</td>"
            f"<td>{esc(_fmtv(t['eligible']))}</td><td>{esc(', '.join(t['attempt_ids']))}</td></tr>"
        )
    parts.append(
        "</table><h2>Attempt evidence</h2><table><tr><th>attempt</th><th>trial</th><th>status</th>"
        "<th>quality</th><th>settings read back</th><th>unverifiable settings</th><th>max client lag ms</th>"
        "<th>warnings</th></tr>"
    )
    for a in data["attempts"]:
        parts.append(
            f"<tr><td>{esc(a['attempt_id'])}</td><td>{esc(a['trial_id'])}</td><td>{esc(a['status'])}</td>"
            f"<td>{esc(str(a.get('quality_status') or '—'))}</td>"
            f"<td>{esc(_fmtv(a.get('effective_config_verified')))}</td>"
            f"<td>{esc(', '.join(a.get('unverifiable_settings') or []) or '—')}</td>"
            f"<td>{esc(_fmtv(a.get('client_lag_max_ms')))}</td>"
            f"<td>{len(a.get('metric_warnings') or []) + len(a.get('outcome_warnings') or [])}</td></tr>"
        )
    parts.append("</table><h2>Failures, interruptions and recovery</h2><ul>")
    for a in data["attempts"]:
        if a["status"] in ("failed", "interrupted", "cancelled"):
            parts.append(
                f"<li>{esc(a['attempt_id'])} ({esc(a['trial_id'])}): <b>{esc(a['status'])}</b> "
                f"[{esc(str(a['failure_class']))}] {esc(str(a['failure_message']))}</li>"
            )
    for e in data["notable_events"]:
        parts.append(
            f"<li>event {e['seq']} <code>{esc(e['kind'])}</code> "
            f"<code>{esc(json.dumps(e['payload'], sort_keys=True))}</code></li>"
        )
    parts.append(
        "</ul><h2>Sessions</h2><table><tr><th>session</th><th>started</th><th>ended</th><th>active s</th>"
        "<th>end reason</th></tr>"
    )
    for s in data["sessions"]:
        parts.append(
            f"<tr><td>{esc(s['session_id'])}</td><td>{esc(str(s['started_at']))}</td>"
            f"<td>{esc(str(s['ended_at']))}</td><td>{esc(_fmtv(s['active_seconds']))}</td>"
            f"<td>{esc(str(s['end_reason']))}</td></tr>"
        )
    parts.append(
        "</table><h2>Limitations</h2><ul>" + "".join(f"<li>{esc(x)}</li>" for x in data["limitations"]) + "</ul>"
    )
    prov = data.get("provenance") or {}
    parts.append(f"<h2>Provenance</h2><div class='card'><code>{esc(json.dumps(prov, sort_keys=True))}</code></div>")
    parts.append(
        "<p class='muted'>Generated from saved artifacts only (titan report); check integrity with "
        "<code>titan verify</code>. Hover any mark for its exact value; the tables carry every number.</p>"
    )
    parts.append("</main></body></html>")
    return "".join(parts)


def write_report(run_dir: Path, *, formats: tuple[str, ...] = ("md", "html")) -> dict[str, str]:
    run_dir = Path(run_dir)
    data = build_report_data(run_dir)
    out_dir = run_dir / REPORT_DIR
    fig_dir = out_dir / "figures"
    charts = _charts(data)
    for name, svg in charts.items():
        atomic_write_text(fig_dir / f"{name}.svg", svg)
    atomic_write_json(out_dir / "report_data.json", {"generated_at": utcnow(), "data": data})
    written = {"data": str(out_dir / "report_data.json")}
    if "md" in formats:
        atomic_write_text(out_dir / "report.md", render_markdown(data))
        written["md"] = str(out_dir / "report.md")
    if "html" in formats:
        atomic_write_text(out_dir / "report.html", render_html(data, charts))
        written["html"] = str(out_dir / "report.html")
    return written
