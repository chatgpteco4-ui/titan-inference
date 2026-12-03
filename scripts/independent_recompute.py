#!/usr/bin/env python3
"""Independent recomputation of TITAN's published numbers from raw request records.

This script deliberately does NOT import titan_inference's metric, aggregation or verification code.
It re-implements the documented definitions (docs/methodology.md § 4-5) from scratch with the Python
standard library, reads only raw artifacts (requests.jsonl, effective_config.json, the AIPerf
summary, the replay dataset), and compares its results with the values TITAN stored. Agreement
means two independent implementations of the written definitions produce the same numbers.

Usage: python scripts/independent_recompute.py [--runs runs] [--out audit_recompute.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from fractions import Fraction
from pathlib import Path

INF = float("inf")


def _ro_uri(db: Path) -> str:
    """Read-only SQLite URI; as_uri() percent-encodes '#', '?' and '%' in the path."""
    return db.resolve().as_uri() + "?mode=ro"


def load_requests(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def ns(x: float) -> float:  # the documented comparison resolution
    return round(x, 9)


def nearest_rank(values: list[float], p: Fraction) -> float | None:
    if not values:
        return None
    v = sorted(values)
    k = max(1, math.ceil(p * len(v)))
    return v[k - 1]


def cohort(reqs: list[dict], ttft_max_s: float | None, e2e_max_s: float | None) -> dict:
    issued = [r for r in reqs if r["status"] != "not_issued"]
    t0 = min(r["issued_offset_s"] for r in issued)
    ends = [r["completed_offset_s"] for r in issued if r.get("completed_offset_s") is not None]
    t_end = max(ends + [max(r["issued_offset_s"] for r in issued)])  # T covers every issue
    duration = ns(t_end - t0)
    q = 0
    ttft_censored: list[float] = []
    tpot: list[float] = []
    for r in issued:
        ok = r["status"] == "succeeded"
        ttft = (
            ns(r["first_content_offset_s"] - r["issued_offset_s"])
            if r.get("first_content_offset_s") is not None
            else None
        )
        e2e = (
            ns(r["completed_offset_s"] - r["issued_offset_s"])
            if ok and r.get("completed_offset_s") is not None
            else None
        )
        good = (
            ok
            and (ttft_max_s is None or (ttft is not None and ttft <= ns(ttft_max_s)))
            and (e2e_max_s is None or (e2e is not None and e2e <= ns(e2e_max_s)))
        )
        q += int(good)
        ttft_censored.append(ttft if (ok and ttft is not None) else INF)
        if ok and (r.get("output_tokens") or 0) >= 2 and r.get("first_content_offset_s") is not None:
            last = r.get("last_content_offset_s") or r["completed_offset_s"]
            tpot.append((last - r["first_content_offset_s"]) / (r["output_tokens"] - 1))
    return {
        "issued": len(issued),
        "scheduled": len(reqs),
        "qualified": q,
        "duration_s": duration,
        "goodput": q / duration if duration > 0 else None,
        "attainment": q / len(issued) if issued else None,
        "ttft_censored": ttft_censored,
        "tpot": tpot,
    }


SUPPORTED_CONSTRAINTS = {"p95_ttft_ms", "issued_request_attainment"}


def pooled(cohorts: list[dict], cons: dict) -> dict:
    unsupported = sorted(k for k, v in cons.items() if v is not None and k not in SUPPORTED_CONSTRAINTS)
    if unsupported:  # fail loudly rather than judge feasibility on a subset of the declared constraints
        raise SystemExit(f"constraints not re-implemented here: {unsupported}")
    q = sum(c["qualified"] for c in cohorts)
    t = sum(c["duration_s"] for c in cohorts)
    n = sum(c["issued"] for c in cohorts)
    unsent = sum(c["scheduled"] - c["issued"] for c in cohorts)
    all_ttft = [x for c in cohorts for x in c["ttft_censored"]]
    p95 = nearest_rank(all_ttft, Fraction(95, 100))
    goodput, attain = q / t, q / n
    ok = unsent == 0
    if cons.get("p95_ttft_ms"):
        ok = ok and p95 is not None and p95 * 1000.0 <= cons["p95_ttft_ms"]["maximum"]
    if cons.get("issued_request_attainment"):
        ok = ok and attain >= cons["issued_request_attainment"]["minimum"]
    return {
        "goodput": goodput,
        "attainment": attain,
        "p95_ttft_ms": None if p95 is None else p95 * 1000.0,
        "feasible": ok,
    }


def slo_limits(eff: dict) -> tuple[float | None, float | None]:
    s = eff["request_slos"]
    t = (s.get("ttft_ms") or {}).get("maximum")
    e = (s.get("end_to_end_ms") or {}).get("maximum")
    return (None if t is None else t / 1000.0), (None if e is None else e / 1000.0)


def rel(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b))


def study_trials(run: Path) -> list[dict]:
    """Recompute every complete trial of a study; compare with the stored trial rows."""
    eff = json.loads((run / "effective_config.json").read_text())
    tmax, emax = slo_limits(eff)
    con = sqlite3.connect(_ro_uri(run / "study.sqlite"), uri=True)
    try:
        trials = con.execute(
            "SELECT trial_id, phase, params_json, status, feasibility, objective_value FROM trials ORDER BY seq"
        ).fetchall()
        atts = con.execute(
            "SELECT trial_id, status, requests_path FROM attempts WHERE status='succeeded' ORDER BY seq"
        ).fetchall()
    finally:
        con.close()
    out = []
    for tid, phase, params, status, feas, obj in trials:
        paths = [p for (t, _s, p) in atts if t == tid and p]
        if status != "complete" or not paths or not all((run / p).is_file() for p in paths):
            continue
        cs = [cohort(load_requests(run / p), tmax, emax) for p in paths]
        pr = pooled(cs, eff["constraints"])
        out.append(
            {
                "trial": tid,
                "phase": phase,
                "params": json.loads(params),
                "stored_goodput": obj,
                "independent_goodput": pr["goodput"],
                "rel_diff": rel(obj, pr["goodput"]),
                "stored_feasible": feas == "feasible",
                "independent_feasible": pr["feasible"],
                "independent_attainment": pr["attainment"],
                "independent_p95_ttft_ms": pr["p95_ttft_ms"],
                "tpot_p50_ms": (
                    nearest_rank([x for c in cs for x in c["tpot"]], Fraction(1, 2)) * 1000.0
                    if any(c["tpot"] for c in cs)
                    else None
                ),
            }
        )
    return out


def aiperf_crosscheck(run: Path) -> dict:
    """TITAN's goodput/duration from AIPerf records vs AIPerf's own summary, recomputed independently."""
    eff = json.loads((run / "effective_config.json").read_text())
    tmax, emax = slo_limits(eff)
    a = next(iter(sorted(run.glob("attempts/*/requests.jsonl"))))
    c = cohort(load_requests(a), tmax, emax)
    summary = json.loads(next(iter(sorted(run.glob("attempts/*/aiperf/**/profile_export_aiperf.json")))).read_text())
    ttft = sorted(x for x in c["ttft_censored"] if x != INF)

    def linear(p: float) -> float:  # numpy's default percentile definition
        h = (len(ttft) - 1) * p
        lo = math.floor(h)
        return (ttft[lo] + (h - lo) * (ttft[min(lo + 1, len(ttft) - 1)] - ttft[lo])) * 1000.0

    return {
        "independent_goodput": c["goodput"],
        "aiperf_goodput": summary["goodput"]["avg"],
        "goodput_rel_diff": rel(c["goodput"], summary["goodput"]["avg"]),
        "independent_duration_s": c["duration_s"],
        "aiperf_duration_s": summary["benchmark_duration"]["avg"],
        "qualified": c["qualified"],
        "aiperf_good_requests": summary["good_request_count"]["avg"],
        "linear_p95_ttft_ms": linear(0.95),
        "aiperf_p95_ttft_ms": summary["time_to_first_token"]["p95"],
    }


def _key(params: dict) -> str:
    return json.dumps(params, sort_keys=True)


def _transfer_inputs(run: Path) -> dict:
    """The transfer study's declared settings and its replay dataset (inputs, not results).

    The SLO limits and constraints are read from the recorded grid studies' effective configurations
    (evidence), never from the source tree: every grid must declare the same ones.
    """
    manifest = json.loads((run / "transfer_manifest.json").read_text())
    cfg = manifest["config"]
    declared = {}
    for grid in sorted((run / "grids").iterdir()):
        eff_path = grid / "effective_config.json"
        if eff_path.is_file():
            eff = json.loads(eff_path.read_text())
            declared[grid.name] = {"request_slos": eff["request_slos"], "constraints": eff["constraints"]}
    if not declared:
        raise SystemExit(f"{run}: no grid effective_config.json found")
    if len({json.dumps(v, sort_keys=True) for v in declared.values()}) != 1:
        raise SystemExit(f"{run}: the grid studies declare different SLOs or constraints")
    base = next(iter(declared.values()))
    tmax, emax = slo_limits(base)
    return {
        "cfg": cfg,
        "base": base,
        "tmax": tmax,
        "emax": emax,
        "replay": json.loads((run / "replay.json").read_text()),
        # task -> workload checksum: identifiers that link the grid observations to their task
        "checksums": {
            t: v["workload_checksum"] for t, v in json.loads((run / "reference_tables.json").read_text()).items()
        },
    }


def _independent_tables(inp: dict) -> dict:
    """Per task: every configuration's pooled goodput/feasibility over its grid repetitions."""
    repeats = int(inp["cfg"]["grid"]["repeats"])
    tables = {}
    for task, checksum in inp["checksums"].items():
        by_cfg: dict[str, list[dict]] = {}
        for o in inp["replay"]["observations"]:
            if o["workload_checksum"] == checksum and o["phase"] == "search" and o["execution_status"] == "succeeded":
                by_cfg.setdefault(_key(o["params"]), []).append(cohort(o["requests"], inp["tmax"], inp["emax"]))
        configs = {}
        for k, cohorts in by_cfg.items():
            r = pooled(cohorts, inp["base"]["constraints"])
            r["feasible"] = r["feasible"] and len(cohorts) >= repeats  # every declared repetition executed
            configs[k] = r
        feas = {k: v["goodput"] for k, v in configs.items() if v["feasible"]}
        tables[task] = {"configs": configs, "best": max(feas.values()) if feas else None, "feasible": feas}
    return tables


def transfer_reference(run: Path, fraction: float = 0.95) -> dict:
    """Best feasible pooled goodput per workload, recomputed from the replay dataset."""
    inp = _transfer_inputs(run)
    stored = json.loads((run / "reference_tables.json").read_text())
    out = {}
    for task, t in _independent_tables(inp).items():
        best = t["best"]
        out[task] = {
            "stored_reference": stored[task]["reference"],
            "independent_reference": best,
            "rel_diff": rel(stored[task]["reference"], best),
            "stored_n_feasible": stored[task]["n_feasible"],
            "independent_n_feasible": len(t["feasible"]),
            "independent_reaching_target": sum(1 for v in t["feasible"].values() if best and v >= fraction * best),
        }
    return out


def transfer_campaigns(run: Path) -> dict:
    """Re-score every replayed campaign independently.

    Each campaign attempt's saved outcome names the grid observation it replayed (source study and
    attempt). That observation's goodput and feasibility are recomputed here from its raw request
    records; the campaign's incumbent sequence is rebuilt from those values (best eligible observation
    so far; the first wins ties); and each incumbent is scored against the independently recomputed
    reference table. Only the order of proposals is taken from the campaign databases: it is the
    optimiser's decision, an input to this check rather than a result of it.
    """
    inp = _transfer_inputs(run)
    tables = _independent_tables(inp)
    fraction = float(inp["cfg"]["target"]["fraction_of_reference"])
    budget = int(inp["cfg"]["campaign"]["max_trial_attempts"])
    by_source = {(o["source_study_id"], o["source_attempt_id"]): o for o in inp["replay"]["observations"]}
    stored = json.loads((run / "transfer_results.json").read_text())
    trials_compared, worst, verdicts, att_mismatch = 0, 0.0, [], []
    per_target: dict = {}
    for task in sorted(tables):
        table, ref = tables[task], tables[task]["best"]
        per_target[task] = {}
        for mdir in sorted((run / "campaigns" / task).iterdir()):
            stored_by_seed = {c["seed"]: c for c in stored["campaigns"][task][mdir.name]}
            capped = []
            for cdir in sorted(mdir.iterdir(), key=lambda p: int(p.name.lstrip("s"))):
                eff = json.loads((cdir / "effective_config.json").read_text())
                reps = int(eff["optimizer"]["repeats_per_candidate"])
                con = sqlite3.connect(_ro_uri(cdir / "study.sqlite"), uri=True)
                try:
                    trials = con.execute(
                        "SELECT trial_id, params_json, feasibility, objective_value FROM trials "
                        "WHERE phase='search' ORDER BY seq"
                    ).fetchall()
                    atts = con.execute(
                        "SELECT trial_id, consumed, status, outcome_path FROM attempts ORDER BY seq"
                    ).fetchall()
                finally:
                    con.close()
                cum, best, best_key, to_target = 0, None, None, None
                for tid, params_json, s_feas, s_obj in trials:
                    mine = [a for a in atts if a[0] == tid]
                    cum += sum(int(a[1]) for a in mine)
                    cohorts, quality_ok = [], True
                    for _t, _c, status, opath in mine:
                        if status != "succeeded":
                            continue
                        env = json.loads((cdir / opath).read_text())["outcome"]["environment"]
                        obs = by_source[(env["source_study_id"], env["source_attempt_id"])]
                        quality_ok = quality_ok and (obs.get("quality") or {}).get("status") != "failed"
                        cohorts.append(cohort(obs["requests"], inp["tmax"], inp["emax"]))
                    res = pooled(cohorts, inp["base"]["constraints"]) if cohorts else None
                    if res is not None and len(cohorts) >= reps:
                        trials_compared += 1
                        d = rel(s_obj, res["goodput"])
                        worst = max(worst, d if d is not None else 0.0)
                        if (s_feas == "feasible") != res["feasible"]:
                            verdicts.append(f"{cdir.relative_to(run)}:{tid}")
                        eligible = res["feasible"] and quality_ok
                        if eligible and (best is None or res["goodput"] > best):
                            best, best_key = res["goodput"], _key(json.loads(params_json))
                    truth = table["configs"].get(best_key) if best_key else None
                    if to_target is None and ref and truth and truth["feasible"] and truth["goodput"] >= fraction * ref:
                        to_target = cum
                seed = int(eff["optimizer"]["seed"])
                if stored_by_seed[seed]["attempts_to_target"] != to_target:
                    att_mismatch.append(f"{cdir.relative_to(run)}: stored {stored_by_seed[seed]['attempts_to_target']}")
                capped.append(to_target if to_target is not None else budget + 1)
            per_target[task][mdir.name] = sum(capped) / len(capped)
    methods = sorted({m for t in per_target.values() for m in t})
    overall = {m: sum(per_target[t][m] for t in per_target) / len(per_target) for m in methods}
    stored_overall = {
        m: v["equal_weight_mean_attempts_to_target_capped"] for m, v in stored["analysis"]["overall"].items()
    }
    return {
        "campaigns": sum(len(list((run / "campaigns" / t).glob("*/s*"))) for t in tables),
        "trials_compared": trials_compared,
        "max_relative_difference_observed_goodput": worst,
        "feasibility_mismatches": verdicts,
        "attempts_to_target_mismatches": att_mismatch,
        "per_target_capped_mean_attempts_to_target": per_target,
        "independent_equal_weight_mean": overall,
        "stored_equal_weight_mean": stored_overall,
        "equal_weight_mean_rel_diff": {m: rel(stored_overall.get(m), overall[m]) for m in methods},
        "budget": budget,
        "target_fraction": fraction,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    r = args.runs
    result: dict = {"implementation": "independent stdlib re-implementation; titan_inference metrics not imported"}
    result["g1"] = study_trials(r / "cpu-llamacpp-g1")
    result["aiperf_crosscheck"] = aiperf_crosscheck(r / "cpu-aiperf-crosscheck")
    result["transfer_reference"] = transfer_reference(r / "transfer-cpu")
    result["transfer_campaigns"] = transfer_campaigns(r / "transfer-cpu")
    result["transfer_confirmation"] = {
        f"{d.parent.name}/{d.name}": study_trials(d)
        for d in sorted((r / "transfer-cpu-confirm").glob("*/*"))
        if (d / "study.sqlite").is_file()
    }
    # D17: the pre-declared replication of G1 on fresh samples (absent from evidence older than v0.1.0)
    result["g1_replication"] = {
        f"{d.parent.name}/{d.name}": study_trials(d)
        for d in sorted((r / "g1-replication").glob("s*/*"))
        if (d / "study.sqlite").is_file()
    }
    per_study = {**result["transfer_confirmation"], **result["g1_replication"]}
    diffs = [t["rel_diff"] for t in result["g1"] if t["rel_diff"] is not None]
    diffs += [t["rel_diff"] for v in per_study.values() for t in v if t["rel_diff"] is not None]
    diffs += [v["rel_diff"] for v in result["transfer_reference"].values() if v["rel_diff"] is not None]
    verdict_mismatch = [t["trial"] for t in result["g1"] if t["stored_feasible"] != t["independent_feasible"]] + [
        f"{k}:{t['trial']}"
        for k, v in per_study.items()
        for t in v
        if t["stored_feasible"] != t["independent_feasible"]
    ]
    tc = result["transfer_campaigns"]
    diffs += [v for v in tc["equal_weight_mean_rel_diff"].values() if v is not None]
    diffs.append(tc["max_relative_difference_observed_goodput"])
    verdict_mismatch += tc["feasibility_mismatches"]
    result["summary"] = {
        "values_compared": len(diffs),
        "max_relative_difference": max(diffs) if diffs else None,
        "feasibility_mismatches": verdict_mismatch,
        "campaigns_rescored": tc["campaigns"],
        "campaign_trials_recomputed": tc["trials_compared"],
        "attempts_to_target_mismatches": tc["attempts_to_target_mismatches"],
    }
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(text)
    print(json.dumps(result["summary"], indent=2))
    ok = not verdict_mismatch and not tc["attempts_to_target_mismatches"] and (not diffs or max(diffs) < 1e-9)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
