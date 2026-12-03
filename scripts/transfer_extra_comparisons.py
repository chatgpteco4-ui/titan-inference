#!/usr/bin/env python3
"""Pre-declared extra comparisons for a finished transfer study (read-only post-processing).

DECISIONS.md D14 declared, before the measured transfer results existed, that
``transfer_nearest − random`` would be reported next to the harness's built-in comparisons, and
that the study would be called *uninformative* if most grid configurations already reach the
target. This script computes exactly that from ``transfer_results.json`` and
``reference_tables.json`` with the harness's own bootstrap, and writes
``extra_comparisons.json`` next to them. It never re-runs or alters a campaign.

Usage: python scripts/transfer_extra_comparisons.py runs/transfer-cpu [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from titan_inference.canonical import atomic_write_json, read_json
from titan_inference.stats import bootstrap_mean_ci, mean

PAIRS = (
    ("transfer_nearest", "random"),
    ("transfer_nearest", "tpe"),
    ("transfer_nearest", "transfer_random_sources"),
    ("transfer_random_sources", "random"),
    ("tpe", "random"),
)


def _capped(c: dict, budget: int) -> int:
    return c["attempts_to_target"] if c["attempts_to_target"] is not None else budget + 1


def compute(run: Path, n_boot: int = 10_000) -> dict:
    res = read_json(run / "transfer_results.json")
    tables = read_json(run / "reference_tables.json")
    analysis, camps = res["analysis"], res["campaigns"]
    budget = analysis["budget"]
    frac = analysis["target_fraction"]
    out: dict = {"budget": budget, "target_fraction": frac, "per_target": {}, "overall": {}}
    for tid, by_method in camps.items():
        table = tables[tid]
        ref = table["reference"]
        at_target = sorted(
            k
            for k, v in table["configs"].items()
            if v["feasible"] and v["objective"] is not None and ref and v["objective"] >= frac * ref
        )
        row: dict = {
            "space_size": table["space_size"],
            "n_feasible": table["n_feasible"],
            "n_configs_reaching_target": len(at_target),
            "fraction_reaching_target": len(at_target) / table["space_size"] if table["space_size"] else None,
            # first success when drawing distinct configurations uniformly without replacement: (N+1)/(K+1);
            # an idealised yardstick (it ignores replay noise in incumbent selection)
            "uniform_draw_expected_attempts": (
                (table["space_size"] + 1) / (len(at_target) + 1) if at_target and table["space_size"] else None
            ),
            "capped_mean_attempts_to_target": {
                m: mean([_capped(c, budget) for c in cs]) for m, cs in by_method.items()
            },
            "comparisons": {},
        }
        for a, b in PAIRS:
            if a not in by_method or b not in by_method:
                continue
            pa = {c["seed"]: c for c in by_method[a]}
            pb = {c["seed"]: c for c in by_method[b]}
            seeds = sorted(set(pa) & set(pb))
            tt = [_capped(pa[s], budget) - _capped(pb[s], budget) for s in seeds]
            nf = [pa[s]["normalized_final"] - pb[s]["normalized_final"] for s in seeds]
            td, tlo, thi = bootstrap_mean_ci(tt, n_boot=n_boot, seed=13)
            nd, nlo, nhi = bootstrap_mean_ci(nf, n_boot=n_boot, seed=11)
            row["comparisons"][f"{a}_minus_{b}"] = {
                "paired_seeds": len(seeds),
                "attempts_to_target_diff_capped": td,
                "ci95": [tlo, thi],
                "ci_excludes_zero": tlo is not None and (tlo > 0 or thi < 0),
                "normalized_final_diff": nd,
                "normalized_final_diff_ci95": [nlo, nhi],
            }
        out["per_target"][tid] = row
    methods = sorted({m for r in out["per_target"].values() for m in r["capped_mean_attempts_to_target"]})
    out["overall"]["equal_weight_capped_mean_attempts_to_target"] = {
        m: mean([r["capped_mean_attempts_to_target"][m] for r in out["per_target"].values()]) for m in methods
    }
    out["overall"]["mean_fraction_of_grid_reaching_target"] = mean(
        [r["fraction_reaching_target"] for r in out["per_target"].values() if r["fraction_reaching_target"] is not None]
    )
    for a, b in PAIRS:
        key = f"{a}_minus_{b}"
        rows = [r["comparisons"][key] for r in out["per_target"].values() if key in r["comparisons"]]
        out["overall"][key] = {
            "targets": len(rows),
            "targets_with_ci_excluding_zero_in_favour_of_a": sum(
                1 for r in rows if r["ci_excludes_zero"] and r["attempts_to_target_diff_capped"] < 0
            ),
            "targets_with_ci_excluding_zero_against_a": sum(
                1 for r in rows if r["ci_excludes_zero"] and r["attempts_to_target_diff_capped"] > 0
            ),
        }
    out["note"] = (
        "Paired by seed; attempts-to-target capped at budget+1; percentile bootstrap over campaigns "
        f"({n_boot} resamples). Pre-declared in project_state/DECISIONS.md D14."
    )
    return out


def heldout_sensitivity(run: Path) -> dict:
    """Post-hoc sensitivity analysis (added after review, NOT pre-declared in D14).

    The harness scores a selection by its pooled reference value, which includes the repetition that
    selected it. Here each incumbent is instead scored only by the recorded repetition(s) the campaign did
    *not* observe for it, so the score is independent of the selecting observation. Attempts-to-target is
    recomputed with that held-out truth (missed = budget + 1).
    """
    import sqlite3

    from titan_inference.config import load_config
    from titan_inference.metrics import aggregate_candidate
    from titan_inference.records import RequestRecord
    from titan_inference.searchspace import candidate_id

    manifest = read_json(run / "transfer_manifest.json")
    cfg_doc = manifest["config"]
    import yaml

    base = yaml.safe_load(Path(cfg_doc["base_config"]).read_text(encoding="utf-8"))
    replay = read_json(run / "replay.json")
    tables = read_json(run / "reference_tables.json")
    res = read_json(run / "transfer_results.json")
    budget = res["analysis"]["budget"]
    frac = res["analysis"]["target_fraction"]
    by_key: dict = {}
    for o in replay["observations"]:
        if o["phase"] == "search" and o["execution_status"] == "succeeded":
            by_key.setdefault((candidate_id(o["params"]), o["workload_checksum"]), []).append(o)
    tasks = {t["task_id"]: t for t in cfg_doc["tasks"]}
    out: dict = {"per_target": {}, "note": heldout_sensitivity.__doc__.split("\n\n")[0].strip()}
    for tid, by_method in res["campaigns"].items():
        loaded = load_config(document={**base, "workload": tasks[tid]["workload"], "baseline": None}, check_paths=False)
        cfg = loaded.config
        checksum = tables[tid]["workload_checksum"]
        ref = tables[tid]["reference"]
        cache: dict = {}

        def heldout(cid: str, seen: frozenset, cache=cache, checksum=checksum, cfg=cfg) -> tuple[bool, float | None]:
            key = (cid, tuple(sorted(seen)))
            if key not in cache:
                rest = [o for o in by_key.get((cid, checksum), []) if o["source_attempt_id"] not in seen]
                if not rest:
                    cache[key] = (False, None)
                else:
                    recs = [[RequestRecord.from_dict(r) for r in o["requests"]] for o in rest]
                    agg = aggregate_candidate(
                        recs, cfg.request_slos, cfg.constraints, executed_all=True, required_repetitions=len(rest)
                    )
                    cache[key] = (agg["feasibility"] == "feasible", agg["pooled"].get(cfg.study.objective))
            return cache[key]

        rows = {}
        for method, camps in by_method.items():
            finals, tts = [], []
            for c in camps:
                cdir = Path(c["run"])
                con = sqlite3.connect(Path(cdir / "study.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
                try:
                    trials = con.execute(
                        "SELECT trial_id, candidate_id, eligible, objective_value FROM trials "
                        "WHERE phase='search' ORDER BY seq"
                    ).fetchall()
                    atts = con.execute(
                        "SELECT trial_id, consumed, status, outcome_path FROM attempts ORDER BY seq"
                    ).fetchall()
                finally:
                    con.close()
                seen_by_cid: dict = {}
                consumed: dict = {}
                for t_id, cons, st, opath in atts:
                    consumed[t_id] = consumed.get(t_id, 0) + (1 if cons else 0)
                    if st == "succeeded" and opath:
                        env = read_json(cdir / opath)["outcome"]["environment"]
                        cid = next(t[1] for t in trials if t[0] == t_id)
                        seen_by_cid.setdefault(cid, set()).add(env["source_attempt_id"])
                cum, best, best_cid, to_target = 0, None, None, None
                for t_id, cid, elig, obj in trials:
                    cum += consumed.get(t_id, 0)
                    if elig and obj is not None and (best is None or obj > best):
                        best, best_cid = obj, cid
                    if best_cid and to_target is None and ref:
                        ok, val = heldout(best_cid, frozenset(seen_by_cid.get(best_cid, set())))
                        if ok and val is not None and val >= frac * ref:
                            to_target = cum
                ok, val = heldout(best_cid, frozenset(seen_by_cid.get(best_cid, set()))) if best_cid else (False, None)
                finals.append((val / ref) if (ok and val is not None and ref) else 0.0)
                tts.append(to_target if to_target is not None else budget + 1)
            rows[method] = {
                "mean_heldout_normalized_final": mean(finals),
                "capped_mean_attempts_to_target_heldout": mean(tts),
                "successes": sum(1 for x in tts if x <= budget),
                "campaigns": len(tts),
            }
        out["per_target"][tid] = rows
    methods = sorted({m for r in out["per_target"].values() for m in r})
    out["overall_capped_mean_attempts_to_target_heldout"] = {
        m: mean([r[m]["capped_mean_attempts_to_target_heldout"] for r in out["per_target"].values() if m in r])
        for m in methods
    }
    return out


def _write_chart(run: Path, out: dict) -> None:
    """Capped mean attempts-to-target per held-out workload (lower is better), four methods in fixed order."""
    from titan_inference import svgplot

    shown = ["random", "tpe", "transfer_nearest", "transfer_random_sources"]
    targets = list(out["per_target"])
    series = [
        (m, [out["per_target"][t]["capped_mean_attempts_to_target"].get(m) for t in targets])
        for m in shown
        if any(m in out["per_target"][t]["capped_mean_attempts_to_target"] for t in targets)
    ]
    svg = svgplot.grouped_bars(
        targets,
        series,
        title="Attempts until the target is reached (held-out workload, replayed over measured grids)",
        subtitle=(
            f"mean over seeds; target {out['target_fraction']:.0%} of the grid's best feasible goodput; "
            f"campaigns that miss count as {out['budget'] + 1} (budget + 1); lower is better"
        ),
        y_label="attempts to target (capped)",
    )
    (run / "attempts_to_target.svg").write_text(svg, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="transfer-study output directory")
    ap.add_argument("--json", action="store_true", help="print the JSON document")
    args = ap.parse_args()
    if not (args.run / "transfer_results.json").is_file():
        print(f"{args.run}: no transfer_results.json (is the study finished?)", file=sys.stderr)
        return 1
    out = compute(args.run)
    out["heldout_repetition_sensitivity"] = heldout_sensitivity(args.run)
    atomic_write_json(args.run / "extra_comparisons.json", out)
    _write_chart(args.run, out)
    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    print(f"budget {out['budget']}, target {out['target_fraction']:.0%} of the grid's best feasible value")
    for tid, r in out["per_target"].items():
        means = ", ".join(f"{m} {v:.2f}" for m, v in sorted(r["capped_mean_attempts_to_target"].items()))
        ideal = r["uniform_draw_expected_attempts"]
        print(
            f"\n{tid}: {r['n_configs_reaching_target']}/{r['space_size']} configurations reach the target"
            + (f" (uniform draws need {ideal:.2f} on average)" if ideal else "")
        )
        print(f"  capped mean attempts-to-target: {means}")
        for k, c in r["comparisons"].items():
            lo, hi = c["ci95"]
            ci = "n/a" if lo is None else f"[{lo:+.2f}, {hi:+.2f}]"
            print(f"  {k:45s} {c['attempts_to_target_diff_capped']:+.2f} {ci}")
    print("\noverall:", json.dumps(out["overall"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
