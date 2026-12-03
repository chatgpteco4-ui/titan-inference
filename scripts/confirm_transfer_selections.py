#!/usr/bin/env python3
"""Live confirmation of transfer selections on fresh workload samples (DECISIONS D16).

For each held-out workload of a finished transfer study, measure with `titan benchmark` (two
repetitions, fresh sample = workload seed + SEED_OFFSET): the nearest-workload warm start's first
proposal and the workload's grid-reference configuration (if different). Then judge per workload:
confirmed iff the warm-start configuration is feasible and reaches >= 95 % of the reference
configuration's pooled goodput on the same fresh sample.

Usage: TITAN_ALLOWED_ROOTS=... python scripts/confirm_transfer_selections.py runs/transfer-cpu runs/transfer-cpu-confirm
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import yaml

SEED_OFFSET = 1000
FRACTION = 0.95


def first_warm_start(run: Path, target: str) -> dict:
    con = sqlite3.connect(
        Path(run / "campaigns" / target / "transfer_nearest" / "s1" / "study.sqlite").resolve().as_uri() + "?mode=ro",
        uri=True,
    )
    try:
        params, source = con.execute(
            "SELECT params_json, proposal_source FROM trials WHERE phase='search' ORDER BY seq LIMIT 1"
        ).fetchone()
    finally:
        con.close()
    assert source == "transfer_warm_start", source
    return json.loads(params)


def main() -> int:
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    manifest = json.loads((run / "transfer_manifest.json").read_text())
    study_doc = manifest["config"]
    base = yaml.safe_load(Path(study_doc["base_config"]).read_text())
    tables = json.loads((run / "reference_tables.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    plan = []
    for task in study_doc["tasks"]:
        tid = task["task_id"]
        ref = tables[tid]
        ref_params = next(v["params"] for v in ref["configs"].values() if v["objective"] == ref["reference"])
        warm = first_warm_start(run, tid)
        arms = [("warm_start", warm)] + ([("reference", ref_params)] if ref_params != warm else [])
        for label, params in arms:
            wl = dict(task["workload"])
            wl["seed"] = int(wl["seed"]) + SEED_OFFSET
            doc = dict(base)
            doc["study"] = {**base["study"], "name": f"confirm-{tid}-{label}"}
            doc["workload"] = wl
            doc["baseline"] = {"label": f"{label}", "params": params, "rationale": f"D16 {label} arm for {tid}"}
            doc["optimizer"] = {"kind": "random", "seed": 1, "n_initial": 1, "repeats_per_candidate": 2}
            doc["budget"] = {"max_trial_attempts": 4, "max_active_study_seconds": 1800, "max_consecutive_failures": 4}
            cdir = out / "configs"
            cdir.mkdir(exist_ok=True)
            cpath = cdir / f"{tid}-{label}.yaml"
            cpath.write_text(yaml.safe_dump(doc, sort_keys=False))
            plan.append(
                {"target": tid, "arm": label, "params": params, "config": str(cpath), "run": str(out / tid / label)}
            )
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    for item in plan:
        if (Path(item["run"]) / "study.sqlite").is_file():
            continue  # already measured (rerun-safe)
        Path(item["run"]).parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "titan_inference.cli",
            "benchmark",
            "--config",
            item["config"],
            "--output",
            item["run"],
            "--json",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, check=False)
        print(item["target"], item["arm"], item["params"], "exit", r.returncode, flush=True)
        if r.returncode != 0:
            print(r.stderr[-2000:], file=sys.stderr)
    results = {}
    for item in plan:
        con = sqlite3.connect(Path(Path(item["run"]) / "study.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
        try:
            row = con.execute(
                "SELECT feasibility, objective_value, aggregate_json FROM trials WHERE phase='search'"
            ).fetchone()
        finally:
            con.close()
        agg = json.loads(row[2]) if row and row[2] else {}
        results.setdefault(item["target"], {})[item["arm"]] = {
            "params": item["params"],
            "feasibility": row[0] if row else None,
            "goodput": row[1] if row else None,
            "attainment": (agg.get("pooled") or {}).get("issued_request_attainment"),
            "p95_ttft_ms": ((agg.get("constraints") or {}).get("p95_ttft_ms") or {}).get("value"),
            "run": item["run"],
        }
    verdicts = {}
    for tid, arms in results.items():
        w, ref = arms["warm_start"], arms.get("reference", arms["warm_start"])
        ok = (
            w["feasibility"] == "feasible"
            and w["goodput"] is not None
            and ref["goodput"]
            and (w["goodput"] >= FRACTION * ref["goodput"])
        )
        verdicts[tid] = {
            "confirmed": bool(ok),
            "ratio_warm_over_reference": (w["goodput"] / ref["goodput"]) if (w["goodput"] and ref["goodput"]) else None,
            "same_configuration": "reference" not in arms,
        }
    doc = {
        "rule": "DECISIONS D16",
        "seed_offset": SEED_OFFSET,
        "fraction": FRACTION,
        "results": results,
        "verdicts": verdicts,
        "confirmed": sum(v["confirmed"] for v in verdicts.values()),
        "targets": len(verdicts),
    }
    (out / "confirmation_results.json").write_text(json.dumps(doc, indent=2))
    print(json.dumps(verdicts, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
