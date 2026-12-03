#!/usr/bin/env python3
"""Replication of the G1 result on fresh workload samples (DECISIONS D17, pre-declared).

For each of four new samples of the G1 workload distribution, measure the single-slot baseline
(parallel 1, ubatch 512) and the configuration G1 selected (parallel 8, ubatch 128) once each with
`titan benchmark`, alternating the order of the two arms from sample to sample. The G1 conclusion
counts as replicated when, on at least three of the four samples, 8 x 128 is feasible and 1 x 512
is infeasible.

Usage (measures live on CPU; run nothing else on the host meanwhile):
    TITAN_ALLOWED_ROOTS=/path/to/titan-external python scripts/replicate_g1.py configs/cpu_llamacpp.yaml runs/g1-replication
The script is rerun-safe: samples already measured are not measured again.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import yaml

SEEDS = [3102, 3103, 3104, 3105]  # the G1 search sample used workload seed 101
ARMS = {"baseline_1x512": {"parallel": 1, "ubatch_size": 512}, "selected_8x128": {"parallel": 8, "ubatch_size": 128}}
MIN_REPLICATED = 3


def realised_rate(run: Path) -> float | None:
    """(n - 1) / span of the scheduled arrival offsets of the measured sample."""
    w = json.loads((run / "workloads" / "search.json").read_text())
    ts = sorted(float(r["scheduled_offset_s"]) for r in w["requests"])
    return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else None


def result(run: Path) -> dict:
    con = sqlite3.connect(Path(run / "study.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        row = con.execute(
            "SELECT status, feasibility, objective_value, aggregate_json FROM trials WHERE phase='search'"
        ).fetchone()
    finally:
        con.close()
    agg = json.loads(row[3]) if row and row[3] else {}
    pooled = agg.get("pooled") or {}
    return {
        "status": row[0] if row else None,
        "feasibility": row[1] if row else None,
        "goodput": row[2] if row else None,
        "attainment": pooled.get("issued_request_attainment"),
        "p95_ttft_ms": ((agg.get("constraints") or {}).get("p95_ttft_ms") or {}).get("value"),
        "counts": pooled.get("counts"),
    }


def main() -> int:
    base_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    base = yaml.safe_load(base_path.read_text())
    out.mkdir(parents=True, exist_ok=True)
    plan = []
    for k, seed in enumerate(SEEDS, start=1):
        order = list(ARMS) if k % 2 == 1 else list(reversed(list(ARMS)))
        for arm in order:
            doc = dict(base)
            doc["study"] = {**base["study"], "name": f"g1-replication-s{seed}-{arm}"}
            doc["workload"] = {**base["workload"], "seed": seed}
            doc["baseline"] = {"label": arm, "params": ARMS[arm], "rationale": f"D17 replication arm on sample {seed}"}
            doc["optimizer"] = {"kind": "random", "seed": 1, "n_initial": 1, "repeats_per_candidate": 1}
            doc["budget"] = {"max_trial_attempts": 2, "max_active_study_seconds": 1800, "max_consecutive_failures": 2}
            cdir = out / "configs"
            cdir.mkdir(exist_ok=True)
            cpath = cdir / f"s{seed}-{arm}.yaml"
            cpath.write_text(yaml.safe_dump(doc, sort_keys=False))
            plan.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "params": ARMS[arm],
                    "config": str(cpath),
                    "run": str(out / f"s{seed}" / arm),
                }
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
        print(item["seed"], item["arm"], "exit", r.returncode, flush=True)
        if r.returncode != 0:
            print(r.stderr[-2000:], file=sys.stderr)
    samples = {}
    for item in plan:
        run = Path(item["run"])
        entry = samples.setdefault(str(item["seed"]), {"arms": {}})
        entry["arms"][item["arm"]] = {**result(run), "run": item["run"]}
        entry["realised_rate_per_s"] = realised_rate(run)
    replicated = 0
    for s in samples.values():
        b, c = s["arms"]["baseline_1x512"], s["arms"]["selected_8x128"]
        s["selected_feasible_and_baseline_infeasible"] = (
            c["feasibility"] == "feasible" and b["feasibility"] == "infeasible"
        )
        s["goodput_ratio_selected_over_baseline"] = (
            (c["goodput"] / b["goodput"]) if (b["goodput"] and c["goodput"]) else None
        )
        replicated += int(s["selected_feasible_and_baseline_infeasible"])
    doc = {
        "rule": "DECISIONS D17: replicated if, on >= 3 of 4 fresh samples, 8 x 128 is feasible and 1 x 512 infeasible",
        "seeds": SEEDS,
        "samples": samples,
        "samples_supporting": replicated,
        "verdict": "replicated" if replicated >= MIN_REPLICATED else "not replicated",
        "note": "descriptive; one measurement per arm and sample; no significance test",
    }
    (out / "replication_results.json").write_text(json.dumps(doc, indent=2))
    print(json.dumps({k: doc[k] for k in ("samples_supporting", "verdict")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
