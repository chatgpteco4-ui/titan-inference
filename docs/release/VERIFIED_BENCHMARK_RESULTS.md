# Verified benchmark results — titan-inference v0.1.0

**Scope of this page.** Only numbers re-verified during the final release audit (2026-12-03)
appear here. Each was checked in two independent ways:

1. **`titan verify`** on the saved study: it recomputes metrics, aggregates, eligibility, the
   budget ledger, the confirmation verdict and the report data from raw artifacts. All 677 studies in the evidence archive pass, with 0 failures
   (`runs/audit/verify_sweep.json`).
2. **`scripts/independent_recompute.py`**, a standard-library re-implementation of the written
   metric definitions that imports no TITAN code. It reads raw `requests.jsonl` records,
   `effective_config.json`, the AIPerf summary, the replay dataset and the order of proposals in
   the campaign databases, and compares its results with the stored values: **maximum relative
   difference 0.0 over 36 compared values (including the eight D17 replication studies), no
   feasibility mismatch, and identical attempts-to-target for all 400 replayed campaigns**
   (`runs/audit/independent_recompute.json`). It reads SLOs from the recorded studies, not from
   the source tree, and runs from any working directory.
   Changing the target rule (95 % → 99.9 %) makes 288 campaigns disagree, so the comparison
   discriminates.

**Hardware and software behind every measured number:** one cloud VM with 2 vCPUs (Intel Xeon @
2.30 GHz) and 8,023 MiB of RAM, **no GPU**; llama.cpp `llama-server` 1.1.0-dev (commit `32da68d`,
CPU build); SmolLM2-135M-Instruct Q8_0 (SHA-256 verified at preflight); one server thread pinned to
one core, the load generator pinned to the other. **Nothing here is a GPU result, and nothing here
predicts GPU performance.**

## 1. Budgeted search with independent confirmation (`runs/cpu-llamacpp-g1`)

Workload: 48 streamed requests, Poisson arrivals at a nominal 1.0 req/s (realised 1.274 req/s on
the search sample and 1.120 req/s on the confirmation sample), 60 % short and 40 % long prompts.
Per-request SLOs: TTFT ≤ 2 s and end-to-end ≤ 8 s. Feasible = pooled p95 TTFT (failures counted as
+∞) ≤ 2 s and ≥ 90 % of issued requests within SLO. Budget 14 attempts (4 reserved for
confirmation), TPE with seed 5. Search stopped on the attempt budget. `titan verify`: 11/11 checks.

| Configuration (slots × ubatch) | Goodput (req/s), stored = independent | Requests within SLO | p95 TTFT (ms) | Median TPOT (ms) | Feasible (both) |
|---|---|---|---|---|---|
| 1 × 512 (baseline) | 0.260993 | 12/48 | 8578.6 | 17.3 | no |
| 1 × 128 | 0.344612 | 15/48 | 6520.8 | 14.7 | no |
| 2 × 32 | 0.392992 | 16/48 | 4624.7 | 29.3 | no |
| 2 × 64 | 0.984504 | 38/48 | 2855.1 | 25.2 | no |
| 2 × 128 | 0.799452 | 32/48 | 3509.8 | 29.2 | no |
| 2 × 512 | 0.908663 | 36/48 | 3030.6 | 29.9 | no |
| 4 × 128 | 1.234346 | 47/48 | 1673.1 | 40.2 | yes |
| 4 × 512 | 1.250704 | 47/48 | 1867.3 | 42.7 | yes |
| 8 × 32 | 1.252279 | 48/48 | 1690.7 | 70.1 | yes |
| **8 × 128 (selected)** | **1.254485** | 48/48 | 1657.0 | 60.8 | yes |

**Confirmation on a fresh workload sample** (two runs per arm, interleaved): selected 8 × 128 →
1.086247 req/s, 96/96 within SLO, pooled p95 TTFT 783.0 ms, **feasible**; baseline 1 × 512 →
0.734516 req/s, 67/96 within SLO, p95 3191.6 ms, **infeasible**. Stored verdict
`confirmed_baseline_infeasible`, re-derived identically by `titan verify`.

Reading limits: the baseline is a single-slot server, **not** llama.cpp's own default (at this
commit `--parallel -1`, which resolves to four slots with a unified KV cache and was not measured).
Every search attempt offered the same 48 requests over 36.892 s, which caps goodput at
1.3011 req/s for any server; the four feasible configurations lie within 1.6 % of each other, so
the choice among them carries no information. **The verdict did not replicate** under the rule
pre-declared in D17 (§ 5 below). Goodput values from different workload samples are not comparable (each is bounded by
its sample's arrival rate). Overloaded configurations varied by up to 2.7× between this study and
an earlier run of the same protocol, while feasible ones reproduced within 6 %
([evidence § E2](../evidence.md)).

## 2. Measurement cross-check with AIPerf 0.14.0 (`runs/cpu-aiperf-crosscheck`)

AIPerf replayed the same 48-request schedule (`--fixed-schedule`) against the selected
configuration.

| Quantity | Independent recomputation from AIPerf's per-request export | AIPerf's own summary |
|---|---|---|
| requests within SLO | 48 of 48 | 48 |
| duration | 38.207321 s | 38.207186 s |
| goodput | 1.2563037 req/s | 1.2562131 req/s (relative difference 7.2 × 10⁻⁵) |
| p95 TTFT, linear interpolation | 1111.2235 ms | 1111.2235 ms (identical) |

TITAN reports nearest-rank percentiles (p95 1114.1 ms); the difference from AIPerf's 1111.2 ms is
the quantile definition only. The goodput difference comes from the schedule origin, which TITAN
reconstructs because AIPerf's per-request export does not include it. `titan verify`: 11/11.

## 3. Workload-transfer study (`runs/transfer-cpu`: grids measured, campaigns replayed)

Four workloads, each measured live on the full 16-configuration grid twice (128 attempts, all
succeeded). Reference = best feasible pooled goodput per workload, recomputed independently from
`replay.json` and identical to the stored tables:

| Workload | Reference (req/s) | Feasible configurations | Configurations ≥ 95 % of reference |
|---|---|---|---|
| chat-short | 1.2581925 | 12 / 16 | 12 |
| rag-long | 0.7609788 | 4 / 16 | 4 |
| gen-long | 0.7777315 | 8 / 16 | 7 |
| mixed | 0.9310649 | 8 / 16 | 7 |

Campaigns: leave one workload out; 5 methods × 20 seeds × 4 held-out workloads = 400 campaigns
replaying the measured grids with a 6-attempt budget. **Mean measured attempts to reach 95 % of the
reference** (misses count as 7; equal weight over the four workloads), re-scored independently for
every campaign from the 2,400 replayed observations:

| Method | chat-short | rag-long | gen-long | mixed | Equal-weight mean |
|---|---|---|---|---|---|
| random search | 1.05 | 4.05 | 1.65 | 1.65 | **2.10** |
| TPE (79 % of adaptive proposals were the nearest-unvisited fallback) | 1.05 | 4.00 | 1.90 | 1.85 | **2.20** |
| warm start, nearest workload | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** |
| warm start, random source workload | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** |
| warm start, nearest + out-of-distribution guard | 1.00 | 1.00 | 1.90 | 1.85 | **1.44** |
| *fixed first guess 8 × 512, no history (computed post hoc from the grids, not a replayed arm)* | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** |

Reading (pre-declared in DECISIONS D14): warm starts reduced measured attempts in this family, most
on rag-long; **workload similarity is not supported** (random-source warm starts did equally well);
the guard cost attempts. The release audit added the last row: 8 × 512 is feasible in both recorded
repetitions and within 95 % of the reference on every workload (ratios 1.000, 0.975, 0.972,
1.000), so a rule that uses no history matches the warm start — **the benefit is not attributable
to history**. The warm start's first proposal was identical in all 20 seeds for every target, and
gen-long and mixed have identical target sets, so the evidence amounts to about four
workload-level outcomes. These are replayed results over one measured sample per workload; the
bootstrap intervals in `extra_comparisons.json` describe optimizer-seed variability only, not
measurement noise. All 4 grid studies pass `titan verify` 11/11; the 400 campaign studies pass with
four expected warnings (request records discarded by policy, so artifact integrity, metrics and
aggregates cannot be re-derived inside the campaign, and no report was generated); the independent
script re-derives their values through `replay.json`.

## 4. Live confirmation of the transfer selections (`runs/transfer-cpu-confirm`)

Fresh workload samples (workload seed + 1000), two runs per configuration, recomputed
independently:

| Workload | Configuration | Goodput (req/s) | Within SLO | p95 TTFT (ms) | Feasible |
|---|---|---|---|---|---|
| chat-short | 8 × 512 (warm start = grid best) | 1.8158 | 100 % | 267 | yes |
| rag-long | 8 × 512 (warm start) | 0.7003 | 77.5 % | 2709 | **no** |
| rag-long | 4 × 128 (grid best) | 0.7415 | 80.0 % | 2569 | **no** |
| gen-long | 4 × 128 (warm start) | 0.6341 | 100 % | 170 | yes |
| gen-long | 8 × 128 (grid best) | 0.6183 | 100 % | 175 | yes |
| mixed | 8 × 512 (warm start = grid best) | 1.1109 | 100 % | 1201 | yes |

Pre-declared verdict (DECISIONS D16): confirmed on 3 of 4 workloads. rag-long was not confirmed:
its fresh 20-request sample arrived 22 % faster than the grid's sample (0.93 vs 0.77 requests/s,
recomputed from the schedules) and no tested configuration met the SLOs.

## 5. Replication of § 1 on fresh samples (`runs/g1-replication`, pre-declared in D17)

Four new samples of § 1's workload distribution (seeds 3102–3105), one `titan benchmark` run per arm
and sample, measured 14:21–14:29 UTC after the rule was written. Stored values equal the
independent recomputation exactly; `titan verify` 11/11 on all eight studies.

| Seed | Realised rate (req/s) | 8 × 128 goodput, within SLO, p95 TTFT | 1 × 512 goodput, within SLO, p95 TTFT | Rule met |
|---|---|---|---|---|
| 3102 | 1.559 | 1.369521, 43/48, 2342.2 ms — infeasible | 0.157213, 7/48, 16 400.0 ms — infeasible | no |
| 3103 | 1.135 | 1.108881, 48/48, 1131.2 ms — feasible | 0.272774, 14/48, 8632.6 ms — infeasible | yes |
| 3104 | 0.952 | 0.890838, 46/48, 1717.9 ms — feasible | 0.677686, 37/48, 4898.4 ms — infeasible | yes |
| 3105 | 0.649 | 0.659318, 48/48, 817.3 ms — feasible | 0.632066, 46/48, 1808.9 ms — feasible | no |

**Pre-declared verdict: not replicated (2 of 4 samples; the rule required 3).** 8 × 128 had the
higher goodput and attainment on all four samples; feasibility followed the realised arrival rate
of each 48-request sample.

## 6. What is not verified

* Any GPU, CUDA or vLLM-on-hardware performance — never executed.
* Any comparison against AIPerf's adaptive search or `vllm bench sweep` — not run.
* Energy, memory footprint, and model quality beyond a 4-prompt greedy smoke check — not measured.
* Generalisation beyond this model, engine build, machine and these synthetic-prompt workloads.
* The synthetic demo and the synthetic transfer validation (`runs/demo`, `runs/transfer-synthetic`)
  are **simulated** software checks, not benchmarks; they are deliberately excluded from this page.

## 7. Re-run the verification yourself

```bash
# unpack the source archive and the evidence archive into the same directory, then:
pip install ".[tpe]"
titan verify --run runs/cpu-llamacpp-g1
titan verify --run runs/cpu-aiperf-crosscheck
titan verify --run runs/g1-replication/s3102/selected_8x128                   # any of the eight
python -I scripts/independent_recompute.py --runs runs --out recompute.json   # exit 0 = all equal
python scripts/transfer_extra_comparisons.py runs/transfer-cpu               # D14 comparisons
```
