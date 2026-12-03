# Evidence

Every headline below names the study directory and files that support it. Study directories are
not in git (they contain large artifacts); the reproduction archive that accompanies this
repository includes their reports, manifests, configs and verification output, and the commands
here recreate them. "Verified" means `titan verify` passed with 0 failures on that directory.

Environment for everything below: cloud container, Ubuntu 24.04, Python 3.13.18, Intel Xeon
@ 2.30 GHz, **2 vCPUs**, 8 GiB RAM, **no GPU**; 2026-12-03.

## E1 — G0: engineering foundation (CPU, synthetic and protocol tests)

| Claim | Evidence | Result |
|---|---|---|
| Installs with only its two core dependencies | fresh venv, `uv pip install .` → pydantic, PyYAML (+ their deps) | verified |
| Demo runs real orchestration, labelled simulated | `titan demo --output runs/demo`; report banner | 24/24 attempts, 11 search trials (2 feasible), confirmation `confirmed_baseline_infeasible` |
| Metric definitions | `tests/unit/test_metrics.py` (brief's oracle: goodput 0.3, attainment 0.6, throughput 0.4, 10 tok/s, 7 tok/s, 1 unsent, offered attainment 0.5) | pass |
| Crash safety | `tests/integration/test_resume.py`: seven fault-injection points, SIGKILL, SIGINT, SIGTERM, SIGHUP, lock contention (a refused resume writes nothing), protocol/source change refusal | pass; clean-boundary crashes resume into the identical trial sequence |
| Late results refused | trial timeout with a backend finishing late → `late_result_rejected` events | pass |
| Tampering detected | edited records, missing outcome, edited report, reopened attempt, schema change, edited metric, flipped eligibility, forged confirmation verdict | each caught by the named verify check |
| Live protocol (mock servers) | `tests/integration/test_live_mock.py`: lifecycle, readiness, effective-config read-back, quality check, orphan-server reconciliation after SIGKILL (during an attempt and during preparation), server stopped before exit on SIGTERM, vLLM flag verification, GPU refusal | pass (protocol evidence only) |
| Test suite | `python -m pytest -q` | 145 passed on each of CPython 3.10.20, 3.11.15, 3.12.13 and 3.13.18 in fresh environments (151–167 s per run on 2 vCPUs); 90 % line coverage including subprocesses (79 % in-process only). At v0.1.0; `main` has 151 tests after the post-release fixes, passing on the same four versions |
| Independent recomputation (release audit) | `python -I scripts/independent_recompute.py` (standard library only; imports no TITAN code) | every compared value identical (36 values, max relative difference 0.0), including the attempts-to-target of all 400 replayed campaigns re-scored from 2,400 observations and the eight D17 replication studies; `titan verify` passes on all 677 studies in the evidence archive (0 failures; 655 studies warn: the 650 replayed campaign studies because their request records were discarded by policy, and five synthetic grid studies because no report was generated) ([verified results](release/VERIFIED_BENCHMARK_RESULTS.md)) |

## E2 — Measured CPU study with llama.cpp (G1 in CPU scope)

**Directory:** `runs/cpu-llamacpp-g1` · study `cpu-llamacpp-mixed-20261203T091949Z-d7d740` ·
config `configs/cpu_llamacpp.yaml` · git `2e3fc77` (clean) · verified (11/11 checks).

* **Engine and model:** llama.cpp `llama-server` 1.1.0-dev (build 1, commit `32da68d`; CPU build, `GGML_NATIVE`), model
  `bartowski/SmolLM2-135M-Instruct-GGUF` file `SmolLM2-135M-Instruct-Q8_0.gguf` (revision
  09816acd…, SHA-256 verified at preflight, Apache-2.0). Fixed: 1 thread, 512-token context per
  slot, Q8_0 weights, greedy decoding with forced output lengths. Server pinned to CPU 1, native
  load generator to CPU 0; fresh server per attempt; prompt cache disabled.
* **Workload `cpu-mixed-v1`:** 48 requests, Poisson arrivals (planned 1.0 req/s; this sample's
  realised rate 1.27 req/s), 60 % short (32–128 prompt / 16–48 output tokens), 40 % long
  (192–384 / 32–64); 3 warm-up requests excluded.
* **Baseline:** one slot with ubatch 512 (llama.cpp's default ubatch). Not llama.cpp's overall
  default: at commit `32da68d`, `--parallel` defaults to `-1` (auto), which `tools/server/server.cpp`
  resolves to four slots with a unified KV cache; TITAN sets slots explicitly without a unified
  cache, so that mode is outside the search space and was not measured.
* **Rules:** per-request TTFT ≤ 2000 ms and E2E ≤ 8000 ms; constraints p95 TTFT (failure-censored)
  ≤ 2000 ms and attainment ≥ 0.9; 14 attempts (4 reserved for confirmation); TPE, seed 5.
* **Execution evidence:** 14/14 attempts succeeded; effective `parallel`, per-slot context and
  threads verified from `/props` and the server log on every attempt (`batch/ubatch` listed as
  unverifiable in this build); quality check passed on every attempt; maximum client dispatch
  lag 2.8 ms; 1-minute load average 0.45–1.19 before and after the cohorts (one busy server core;
  the client core is mostly idle).

| Configuration | goodput (req/s) | attainment | p95 TTFT, failure-censored (ms) | TPOT p50 (ms) | feasible |
|---|---|---|---|---|---|
| baseline: 1 slot, ubatch 512 | 0.261 | 0.250 | 8579 | 17.3 | no |
| 4 slots, ubatch 512 | 1.251 | 0.979 | 1867 | 42.7 | yes |
| 2 slots, ubatch 64 | 0.985 | 0.792 | 2855 | 25.2 | no |
| 1 slot, ubatch 128 | 0.345 | 0.312 | 6521 | 14.7 | no |
| 2 slots, ubatch 128 | 0.799 | 0.667 | 3510 | 29.2 | no |
| 2 slots, ubatch 512 | 0.909 | 0.750 | 3031 | 29.9 | no |
| **8 slots, ubatch 128 (selected)** | **1.254** | **1.000** | **1657** | 60.8 | yes |
| 8 slots, ubatch 32 | 1.252 | 1.000 | 1691 | 70.1 | yes |
| 2 slots, ubatch 32 | 0.393 | 0.333 | 4625 | 29.3 | no |
| 4 slots, ubatch 128 | 1.234 | 0.979 | 1673 | 40.2 | yes |

(source: `attempts/A00001…A00010/outcome.json`; one repetition per search candidate.)

**Confirmation** on an independent workload sample (realised rate 1.12 req/s), arms interleaved,
two repetitions each: selected configuration pooled goodput **1.086 req/s** (repetitions 1.095 and
1.077), attainment 1.000, pooled p95 TTFT 783 ms — **feasible**; baseline 0.735 req/s (0.676 and
0.794), attainment 0.698, pooled p95 TTFT 3192 ms — **infeasible**. Verdict
`confirmed_baseline_infeasible`, ratio 1.48 (descriptive, n = 2 per arm). Source: `study.sqlite`
trials T0011/T0012, attempts A00011–A00014.

What this shows: with one CPU core, concurrent slots turn an overloaded single-slot server
(median TTFT 4.1 s) into one that meets the declared SLOs at this offered load, at the cost of
roughly 3.5–4× slower per-token decoding (TPOT 14.7–17.3 ms → 58–70 ms). Under fixed load,
goodput is bounded by each sample's realised arrival rate, which is why the search and
confirmation values (1.254 vs 1.086) are not comparable with each other: only arms measured on
the same sample are.

**Run-to-run variance (disclosed after review).** The excluded first run (same protocol hash
`8ba60016…`, same search workload, an earlier TITAN source tree) measured four of the same
configurations entirely *before* its contamination window (A00001–A00004, 09:07:42–09:10:44 UTC):
1 × 512 0.257 vs 0.261, 4 × 512 1.183 vs 1.251, 2 × 64 0.698 vs 0.985 and 1 × 128 0.129 vs
0.345 req/s (excluded run vs G1). Feasible (saturated) configurations reproduced within 6 %, and all
nine configurations measured in both runs received the same feasibility verdict, but the goodput of
*overloaded* configurations varied by up to 2.7× between runs. Single-run differences between infeasible configurations are therefore not
interpretable; the transfer grids (two repetitions each, E4) are the better evidence for such effects.

What it does not show: (1) TPE's adaptivity — in this run 5 of 6 adaptive proposals were
recorded fallbacks because TPE kept re-proposing measured configurations in the 16-point space
(the selected configuration came from such a fallback; D12 replaced the random fallback with the
nearest unvisited configuration, which is still a fallback, see E4); (2) anything about GPUs, larger
models or other engines; (3) a significance claim; (4) that the verdict holds beyond these two
samples — a pre-declared replication on four fresh samples did not support it (E7).

**What the objective could rank (release audit, cold review F-01).** All ten search attempts
offered the same 48 requests over 36.892 s (first to last issue), and goodput's denominator runs
at least that long, so no configuration could exceed 48 / 36.892 = 1.3011 req/s. The four feasible
configurations scored 1.2343–1.2545 req/s; they differ by one request within SLO (47 or 48) and by
the drain time of the last requests (0.69–1.44 s). The selected 8 × 128 (TPOT p50 60.8 ms) beat
4 × 512 (47/48 within SLO) by 0.3 %, while 4 × 128 had a 34 % lower TPOT p50 (40.2 ms). At a
fixed offered load the search identifies *feasible* configurations; the ranking among them is not
evidence of a better configuration. Recomputed from `requests.jsonl` of A00001–A00010.

**The baseline (cold review F-04).** The declared baseline is a single slot. llama.cpp's own default
at this commit (four slots sharing a unified KV cache) is outside the search space and was not
measured; 4 × 512 (four slots, default ubatch, separate caches) was feasible here. The nominal
1.0 req/s operating point was chosen before G1, but how it was chosen is not recorded, and the
runbook's earlier advice to pick a rate "where only the many-slot configuration meets the SLOs"
would make a baseline-infeasible verdict true by construction (corrected in `docs/gpu_runbook.md`).

An earlier run of the same study was **excluded** because the build session itself ran a
CPU-heavy job during attempts A00006–A00008 (`runs/excluded/cpu-llamacpp-g1-contaminated`,
DECISIONS.md D11).

## E3 — AIPerf cross-check (same configuration, same schedule, different load generator)

**Directory:** `runs/cpu-aiperf-crosscheck` · config `configs/cpu_llamacpp_aiperf.yaml`,
`titan benchmark --set baseline.params.parallel=8 --set baseline.params.ubatch_size=128` ·
AIPerf 0.14.0 replaying TITAN's search schedule with `--fixed-schedule` (prompt text synthesised
by AIPerf with the SmolLM2 tokenizer). Provenance: TITAN source tree `dc4ee1e10b2f79f1…`; the
recorded git state is `2e3fc77` with uncommitted changes, because the study was created 69 s
before those changes were committed as `c8f655e` (whose package source has the identical
hash). `titan benchmark` measures one configuration, so the optimizer change in that commit did
not take part.

| | TITAN metric from AIPerf's per-request export | AIPerf's own summary |
|---|---|---|
| qualified / issued | 48 / 48 | `good_request_count` 48 |
| duration | 38.2073 s (first issue → last terminal) | `benchmark_duration` 38.2072 s |
| goodput | 1.25630 req/s | `goodput` 1.25621 req/s |
| p50 / p95 TTFT | 468.8 / 1114.1 ms (nearest rank) | 480.8 / 1111.2 ms (AIPerf's percentile method) |
| client lag | max 4.6 ms (request start vs. reconstructed schedule origin) | `replay_sched_lag_p99` 3.3 ms, `replay_sched_degraded` 0 (AIPerf's own definition; not directly comparable) |

The adapter's record mapping agrees with AIPerf's own aggregates: the same qualified count,
durations within 0.2 ms and goodput within 0.01 %. The percentile differences are entirely the
quantile definition: applying linear interpolation to TITAN's 48 per-request TTFTs reproduces
AIPerf's p50, p95 and p99 (480.841, 1111.223, 1381.593 ms) exactly, while TITAN reports
nearest-rank values (468.8, 1114.1, 1542.5 ms). Per-request end times reconstructed from
`request_start_ns + request_latency` match `request_end_ns` within 1.3 ms (`parse_stats`).

Compared with the native-generator measurement of the same configuration on the same schedule
(E2, A00007: goodput 1.254 req/s, p50/p95 TTFT 406.8/1657.0 ms), goodput agrees, while the TTFT
percentiles differ. That difference cannot be attributed to the tools: AIPerf synthesises its
own prompt text (same token lengths), and the p95 TTFT of this configuration varies widely at
n = 48 even with the same generator (1657 ms on the search sample; 783 and 741 ms in the two
confirmation runs on the other sample). One run per tool cannot separate a tool effect from
noise.

## E4 — Workload-transfer study over measured CPU grids (preliminary)

**Directory:** `runs/transfer-cpu` · config `configs/transfer/cpu_study.yaml` (base
`configs/transfer/cpu_base.yaml`) · started 09:33:35 UTC, finished 10:41 UTC · TITAN source tree
`dc4ee1e10b2f79f1…` for every grid and campaign (git `c8f655e`, `43d22be`, `39dbdda`, `5ac169e`:
documentation-only commits between grids; clean tree each time). Reading rules were written
down before any campaign ran (project_state/DECISIONS.md D14).

**Grids (measured).** Same engine, model, pinning and SLOs as E2 (TTFT ≤ 2 s, E2E ≤ 8 s; feasible
= pooled p95 TTFT ≤ 2 s and ≥ 90 % attainment), exhaustive 4 × 4 grid (`parallel` 1/2/4/8 ×
`ubatch_size` 32/64/128/512), two repetitions each, for four workloads:

| Workload | Requests, arrivals | Prompt / output tokens | Feasible configs | Reference (best feasible pooled goodput) | Configs ≥ 95 % of reference |
|---|---|---|---|---|---|
| chat-short | 36, Poisson 1.4/s | 24–96 / 16–40 | 12 / 16 | 1.258 req/s (8 × 512) | 12 |
| rag-long | 20, Poisson 0.7/s | 256–448 / 12–24 | 4 / 16 | 0.761 req/s (4 × 128) | 4 |
| gen-long | 18, Poisson 0.6/s | 24–64 / 64–112 | 8 / 16 | 0.778 req/s (8 × 128) | 7 |
| mixed | 28, Poisson 1.0/s | 60 % 32–128 / 16–48, 40 % 192–384 / 32–64 | 8 / 16 | 0.931 req/s (8 × 512) | 7 |

128/128 grid attempts succeeded; quality checks passed 128/128; slots, per-slot context and
threads were read back from the server on all 128 (`ubatch_size` applied but unverifiable);
maximum client lag 19.0 ms (threshold 50 ms); 1-minute load average 0.57–1.43. `titan verify`
passes on all four grids (10 checks each; report not generated). Measuring the grids cost 128
attempts and 3950 active seconds (≈ 66 min), reported as prior-acquisition cost and never
charged to a campaign.

Physical observations: one or two slots were never feasible (queueing pushes p95 TTFT past 2 s);
ubatch 32 was the worst micro-batch for long prompts (rag-long: infeasible at every slot count);
with eight slots, gen-long's p95 TTFT fell to 123–166 ms against 840–1502 ms with four.

**Campaigns (replayed).** For each held-out workload, 5 methods × 20 seeds, budget 6 attempts,
shared initial design 2, warm start of 2 configurations from 1 source (2 per source), target
95 % of the reference with a configuration feasible in the reference table. 400/400 campaign
studies pass `titan verify` (request records discarded by policy, so their metrics are re-derivable
only through `replay.json`). Leakage check passed for every split (`splits.json`).

Mean attempts to reach the target (campaigns that miss count as 7):

| Held-out workload | random | TPE | transfer (nearest) | transfer (random source) | transfer (nearest, OOD guard) |
|---|---|---|---|---|---|
| chat-short | 1.05 | 1.05 | 1.00 | 1.00 | 1.00 |
| rag-long | 4.05 (14/20 reach) | 4.00 (16/20) | **1.00** (20/20) | 1.00 (20/20) | 1.00 (20/20) |
| gen-long | 1.65 | 1.90 (19/20) | **1.00** | 1.00 | 1.90 (guard fell back) |
| mixed | 1.65 | 1.85 | **1.00** | 1.00 | 1.85 (guard fell back) |
| equal-weight mean | 2.10 | 2.20 | **1.00** | 1.00 | 1.44 |

Paired differences (by seed, percentile bootstrap over 20 campaigns, `extra_comparisons.json`):
transfer (nearest) − random: rag-long −3.05 [−4.05, −2.10], gen-long −0.65 [−1.05, −0.25],
mixed −0.65 [−1.05, −0.25], chat-short −0.05 [−0.15, 0.00]; transfer (nearest) − TPE: −3.00
[−3.90, −2.10], −0.90 [−1.65, −0.30], −0.85 [−1.50, −0.30], −0.05 [−0.15, 0.00]. Transfer (nearest) − transfer (random source):
0.00 on every workload. TPE − random: no interval excludes zero.

**Reading against the pre-declared rules (D14).**

* *H1, transfer needs fewer attempts than random and TPE:* **met under the pre-declared rule** —
  lower equal-weight mean (1.00 vs 2.10 and 2.20), intervals excluding zero on 3 of 4 workloads
  against each, never worse on any workload — **but not attributable to history** (see "Zero-history
  control" below).
* *Similarity matters:* **not supported.** Warm starts from a randomly chosen source were exactly
  as good. In this family the best configurations of every workload (four or eight slots,
  ubatch ≥ 128) are near-best for every other workload, so *any* history helps. The descriptor's
  nearest neighbours were also not the intuitive ones (rag-long's nearest source was chat-short;
  gen-long's was rag-long).
* *Negative transfer:* none observed. *OOD guard:* it declared gen-long and mixed out of
  distribution, fell back to cold-start TPE, and **cost** 0.85–0.90 attempts there.
* *Adaptive vs random:* TPE did not beat random search in a 16-configuration space with six
  attempts.
* *Uninformative target:* chat-short — 12 of 16 configurations reach its target, so every method
  succeeds at the first or second attempt (goodput saturation, see E2).

**Zero-history control (release audit, post hoc; cold review F-02).** The design had no arm
that uses no measurements. Computed from the same grids: the configuration a "start at the largest
setting" rule would pick, 8 slots × ubatch 512, is feasible in both recorded repetitions on all four
workloads and within 95 % of each reference (ratios 1.000, 0.972, 1.000 and 0.975 for chat-short,
gen-long, mixed and rag-long), so it reaches the target at attempt 1 everywhere — equal-weight mean
1.00, the same as the warm start. rag-long's target set {4 × 128, 4 × 512, 8 × 128, 8 × 512} is
contained in every other workload's. The warm start's first proposals were 8 × 512 for three
targets and 4 × 128 for gen-long. The result therefore shows that this space has a
workload-invariant good region, not that history shortened the search.

**How much independent evidence there is (cold review F-03).** `transfer_nearest` made the same
first proposal in 20 of 20 seeds for every target and reached the target at attempt 1 in all 20;
gen-long and mixed have identical target sets, so the random arm (common random numbers) produced
identical attempt distributions on both ({1: 12, 2: 4, 3: 3, 4: 1}). The seeds vary the comparison
arms, not the warm start: the evidence for the warm start amounts to about four workload-level
outcomes, not 80 independent campaigns, and the bootstrap intervals are driven by the random and
TPE arms' variance. Verified from `transfer_results.json` and `reference_tables.json`.

**What "TPE" did here (disclosed after review).** In this 16-configuration space TPE mostly
re-proposed measured configurations, so most of its proposals were the recorded nearest-unvisited
fallback (D12): 252 of the 320 adaptive proposals of the `tpe` method (79 %), and 264 of 320 in the
TPE phase of `transfer_nearest`. "Cold-start TPE" in this study therefore means "TPE plus a
nearest-unvisited rule"; it is not evidence about TPE proper.

**What the intervals cover.** The bootstrap resamples the 20 optimizer seeds over *one* measured
grid with two recorded repetitions per configuration. The intervals describe optimizer-seed
variability only; measurement variance (see E2's run-to-run comparison) is not in them. D14 used
them as its reading rule, so the H1 verdict above is "supported under the pre-declared rule", not a
significance claim. About half of each grid meets the target (12/16, 7/16, 7/16, 4/16), so
attempts-to-target is close to attempts-to-first-feasible here.

**Sensitivity analysis (post hoc, after review).** Scoring each selection only on the recorded
repetition the campaign did *not* observe (`extra_comparisons.json`,
`heldout_repetition_sensitivity`) gives equal-weight mean attempts-to-target of 2.15 (random), 2.24
(TPE), 1.00 (transfer, nearest), 1.00 (transfer, random source) and 1.44 (guarded) — the same
conclusions.

**Limits of this result.** Four synthetic-prompt workloads, one tiny model, one 2-vCPU machine;
campaigns replay two recorded repetitions, so they reproduce recorded noise rather than fresh
variation; the selection is scored by its pooled reference value, which includes the repetition
that selected it (all methods are scored the same way). The success of indiscriminate reuse rests
partly on near-ties: chat-short's top configuration (8 × 512, 1.2582 req/s) beat 2 × 64
(1.2580 req/s) by 0.0002 req/s, and 2 × 64 is infeasible on rag-long. Exhaustive grids are an
evaluation device; in practice a prior would come from earlier searches, and the 66-minute grid
cost would need many future targets to amortise.


![Attempts to target per held-out workload](figures/transfer_attempts_to_target.svg)

## E5 — Synthetic validation of the transfer harness (SIMULATED)

**Directory:** `runs/transfer-synthetic` · config `configs/transfer/synthetic_study.yaml` · reviewed
code (commit `b32d261`). Five simulated workloads, 10 seeds, budget 8, target 97 % of the grid's
best feasible value. All 255 studies (5 grids, 250 campaigns) pass `titan verify`. The simulated
gen-long grid has no feasible configuration, so it is reported and excluded from the means (review
finding M-3; the superseded pre-review run averaged it in). Equal-weight mean attempts-to-target:
random 3.27, TPE 3.70, transfer (nearest) 1.25, transfer (random source) 1.55, guarded 1.25. This
validates the harness's behaviour on a known surface only; **nothing in it is evidence about real
systems.**

## E6 — Live confirmation of the transfer selections (measured; pre-declared in D16)

**Directory:** `runs/transfer-cpu-confirm` · `scripts/confirm_transfer_selections.py` · six
`titan benchmark` studies (two repetitions each, 12 live attempts, all succeeded, quality passed,
`titan verify` 11/11 each) at commit `ccd9dbe` (clean tree, source `f32476532f48…`), 11:10–11:17
UTC. For each held-out workload, a **fresh sample** of the same distribution (workload seed + 1000)
was measured with the nearest-workload warm start's first proposal and, where different, the
grid's best configuration.

| Workload | Fresh sample (realised rate vs grid sample) | Warm start | Grid best | Verdict (D16) |
|---|---|---|---|---|
| chat-short | 1.81/s vs 1.25/s | 8 × 512: feasible, 1.816 req/s | same configuration | **confirmed** |
| rag-long | 0.93/s vs 0.77/s | 8 × 512: **infeasible** (attainment 0.775, p95 TTFT 2.71 s), 0.700 req/s | 4 × 128: **infeasible** (0.80, 2.57 s), 0.742 req/s | **not confirmed** |
| gen-long | 0.65/s vs 0.79/s | 4 × 128: feasible, 0.634 req/s | 8 × 128: feasible, 0.618 req/s (ratio 1.03) | **confirmed** |
| mixed | 1.16/s vs 0.94/s | 8 × 512: feasible, 1.111 req/s | same configuration | **confirmed** |

Three of four held-out workloads confirmed. On rag-long the fresh sample arrived 22 % faster than
the grid's sample, and *neither* configuration met the SLOs: with 20-request cohorts, the realised
load of a Poisson workload varies enough between samples to flip feasibility verdicts. The
replayed campaigns (E4) evaluated every method against one sample per workload, so their verdicts
inherit that sample's luck; this is the largest caveat on the transfer result.

## E7 — Replication of the G1 result on fresh samples (measured; pre-declared in D17)

**Directory:** `runs/g1-replication` · `scripts/replicate_g1.py` · eight `titan benchmark` studies
(one run per arm and sample, all succeeded, quality passed, `titan verify` 11/11 each) at commit
`2f53ad6` (recorded as dirty: two uncommitted documentation files; package source hash
`b6b3a6a0…`, identical to that commit's), 14:21–14:29 UTC, after D17 was written (≈ 14:12 UTC). Same engine build, model, CPU
pinning, SLOs, constraints and quality check as G1; four new samples of the G1 workload distribution
(seeds 3102–3105); arm order alternating by sample; nothing else measured on the host (1-minute load
average 0.15–0.95). Rule: replicated if, on at least 3 of 4 samples, 8 × 128 is feasible and 1 × 512
is infeasible.

| Seed | Realised rate (quantile under Poisson, λ = 1) | 8 × 128: goodput · attainment · p95 TTFT | 1 × 512: goodput · attainment · p95 TTFT | Rule met |
|---|---|---|---|---|
| 3102 | 1.559 req/s (P(rate ≥ obs) = 0.003) | 1.370 · 0.896 · 2342 ms — infeasible | 0.157 · 0.146 · 16 400 ms — infeasible | no |
| 3103 | 1.135 req/s (0.21) | 1.109 · 1.000 · 1131 ms — feasible | 0.273 · 0.292 · 8633 ms — infeasible | yes |
| 3104 | 0.952 req/s (0.65) | 0.891 · 0.958 · 1718 ms — feasible | 0.678 · 0.771 · 4898 ms — infeasible | yes |
| 3105 | 0.649 req/s (P(rate ≤ obs) = 0.0006) | 0.659 · 1.000 · 817 ms — feasible | 0.632 · 0.958 · 1809 ms — feasible | no |

*Added after publication (principal-engineer review, M-4).* The realised rate of a 48-request
Poisson sample is 47 / span, with span ~ Gamma(47, λ); its central 95 % range at λ = 1 is
0.766–1.361 req/s, and TITAN's generator matches that distribution (4,000 seeds of the G1 workload:
central 95 % range 0.763–1.364 req/s, Kolmogorov–Smirnov p ≈ 0.2 against Gamma(47, 1); the
review found the same with p = 0.28). Two of the four pre-declared samples are extreme draws — 3102 (upper 0.3 %) and 3105
(lower 0.06 %) — and the original G1 search sample sits at the upper 6 % (1.274 req/s). The
"not replicated" verdict was therefore decided by tail draws of a nuisance variable the design left
free; a v0.2 design fixes the span (or shares arrival times across arms) instead.

**Verdict: not replicated (2 of 4).** Descriptively, 8 × 128 had the higher goodput and attainment
on every sample (goodput ratio 1.04–8.7), so its advantage over a single slot at this kind of load
is consistent; what did not replicate is the feasibility verdict, which tracks the realised arrival
rate of each 48-request Poisson sample (0.65–1.56 req/s against a nominal 1.0). At the highest rate
neither configuration met the SLOs; at the lowest both did. `independent_recompute.py` reproduces
all eight goodput values and verdicts exactly. Source: `runs/g1-replication/replication_results.json`
and each study's `study.sqlite`.

What this means for the method: with cohorts this small, a fixed-load verdict is a property of the
sample as much as of the configuration. Rate-controlled (or much longer) cohorts and a
capacity-style objective would make verdicts transferable between samples; neither is implemented.
