# Methodology

This document is the contract behind every number TITAN reports. Each rule is implemented in
the module named next to it and checked by the tests named there. Where a rule is a choice
rather than a fact, the alternative is stated.

## 1. Experiment types

| Type | Held fixed | Varied | TITAN command |
|---|---|---|---|
| Fixed-load configuration optimisation | model, tokenizer, precision, prompts, arrival schedule, output lengths, hardware allocation | server scheduling settings | `titan optimize` |
| Characterisation of one configuration | everything | nothing | `titan benchmark` |
| Workload generalisation (transfer) | model, hardware, server space | workload (task) | `titan transfer-study` |

TITAN never reduces offered load to "improve" a configuration: the workload's arrival schedule
is generated once, saved with a checksum, and replayed identically for every candidate. Client
concurrency is not a search variable in v0.1 (that would be capacity characterisation).

## 2. Workloads (`workload.py`)

* Generated deterministically from `(spec, seed, purpose)`; saved as `workloads/search.json` and
  `workloads/confirmation.json` with a SHA-256 checksum over the full request list.
* Open-loop arrivals: Poisson (first request at t = 0, exponential gaps) or uniform spacing.
  Closed-loop arrivals keep `concurrency` requests in flight (native load generator only).
* `force_output_length: true` sends `max_tokens` with `ignore_eos` (and `min_tokens`), so every
  configuration generates the same number of tokens; actual generated counts are still recorded
  from the server's `usage` and never assumed.
* The **confirmation** sample uses a seed derived from the workload seed: same declared
  distribution, independent requests.
* Prompt text (native generator) is a deterministic sequence of very common English words;
  with SmolLM2's tokenizer each word measured as one token (10 words → 10 prompt tokens).
  AIPerf synthesises its own prompt text of the requested length; prompt *content* therefore
  differs between load generators, while lengths and schedule match.

## 3. Per-request records (`records.py`, `backends/loadgen.py`)

Times are seconds relative to the cohort origin `t0` (a monotonic clock reading at cohort
start). The **request-origin event is the issue time**, taken just before the connection is
opened, so latencies include the loopback TCP connect (corrected after publication; the earlier
text said "immediately before the request is written to the socket"). Latencies are measured from
the issue time, not the scheduled time; scheduling lag is reported separately and only warns, so
a client that falls behind would understate queueing (immaterial in the published evidence:
maximum lag 4.45 ms against a 50 ms threshold). Status is one of `succeeded`, `failed`, `timeout`, `not_issued`,
`cancelled`. A *content chunk* is a streamed event whose first choice carries non-empty text.
`token_timestamps` is true only when the number of content chunks equals the server-reported
completion tokens — then, and only then, inter-chunk gaps are token-level ITL.

Records are validated before any metric is computed: duplicate IDs, non-finite times,
negative latencies, a success without a token count, or an issued request without a terminal
time are errors (`MetricError`), never silently repaired (`tests/unit/test_metrics.py`).

## 4. Cohort metrics (`metrics.py`)

Let `N_scheduled` be all planned requests, `N_issued` those actually sent, and
`q_i = 1` iff issued request *i* **succeeded and satisfied every configured per-request SLO**.
Bounds are **inclusive** and compared at nanosecond resolution so binary floating point cannot
move a value across a boundary. `T` is the **finite-cohort full-drain duration**: from the first
issue to the last terminal event (completion, failure, or the timeout instant) of any issued
request. Slow and timed-out requests extend `T`; they are never truncated away. `T` always
reaches at least the last issue, so a request cancelled without a terminal time (an interrupted
cohort) cannot end the window before it was sent.

```text
request_goodput            = Σ q_i / T                         requests/s
issued_request_attainment  = Σ q_i / N_issued                  fraction
offered_request_attainment = Σ q_i / N_scheduled               fraction
request_throughput         = N_succeeded / T                   requests/s
output_token_throughput    = Σ_{succeeded} tokens_i / T        tokens/s
qualified_token_goodput    = Σ q_i · tokens_i / T              tokens/s
failure_rate               = (N_issued − N_succeeded) / N_issued
```

`offering_duration` (first → last issue) and `drain_duration` (last issue → end) are reported
separately. With no issued requests or `T = 0`, rates are `unavailable` with a reason — never 0.

**Latencies.** TTFT = first content − issue. E2E = completion − issue (succeeded only).
TPOT = (last content − first content) / (tokens − 1), defined only for ≥ 2 tokens; a TPOT SLO
does not apply to single-token outputs. A succeeded request with no content cannot meet a TTFT
SLO.

**Quantiles.** Nearest rank (Hyndman–Fan type 1): the ⌈p·n⌉-th smallest value, computed with
exact rational arithmetic (`0.95 × 20` is exactly 19). It never interpolates and handles +∞.
For n < 20 the p95 equals the maximum and for n < 100 the p99 equals the maximum; reports
print these notes next to the numbers.

**Conditional vs failure-censored tails.** Reports show latency distributions *conditional on
success* (labelled as such, next to the failure rate) and *failure-censored* distributions in
which every issued request that did not succeed counts as +∞. **Tail constraints always use
the failure-censored distribution**, so a configuration cannot improve its p95 by failing.

**Client lag.** For open-loop cohorts, `issued − scheduled` is recorded per request; if its
maximum exceeds `measurement.max_client_lag_ms` the cohort carries a warning that the offered
load was not maintained, and the shortfall must not be attributed to the server.

## 5. Candidate aggregation and feasibility (`metrics.aggregate_candidate`)

A candidate is measured with `repeats_per_candidate` repetitions (separate attempts, each with a
fresh server for live backends). Declared rules:

* **Rates are time-weighted pooled:** `Σ q / Σ T` across repetitions (not the mean of rates).
* **Tails are pooled:** nearest rank over every issued request of every repetition,
  failure-censored (not an average of per-repetition p95s — tested).
* **Feasibility** (`all_repetitions_executed_and_pooled_constraints`): every required repetition
  must have executed, and the pooled metrics must satisfy every constraint. A failed repetition
  makes the candidate `unknown`, never "feasible on the lucky repetition". A repetition in which any
  scheduled request was **never issued** also makes it `unknown`: the declared load was not
  delivered, and unsent requests are outside the issued-attainment denominator and the tails by
  definition, so they must not be allowed to improve a verdict.
* **Eligibility for selection:** complete, feasible, measured with the backend's declared
  origin, never `predicted`, and no repetition with a failed quality check.

### Operating characteristic of the feasibility rules (added after publication)

How often a rule declares a configuration "OK" when each request independently exceeds the limit
(or misses its SLO) with probability *p* — binomial, which is optimistic because requests queued in
the same cohort are correlated. Computed for this page and matched to the principal-engineer review
(both from the binomial distribution; no measurement involved).

| Rule (one repetition) | n | allowed | p = 1 % | 2 % | 5 % | 8 % | 10 % | 15 % | 20 % |
|---|---|---|---|---|---|---|---|---|---|
| nearest-rank p95 ≤ limit | 20 | 1 exceedance | 0.98 | 0.94 | 0.74 | 0.52 | 0.39 | 0.18 | 0.07 |
| nearest-rank p95 ≤ limit | 48 | 2 | 0.99 | 0.93 | **0.57** | 0.25 | **0.13** | 0.02 | 0.00 |
| nearest-rank p95 ≤ limit | 96 | 4 | 1.00 | 0.96 | 0.47 | 0.11 | 0.03 | 0.00 | 0.00 |
| attainment ≥ 0.90 | 20 | 2 misses | 1.00 | 0.99 | 0.92 | 0.79 | 0.68 | 0.40 | 0.21 |
| attainment ≥ 0.90 | 48 | 4 | 1.00 | 1.00 | 0.91 | 0.66 | **0.47** | 0.13 | 0.02 |
| attainment ≥ 0.90 | 96 | 9 | 1.00 | 1.00 | 0.98 | 0.76 | 0.50 | 0.07 | 0.00 |

Read: with the 48-request cohorts of the CPU study, a configuration whose true p95 sits exactly at
the limit (p = 5 %) is declared OK 57 % of the time, and one that misses its SLO for 10 % of
requests passes the 0.90 attainment floor 47 % of the time. These verdicts are two-valued today;
three-valued verdicts (feasible / infeasible / inconclusive) from exact binomial bounds, with
sequential sampling sized to the percentile, are planned ([ROADMAP](ROADMAP.md) P1 and P3).

## 6. Budgets (`budgets.py`, `storage.py`)

* An attempt is **consumed** when it is committed to launch (`pending → running`). Crashes after
  that leave an `interrupted`, still-consumed attempt; an allocated-but-never-launched attempt is
  `cancelled` and free.
* Search may consume `max_trial_attempts − confirmation_attempts_reserved`; confirmation may use
  whatever the total still allows. Retries: only `transient` failures and interruptions, at most
  `max_retries_per_repetition` (≤ 2), each a new consumed attempt. Deterministic and
  unclassified failures end the trial.
* **Active time** counts while a TITAN process executes the study (start-up, warm-up, evaluation,
  optimiser computation, confirmation). A crashed session is bounded by its last heartbeat
  (written every second); a stopped gap between sessions is not counted.
* **Launch rule:** a new attempt starts only if the remaining active time covers the worst
  observed attempt duration for this attempt and every reserved confirmation attempt (the first
  launch needs only `trial_seconds`). In-flight attempts are bounded by `trial_seconds`; the
  maximum overrun is one `trial_seconds`.
* Resume never resets anything; the tests reproduce the brief's case (24 attempts, 7 consumed,
  4 reserved → 13 search attempts left).

## 7. Search and selection (`optimizers/`, `study.py`)

* Order: declared baseline first (if any), then the **shared initial design** (seeded from the
  optimiser seed and the space only, so compared methods start from common random numbers),
  then the method (random without replacement, grid, TPE, or transfer warm start + TPE).
* Optimisers are pure functions of `(seed, observation log, k)`; resumption replays the log.
* TPE feedback mapping: measured observations carry their objective and normalised constraint
  violations (> 0 infeasible); execution failures are replayed as infeasible with violation
  `1e6` and a placeholder value that is never reported. Duplicate proposals are re-asked with
  new derived seeds (up to `max_duplicate_retries`); if TPE keeps proposing measured
  configurations, the unvisited configuration nearest (normalised L1) to its last proposal is
  used and recorded as `tpe_nearest_unvisited` with the original proposal in the metadata
  (D12). Studies created before that change, including `runs/cpu-llamacpp-g1`, recorded a random
  unvisited fallback (`tpe_duplicate_fallback_random`) instead.
* **Incumbent** = best eligible search trial by pooled objective (ties → earliest).

## 8. Confirmation and winner's curse (`study._confirm`)

Selecting the best noisy observation biases its value upwards. TITAN therefore re-measures the
incumbent **and** the baseline on the independent confirmation workload sample, with the
reserved attempts split equally and the arms interleaved in a seeded order. Verdicts
(`confirmation.confirmation_verdict`, re-derived by `titan verify`):
`confirmed_improvement` / `confirmed_parity` / `confirmed_regression` (ratio vs. a predeclared
parity tolerance, default 2 %); `confirmed_baseline_infeasible` (the baseline ran and missed the
constraints); `confirmed_baseline_failed` (the baseline arm failed to execute — never called
infeasible); `not_confirmed` (the incumbent was infeasible on fresh data, or failed to execute);
`provisional` (confirmation stopped on the budget or an arm did not finish). Two rarer verdicts
complete the set: `confirmed` / `not_confirmed` with no baseline arm (the incumbent *is* the
declared baseline configuration, or no baseline was declared), and `confirmed_ratio_unavailable`
(both arms feasible but no ratio can be formed, e.g. a zero baseline objective). The comparison is
descriptive: with two repetitions per arm no significance test is claimed, and the default 2 %
tolerance is far below the run-to-run variation measured for a single configuration (5–15 %, evidence
§ E2 and § E6), so read `confirmed_improvement` / `confirmed_regression` as "observed". The seed
chooses which arm runs first; the arms then alternate (ABAB), which is not counterbalanced: a
monotonic drift during confirmation favours the same arm in every pair. The arms are allocated
idempotently, so a crash between allocating them and saving the plan cannot leave an orphan arm.

**What a fixed-load verdict can and cannot say.** Every arm is measured at the workload's declared
arrival process, so goodput is capped near the offered rate for any configuration that keeps up
(§ 4: the window runs at least from the first to the last issue). Verdicts therefore separate
configurations that keep up from those that do not; they cannot rank configurations that both keep
up, and with short Poisson cohorts whether a configuration keeps up depends on the sample's
realised rate (evidence § E7).

## 9. Live measurement protocol (`backends/live.py`)

Per attempt: start a fresh task-owned server on loopback (cold caches: `cache_policy:
fresh_server_per_attempt`, plus `cache_prompt: false` per request on llama.cpp) → poll readiness
→ read back effective settings (`/props` slots and context, log thread count; settings the build
does not expose are listed as *unverifiable*, never assumed) → warm-up requests (excluded) →
measured cohort → quality check → stop the process group. Server and client are pinned to
different CPUs. A host-level lock gives live attempts exclusive use of the host relative to other
TITAN work, and `/proc/loadavg` is recorded before and after each cohort.

**Quality check (serving changes only).** Once per study, greedy reference outputs for a few
fixed prompts are produced with a single slot. Every attempt replays those prompts
*concurrently* (exercising batched numerics) and reports the exact-match rate; below the
declared threshold the attempt's quality status is `failed` and the trial is ineligible. It is
a corruption smoke test, not a model-quality benchmark; quality-changing settings (e.g. KV-cache
quantisation) are rejected in performance-only studies at configuration time. If the reference
cannot be generated, the study stops before any attempt is charged (exit 5) instead of running
without the declared check; `titan resume` retries the preparation. `resume` also re-runs the
backend preflight and refuses to continue if the engine binary, model file or tool versions
changed. llama.cpp's micro-batch size is applied but reported only at debug verbosity (`-lv 4`,
not enabled during measurements); llama.cpp clamps `n_batch` to the context and `n_ubatch` to
`n_batch`, which the shipped search spaces never trigger.

## 10. Transfer study (`transfer_study.py`, `optimizers/transfer.py`)

1. Exhaustive grids per task (R repetitions) are the historical data; their cost is reported as
   prior acquisition cost, separate from online tuning cost.
2. Reference tables (hidden from optimisers): pooled objective and feasibility of every
   configuration; the **empirical reference** is the best feasible pooled value in the grid.
3. Leave-one-task-out: the prior for a target contains only the other tasks; a prior containing
   the target's id or workload checksum is refused (tested).
4. Descriptors use only planned workload properties, z-normalised with source-only statistics.
5. Campaigns: target × method × seed, equal budgets, equal initial-design size, no baseline
   trial, replay backend drawing one recorded repetition per evaluation.
6. Scoring: the selection is scored by its reference-table value, pooled over all recorded
   repetitions — including the one that selected it (a mild bias shared by all methods; a
   held-out-repetition sensitivity analysis is in `scripts/transfer_extra_comparisons.py`). A
   configuration counts as fully executed when every repetition eventually succeeded, as in the
   study engine. **Attempts-to-target** (reaching a fraction of the empirical reference with a
   table-feasible configuration) is right-censored at the budget and always shown with the success
   fraction; paired differences cap unsuccessful campaigns at budget + 1; the reported median needs
   a strict majority of successes.
7. Aggregation: equal weight per target; every target is shown, regressions included; a target
   with no feasible configuration in its grid is reported but excluded from cross-target means.
   The report lists which proposer produced each configuration (e.g. TPE vs its fallback).
8. Uncertainty: percentile bootstrap over campaigns (seeds), paired by seed for comparisons.
   Intervals are descriptive at these sample sizes.

**Hypotheses.** H1 adaptive (TPE) > random within the budget; H2 nearest-workload warm start
reduces target tuning cost vs. the same TPE without transfer; H3 nearest retrieval differs from
indiscriminate reuse (random sources); H4 transfer can hurt dissimilar targets, and the OOD guard
can limit the damage. Each may fail; failures are reported as findings.

## 11. Verification (`verify.py`)

`titan verify` recomputes, from raw records: every attempt's metrics, every complete trial's
pooled aggregate and feasibility, the budget ledger, every search trial's eligibility (in both
directions: origin, completeness, feasibility, quality) and the incumbent selection, the
confirmation verdict and study outcome, the workload files (regenerated from their specs),
artifact checksums, configuration and protocol hashes, and the report data (a report written by
an older report schema is a warning: regenerate it with `titan report`). Any difference is a failure; legitimate notable states (an
unreconciled crash awaiting `resume`) are warnings.
