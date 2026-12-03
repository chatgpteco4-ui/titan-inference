# TITAN v0.1.0 — technical report

*Budget-constrained configuration search for LLM serving, with a workload-transfer warm start.*
Prepared 2026-12-03. Every number in this report is traceable to a study directory listed in
[evidence.md](evidence.md); simulated, replayed and measured values are labelled as such.

## 1. Motivation and related work

An LLM server's scheduler settings — how many sequences it decodes concurrently, how large its
batches are — trade per-request latency against total work done. The best setting depends on
the traffic and the hardware, and measuring one candidate properly costs minutes of exclusive
machine time. Existing tools cover parts of this problem (sources retrieved 2026-12-03, details
in [related_work.md](related_work.md)):

* **AIPerf** (0.14) measures serving performance, computes goodput under SLOs, and offers an
  adaptive search over *client-side* load parameters; it does not document starting servers,
  searching server settings, or resuming an interrupted search.
* **`vllm bench sweep`** restarts `vllm serve` for each point of a Cartesian grid of server
  parameters and benchmarks each one; it does not document budgets or confirmation.
* **vLLM's `benchmarks/auto_tune/auto_tune.sh`**, **Triton Model Analyzer** and **SCOOT** already
  search *server* settings under latency constraints — `auto_tune.sh` with a per-configuration
  request-rate (capacity) search, Model Analyzer with brute, hill-climbing and Optuna modes and an
  LLM mode, SCOOT with constrained Bayesian optimisation. *(Correction: the first published version
  of this report said existing tools do not document SLO-constrained search of server settings; they
  do. Added after the principal-engineer review of v0.1.0.)*
* **NVIDIA Dynamo's profiler** chooses tensor-parallel sizes for disaggregated deployments under
  latency SLAs — a different decision.
* **Optuna's TPE** is a general sampler, reused here.

TITAN's contribution is therefore *not* a new optimiser, load generator or serving engine. It
is (a) an auditable measurement and accounting contract around budgeted server-setting search,
and (b) a controlled test of a simple, transparent transfer idea: start a new workload's search
from what worked on the most similar previously measured workload.

## 2. What was built

* **Specification** — typed study configuration (unknown keys rejected, relationships validated,
  effective configuration hashed; a protocol hash excludes only location and prose).
* **Evaluation** — backends return raw per-request records, never headline metrics: a
  discrete-event simulator (bannered *simulated*), a replay backend over recorded grids, and
  live backends that own the server process (llama.cpp, vLLM) or observe an authorised endpoint;
  load comes from a small streaming client or from AIPerf replaying TITAN's exact schedule.
* **Optimisation** — seeded random, grid, Optuna TPE (rebuilt from the observation log at every
  step, so resume reproduces proposals), and the nearest-workload warm start.
* **State** — SQLite (rollback journal, synchronous FULL) plus immutable artifacts written
  before the terminal record that hashes them; single-writer lock; heartbeat sessions;
  budgets charged at launch; owned processes identified by `(pid, start_ticks)`; a host lock so
  live measurements never overlap other TITAN work.
* **Analysis and interface** — metric contract (§ 4), pooled aggregation and feasibility,
  confirmation verdicts, reports rebuilt from artifacts, and `titan verify`, which recomputes
  every number from raw records.

The engineering foundation is covered by 145 unit and integration tests (passing on CPython
3.10, 3.11, 3.12 and 3.13), including fault injection at seven crash points, recovery from SIGKILL,
SIGINT, SIGTERM and SIGHUP, live-server orphan reconciliation with mock servers, and tamper
detection (evidence.md § E1).

## 3. Experimental environment

| Item | Value |
|---|---|
| Host | cloud container, Ubuntu 24.04, kernel 6.18, **2 vCPUs** (Intel Xeon @ 2.30 GHz), 8 GiB RAM, **no GPU** |
| Engine | llama.cpp `llama-server` 1.1.0-dev, commit `32da68d`, CPU build (`GGML_NATIVE`) |
| Model | SmolLM2-135M-Instruct, Q8_0 GGUF (`bartowski/SmolLM2-135M-Instruct-GGUF`, revision `09816acd…`, SHA-256 verified at every preflight), Apache-2.0 |
| Fixed server settings | 1 thread, 512-token context per slot, prompt cache off, fresh server per attempt |
| Placement | server pinned to CPU 1, load generator pinned to CPU 0 |
| Load generators | TITAN native client (Python stdlib, SSE streaming); AIPerf 0.14.0 |
| Software | Python 3.13.18, pydantic 2.13.5, PyYAML 6.0.3, Optuna 5.1.0 |

Requests are greedy, streamed, and forced to their planned output length (`ignore_eos`), so
every configuration produces identical work. Prompts are sequences of common English words
(one token per word with this tokenizer). A quality smoke check replays four greedy prompts
concurrently on every attempt and compares them with single-slot reference outputs.

## 4. Metrics and feasibility

Per request, TTFT = first content − issue and E2E = completion − issue; a request *qualifies*
if it succeeded and met every per-request SLO (inclusive bounds). For a cohort, goodput =
qualified requests ÷ T, where **T runs from the first issue to the last terminal event**, so a
backlog or a timeout lengthens T rather than disappearing. Attainment is reported per issued
and per scheduled request. Quantiles are nearest-rank; tail constraints use the
**failure-censored** distribution (a failed request counts as +∞). Repetitions are pooled
(Σ qualified / Σ T; tails over all requests). A configuration is **feasible** only if every
repetition executed and the pooled constraints hold. Full definitions:
[methodology.md](methodology.md).

## 5. Budget accounting

One *attempt* = one server launch and one measured cohort. It is charged when it starts;
interrupted attempts stay charged, retries (transient failures only, at most two) are charged,
and attempts reserved for confirmation cannot be used by the search. Active seconds are tracked
across sessions. In the transfer study every method has the same per-workload budget, warm-start
attempts are charged to the target, and the one-off cost of measuring the source grids is
reported separately.

## 6. Experiment 1 — budgeted search with independent confirmation (measured)

**Design.** Workload `cpu-mixed-v1`: 48 streamed requests, Poisson arrivals (this sample's
realised rate 1.27 req/s), 60 % short (32–128 prompt / 16–48 output tokens) and 40 % long
(192–384 / 32–64); three warm-up requests excluded. SLOs: TTFT ≤ 2 s and E2E ≤ 8 s per request;
feasible = pooled failure-censored p95 TTFT ≤ 2 s and ≥ 90 % issued attainment. Space: `parallel`
∈ {1, 2, 4, 8} × `ubatch_size` ∈ {32, 64, 128, 512} (16 configurations). Baseline: one slot
(sequential decoding) with llama.cpp's default ubatch of 512. This is *not* llama.cpp's overall
default: at this commit `--parallel` defaults to `-1` (auto), which the server resolves to four
slots with a unified KV cache — a mode outside this search space (TITAN sets slots explicitly
without a unified cache) that was not measured. Budget: 14 attempts, 4 reserved for
confirmation. TPE, seed 5, shared initial design of three, one repetition per search candidate.

**Results** (`runs/cpu-llamacpp-g1`, verify 11/11; all 14 attempts succeeded, quality checks
passed, slot count/context/threads read back from the server on every attempt):

| Configuration (slots × ubatch) | goodput (req/s) | attainment | p95 TTFT (ms, censored) | median TPOT (ms) | feasible |
|---|---|---|---|---|---|
| 1 × 512 (baseline) | 0.261 | 0.250 | 8579 | 17.3 | no |
| 1 × 128 | 0.345 | 0.312 | 6521 | 14.7 | no |
| 2 × 32 / 64 / 128 / 512 | 0.393 / 0.985 / 0.799 / 0.909 | 0.33–0.79 | 2855–4625 | 25–30 | no |
| 4 × 128 / 512 | 1.234 / 1.251 | 0.979 | 1673 / 1867 | 40.2 / 42.7 | yes |
| 8 × 32 / **128** | 1.252 / **1.254** | 1.000 | 1691 / 1657 | 70.1 / 60.8 | yes |

**Confirmation** (independent sample, realised rate 1.12 req/s, arms interleaved, two runs each):
selected 8 × 128 → 1.086 req/s, attainment 1.000, pooled p95 TTFT 783 ms (**feasible**);
baseline → 0.735 req/s, attainment 0.698, p95 3192 ms (**infeasible**). Verdict
`confirmed_baseline_infeasible`.

**Interpretation.** With one CPU core, a single slot queues requests for seconds (median TTFT
4.1 s), so on these two samples the single-slot baseline missed the SLOs while four or eight slots
met them, at the price of 2.5–4× slower per-token decoding. Four caveats limit the reading:

1. *Goodput saturates.* All four feasible configurations lie within 1.6 % of each other because,
   once every request qualifies, goodput is bounded by the workload's own arrival rate. The
   objective distinguishes configurations that keep up from those that do not, but cannot rank
   those that do; the choice of 8 × 128 over 4 × 512 is not meaningful at this sample size.
2. *TPE did little.* In this 16-point space TPE re-proposed measured configurations and five of
   its six adaptive proposals were recorded random fallbacks (the selected configuration among
   them). The fallback was replaced by a nearest-unvisited rule for later studies (D12); this
   study is reported as it ran.
3. *The verdict did not replicate.* A replication declared before measuring (D17: 8 × 128
   feasible and 1 × 512 infeasible on at least 3 of 4 fresh samples) held on 2 of 4. 8 × 128 beat
   1 × 512 on every sample, but the realised arrival rate of the 48-request samples ranged from
   0.65 to 1.56 req/s for a nominal 1.0, and feasibility followed it: at the highest rate neither
   configuration met the SLOs, at the lowest both did (evidence.md § E7).
4. *The baseline is weak.* A single slot, not llama.cpp's default of four slots with a unified KV
   cache, and the 1.0 req/s operating point was not chosen by a recorded rule; 4 × 512 was feasible
   here. A baseline-infeasible verdict therefore says little about tuning versus the default.

Single-run differences between *infeasible* configurations are not interpretable: an earlier
run of the same protocol (excluded for contamination, but four of its attempts ran before the
contamination window) measured 2 × 64 at 0.698 vs 0.985 req/s and 1 × 128 at 0.129 vs 0.345 —
up to 2.7× apart — while feasible configurations reproduced within 6 % and every shared
configuration kept its feasibility verdict. The effect of `ubatch_size` is therefore read from the
transfer grids (two repetitions each, § 8): 32-token micro-batches were consistently the worst for
long prompts. llama.cpp reports the micro-batch size only at debug verbosity (`-lv 4`), which TITAN
does not enable during measurements, so it is recorded as an applied but unverified setting;
with 512-token slots and llama.cpp's clamping rule (`n_ubatch = min(n_batch, n_ubatch)`,
`n_batch = min(n_ctx, n_batch)`), no value in this search space is clamped.

## 7. Experiment 2 — cross-checking the measurement with AIPerf (measured)

AIPerf 0.14.0 replayed the identical schedule (`--fixed-schedule`) against the selected
configuration (`runs/cpu-aiperf-crosscheck`). TITAN's metrics computed from AIPerf's per-request
export match AIPerf's own summary: 48/48 requests within SLO, duration 38.2073 s vs 38.2072 s,
goodput 1.25630 vs 1.25621 req/s; percentile differences are fully explained by the quantile
definition (linear interpolation applied to TITAN's records reproduces AIPerf's p50/p95/p99
exactly). This validates the adapter's record mapping and TITAN's duration and goodput
definitions against an independent implementation. It does not show that the two load
generators impose identical load: AIPerf synthesises different prompt text, and one run per tool
cannot separate a tool effect from run-to-run noise (p95 TTFT for this configuration ranged from
741 to 1657 ms across runs). AIPerf's per-record export does not include the schedule origin;
TITAN reconstructs it, which affects only the reported client lag
([upstream issue draft](upstream_aiperf_issue_draft.md)).

## 8. Experiment 3 — workload transfer (replayed over measured grids)

**Design** (pre-declared reading rules: DECISIONS D14). Four workloads — chat-short (36 requests,
1.4/s, short prompts and outputs), rag-long (20, 0.7/s, 256–448-token prompts, short outputs),
gen-long (18, 0.6/s, 64–112-token outputs) and mixed (28, 1.0/s) — each measured on the full
4 × 4 grid with two repetitions (128 live attempts, 3950 active seconds, all succeeded, quality
passed). Leave-one-workload-out: for each held-out workload, campaigns of five methods × 20 seeds
replay the recorded grids with a six-attempt budget: random search, TPE, nearest-workload warm
start (two configurations from the most similar workload, then TPE), the same warm start from a
randomly chosen workload, and the nearest warm start with an out-of-distribution guard. Success =
a selection whose pooled reference value is feasible and ≥ 95 % of the grid's best.

**Results** (equal-weight mean attempts to target; misses count as 7): random 2.10, TPE 2.20,
transfer (nearest) **1.00**, transfer (random source) **1.00**, guarded 1.44. Both unguarded
transfer methods reached the target at the first attempt in all 80 of their campaigns; random and TPE
needed about four attempts on rag-long, where only 4 of 16 configurations reach the target
(paired difference −3.05 [−4.05, −2.10] against random). A post-hoc held-out-repetition scoring
gives the same picture (evidence.md § E4).

**Reading.** Under the pre-declared rule, H1 (warm starts need fewer attempts than random search
and TPE) is met in this scope, but the benefit is **not attributable to history**: the design had
no zero-history arm, and a fixed first guess of the largest setting (8 slots × ubatch 512, no
measurements used) is within the target on all four workloads, so it would also score 1.00
(computed post hoc from the grids, evidence.md § E4). The similarity hypothesis is **not**
supported either: warm starts from a random previously measured workload were exactly as good,
because in this family the best configurations of every workload (four or eight slots,
micro-batch ≥ 128) are near-best for every other. The 20 seeds per method also overstate the
evidence: the warm start's first proposal is the same in all 20 seeds, and gen-long and mixed have
identical target sets, so the result rests on about four workload-level outcomes. The out-of-distribution guard hurt (it disabled transfer on two workloads). TPE did not
beat random search, and 79 % of its proposals were the nearest-unvisited fallback. The bootstrap
intervals cover optimizer-seed variation over one measured grid, not measurement noise, and
chat-short was uninformative (12 of 16 configurations reach its target).

**Live confirmation** (pre-declared, D16). The warm start's first proposal and each workload's
grid-best configuration were re-measured live on fresh samples (two repetitions each). The warm
start was confirmed on chat-short, gen-long and mixed; on rag-long the fresh sample's realised
arrival rate was 22 % higher than the grid sample's and neither configuration met the SLOs. With
20–36-request Poisson cohorts, feasibility is partly a property of the sample; a stronger study
would use longer cohorts or rate-controlled arrivals and evaluate every method on several samples.

![Attempts to target](figures/transfer_attempts_to_target.svg)

## 9. Failure cases and negative results

* **The headline CPU verdict did not replicate** under its pre-declared rule (D17, 2 of 4 fresh
  samples; § 6 caveat 3). It is reported as measured, next to the original result.
* **The objective has a ceiling at fixed offered load**, so the search cannot rank feasible
  configurations (§ 6 caveat 1), and **the transfer study lacked a zero-history control**; both
  were found by the release-candidate cold review (docs/release/COLD_REVIEW.md), not by the
  project's own audit.

* **Self-inflicted contamination.** A first run of Experiment 1 overlapped a CPU-heavy job
  started by the build session itself. It was stopped, quarantined with an explanation
  (`runs/excluded/`) and re-run; the host lock now prevents TITAN processes from overlapping a
  live measurement, and load averages are recorded around every cohort.
* **TPE in tiny spaces** re-proposes measured points (§ 6); now handled by a recorded
  nearest-unvisited rule.
* **Goodput saturation** under fixed offered load (§ 6) limits what the objective can rank.
* **Tail noise.** At n = 48, p95 TTFT for one configuration ranged 741–1657 ms across runs; tail
  constraints near the limit are therefore decided partly by noise. Pooling repetitions and
  confirmation on fresh samples mitigate but do not remove this.
* **Run-to-run variance of overloaded configurations** reached 2.7× between two runs of the same
  protocol (§ 6), although feasibility verdicts reproduced.
* **Similarity did not matter** in the transfer study (§ 8): indiscriminate reuse of any measured
  workload's best configurations worked as well as nearest-workload retrieval, and the
  out-of-distribution guard cost attempts.
* **Review findings.** An independent cold review (an AI agent instance, not a human) found two High
  and fifteen Medium defects in the reviewed snapshot — e.g. never-issued requests could drop out of
  feasibility, and failed confirmation arms were mislabelled. All High and most Medium findings were
  fixed with regression tests before release; the rest are listed in limitations.md
  (`project_state/REVIEW.md`).

## 10. Threats to validity

* **External validity:** one tiny model on two shared vCPUs; CPU decoding is compute-bound in a
  way GPU decoding is not. Nothing here predicts GPU behaviour, and no GPU claim is made.
* **Shared-VM interference:** hypervisor-level neighbours cannot be excluded; pinning, the host
  lock and load-average records reduce and expose, but do not eliminate, interference.
* **Workload realism:** synthetic prompts of common words with forced output lengths;
  real traffic has shared prefixes, variable outputs and burstier arrivals.
* **Small samples:** 48-request cohorts and two confirmation runs per arm; comparisons are
  descriptive.
* **Selection on one repetition** in Experiment 1's search phase; mitigated by confirmation.
* **Replay in Experiment 3** reproduces recorded noise (two repetitions per configuration) of one
  workload sample per task; only the warm-start selections were re-measured live (3 of 4 confirmed).
* **Small cohorts make feasibility sample-dependent** (rag-long: a fresh 20-request sample arrived
  22 % faster and flipped every tested configuration to infeasible; the G1 replication's four
  48-request samples arrived at 0.65–1.56 req/s for a nominal 1.0, and its verdict followed).
* **Construct validity of the comparisons:** the CPU baseline is a single slot rather than the
  engine's default, the operating point was not chosen by a recorded rule, and the transfer study
  had no zero-history arm (a fixed first guess ties the warm start).
* **Pseudo-replication in Experiment 3:** seeds vary the comparison arms, not the warm start's
  proposal; the workload is the effective experimental unit (four of them, two with identical
  target sets).
* **Pre-declaration** lives in this repository (DECISIONS D14, D16, D17), not in an external
  registry; D14 was written after the first of four grids had finished (erratum in D14).
* **Scoring in Experiment 3** pools the repetition that selected a configuration (a sensitivity
  analysis that holds it out gives the same conclusions).

## 11. Reproduction

See README § Reproduce and [gpu_runbook.md](gpu_runbook.md) § 1: fetch the pinned llama.cpp
commit and the SHA-256-checked model with `scripts/fetch_cpu_lane_assets.sh`, authorise the
asset directory with `TITAN_ALLOWED_ROOTS`, then run `titan optimize --config
configs/cpu_llamacpp.yaml` and `titan verify`. Numbers will differ on other hardware; the
protocol, accounting and verification will not.

## 12. Next experiments

1. The GPU lane: vLLM on one authorised GPU, with `vllm bench sweep` over the same grid as the
   native baseline, compared under TITAN's metric definitions.
2. A capacity objective — the highest arrival rate each configuration sustains within the SLOs —
   to rank configurations that all keep up under a fixed load.
3. A larger transfer study (≥ 8 workloads, more varied shapes) with zero-history arms (engine
   default, a fixed largest-setting guess, a global prior over all sources), the workload as the
   experimental unit, and transfer selections re-measured live rather than only replayed.
4. Rate-controlled or much longer cohorts (hundreds of requests), 3–5 repetitions per arm and a
   parity tolerance derived from measured repeatability, so that verdicts replicate across
   samples.
5. A second device with a held-out-device protocol for hardware transfer; NVML energy as a
   separately labelled measurement.
