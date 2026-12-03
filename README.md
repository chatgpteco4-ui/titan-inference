# titan-inference — budget-constrained inference configuration search (TITAN)

**TITAN** searches an LLM server's scheduler settings (concurrent slots or sequences, batch sizes)
for the configuration that serves the most requests *within their latency targets*, under an
explicit measurement budget, and records every attempt so that each number in its reports can
be traced to raw per-request evidence. A research extension asks whether measurements from
earlier workloads can shorten the search on a new one.

> **Status (v0.1.0, released 2026-12-03): early-stage research prototype — not production
> software.** Its measured CPU study, that study's confirmation run and a preliminary
> workload-transfer result are reported below **with the findings that limit them**: the CPU
> study's verdict did not replicate under a rule declared before re-measuring it on four fresh
> samples (2 of 4, [§ E7](docs/evidence.md)), and a fixed first guess that uses no history at all
> matches the transfer warm start ([§ E4](docs/evidence.md)). **Not GPU-validated**: no GPU was
> available where this repository was built and measured, and it contains no CUDA code.
> **CI is blocked, not passed**: GitHub has not started any workflow job, because of an
> account-level restriction on the hosting GitHub account; the same checks were run locally
> ([engineering audit § 10.3](docs/release/FINAL_ENGINEERING_AUDIT.md)). Every result states where
> it came from, and a standard-library re-implementation of the metric definitions reproduces the
> measured values — including the rescoring of all 400 transfer campaigns and the replication —
> from the raw request records ([verified results](docs/release/VERIFIED_BENCHMARK_RESULTS.md)).
>
> TITAN is an independent project. It is not affiliated with, sponsored or endorsed by NVIDIA, the
> vLLM project or the llama.cpp project; their names only identify the software TITAN works with.

**Get it:** the [v0.1.0 release](https://github.com/chatgpteco4-ui/titan-inference/releases/tag/v0.1.0)
has the source, a wheel and sdist (not on PyPI), the complete evidence archive and `SHA256SUMS`.
**Next:** the [roadmap toward v0.2.0](docs/ROADMAP.md) — a GPU capacity study with stated
uncertainty, against vLLM's and AIPerf's own search tools.

## The problem

Serving engines such as llama.cpp and vLLM ship general-purpose defaults. The
right number of concurrent sequences or the right batch size depends on the traffic (prompt
and output lengths, arrival rate) and on the hardware, and each candidate costs minutes of
exclusive hardware time to measure. Picking "the biggest number" from a sweep is unreliable in
three ways: measurements are noisy (the best of many noisy numbers is biased upwards), failures
and timeouts can silently vanish from averages, and throughput rewards configurations that finish
everything while making users wait. TITAN treats tuning as a **budgeted, constrained search**:
maximise *goodput* — requests per second that met their per-request TTFT and end-to-end limits —
subject to a failure-censored p95 TTFT limit and an attainment floor, charge every launch to a
budget that survives crashes, and re-measure the winner against a declared baseline
configuration on a fresh workload sample before calling anything an improvement.

## What exists, and how well it is verified

| Component | Verification level | Evidence |
|---|---|---|
| Study engine: typed config, metrics, durable state, budgets, retries, interrupt/resume, confirmation, reports, `verify` | **CPU-tested** — 151 unit and integration tests on `main` (145 at v0.1.0), including crash injection at seven points, recovery from SIGKILL, SIGINT, SIGTERM and SIGHUP, and tamper detection | `tests/`, [docs/evidence.md § E1](docs/evidence.md) |
| Synthetic demonstration (discrete-event simulator) | runs anywhere; every report is bannered **SIMULATED** | `titan demo` |
| llama.cpp backend (task-owned server, effective-config read-back, quality check) + native streaming load generator | **measured on this configuration** (CPU, 2 vCPUs, 135M model) | [§ E2](docs/evidence.md), `configs/cpu_llamacpp.yaml` |
| AIPerf 0.14.0 adapter (fixed-schedule replay, per-record parsing) | **measured** cross-check + versioned fixtures | [§ E3](docs/evidence.md) |
| vLLM backend (GPU lane) | implemented; tested against a fake CLI only; **not executed on a GPU** | `tests/integration/test_live_mock.py`, [docs/gpu_runbook.md](docs/gpu_runbook.md) |
| Workload-transfer warm start + grouped-holdout harness | **preliminary**: replayed over 4 measured CPU grids, selections re-measured live on fresh samples; no advantage shown over a fixed zero-history first guess (see below) | [§ E4–E6](docs/evidence.md) |
| Energy, memory, custom kernels, cross-hardware transfer | not implemented / not measured | [docs/limitations.md](docs/limitations.md) |

## What TITAN does — and the narrower research question

* **Owns the server lifecycle** for each attempt (start, readiness, warm-up, measure, quality
  check, stop), verifies that the requested settings were actually applied where the engine
  exposes them, and records processes — the server and the worker processes in its process group —
  by `(pid, start_ticks)` so that `resume` stops servers left behind by a crashed session without
  ever killing a process TITAN did not start. Ctrl-C, SIGTERM and SIGHUP abandon in-flight
  requests and stop the whole server process group before TITAN exits (within a bounded wait;
  anything left is stopped by the next `resume`).
* **Searches** with seeded random search, Optuna TPE, or a transfer warm start, all as pure
  functions of `(seed, observation history)` — so an interrupted study resumes into the same
  proposals.
* **Accounts** for every launch: budgets are charged when an attempt starts, interrupted
  attempts stay charged, retries are bounded, and a failed or infeasible configuration can never
  become the incumbent.
* **Confirms** the selection against the declared baseline on an independent workload sample,
  arms interleaved, and reports a verdict rather than a cherry-picked ratio. With the default two
  runs of one sample, its `confirmed_*` labels are observations, not statistical confirmation
  ([limitations](docs/limitations.md)).
* **Explains itself**: Markdown/HTML reports are rebuilt from saved artifacts only, and
  `titan verify` recomputes every metric from the raw request records.

**What the objective can and cannot rank.** Goodput is measured at a fixed offered load, so every
configuration that keeps up with the arrivals is capped near the offered rate: in the CPU study
below, 48 requests offered over 36.9 s cap goodput at 1.301 req/s for any server. Feasible
configurations then differ by about one request and by how fast the last requests drain. In
practice TITAN's search is a **feasibility search** — it finds configurations that meet the SLOs at
the declared load — and its choice among feasible configurations carries little information: read
v0.1.0's selection as a *feasibility screen*, not a ranking. With 48-request cohorts even the
screen is noisy: a configuration whose true p95 sits exactly at the limit passes 57 % of the time
([methodology § 5](docs/methodology.md)). A
capacity objective, the highest arrival rate at which a configuration still meets an attainment
target ([DistServe](https://arxiv.org/abs/2401.09670)'s goodput, which AIPerf's
`max-goodput-under-slo` recipe applies to client concurrency), would rank them; TITAN does not
implement it.

Research question (tested only in the scope stated in § E4): *for a new workload, does starting
the search from the best configurations of the most similar previously measured workload reach a
near-optimal feasible configuration in fewer measured attempts than random search or cold-start
TPE, under the same per-workload budget?*

TITAN is deliberately thin. It reuses AIPerf as an optional load generator, Optuna for TPE,
llama.cpp/vLLM as engines, and SQLite for state. **Searching server settings under latency
constraints is not new** — vLLM's `auto_tune.sh` (with a per-configuration request-rate search),
Triton Model Analyzer and SCOOT do it, the first two with GPU measurements — and TITAN's search
and transfer warm start have not been shown to beat simple baselines. What is distinctive is the
measurement-integrity contract: a crash-safe attempt ledger and budget, failure-censored tails with
explicit denominators, provenance labels that keep simulated, replayed and predicted values out of
selection, and `titan verify` plus an independent recomputation of every number. Sources and a
tool-by-tool comparison: [docs/related_work.md](docs/related_work.md).

## Install

Linux, CPython 3.10–3.13 (the test suite passed on 3.10.20, 3.11.15, 3.12.13 and 3.13.18). The core
depends only on `pydantic` and `PyYAML`. The package is not on PyPI yet; install from a checkout:

```bash
pip install .            # core
pip install ".[tpe]"     # + Optuna TPE (requires Optuna >= 5)
pip install ".[dev]"     # + pytest and ruff
```

The command is installed as `titan` and, identically, as `titan-inference` (use the latter if another
package on your system also provides a `titan` command). Hash-pinned locks for CPython 3.13 on x86_64
Linux are in [`requirements/`](requirements/README.md).

## Quickstart (tested in a fresh virtual environment)

```bash
cd titan-inference
python3 -m venv .venv && . .venv/bin/activate
pip install .
titan doctor                          # what this machine can run (GPU evidence is graded)
titan validate-config configs/demo.yaml
titan demo --output runs/my-demo      # synthetic, takes seconds, bannered SIMULATED
titan verify --run runs/my-demo       # recomputes every metric from the saved records
```

`runs/my-demo/report/report.html` opens in any browser. (`runs/demo` is taken if you unpacked the
evidence archive into the checkout; TITAN never overwrites a study.) Then try an interruption. Slow the
simulator down so there is time to press Ctrl-C, interrupt, and resume:

```bash
titan optimize --config configs/demo.yaml --output runs/s1 --set backend.simulated_wall_seconds_per_attempt=1
# press Ctrl-C after a few attempts (exit code 130: state checkpointed; SIGTERM/SIGHUP behave the same)
titan resume --run runs/s1            # same study, remaining budget, interrupted attempt still charged
titan verify --run runs/s1
```

Run the tests with `pip install ".[tpe,dev]" && python -m pytest -q`. AIPerf (`.[aiperf]`) is large;
install it in its own environment as described in the runbook.

## Architecture

```mermaid
flowchart LR
    CLI["titan CLI<br/>doctor · validate-config · demo · optimize<br/>benchmark · resume · report · verify · transfer-study"]
    CFG["Typed configuration<br/>validated, hashed"]
    ENG["Study engine<br/>search → confirmation → finalise<br/>budgets · retries · recovery"]
    OPT["Optimizers<br/>random · grid · TPE · transfer warm start"]
    BE["Backends<br/>synthetic · replay · llama.cpp · vLLM · endpoint"]
    LG["Load generators<br/>native streaming client · AIPerf"]
    ST[("StudyStore<br/>SQLite + immutable artifacts")]
    REP["Reports and verify<br/>rebuilt from artifacts only"]
    CLI --> CFG --> ENG
    ENG -- "observation log" --> OPT
    OPT -- "proposal" --> ENG
    ENG -- "attempt" --> BE
    BE --> LG
    BE -- "raw per-request records" --> ENG
    ENG -- "state transitions" --> ST
    ST --> REP
```

The same flow in plain text:

```text
titan CLI ──► config (typed, validated, hashed) ──► Study engine ──► report / verify
                                                     │    ▲
                    proposals ◄── optimizers ◄───────┤    │ state transitions
                    (random · grid · TPE · transfer) │    │
                                                     ▼    │
                          backends ──► raw per-request records ──► StudyStore (SQLite + artifacts)
                          synthetic · replay · llama.cpp · vLLM · endpoint
                          load generator: native | AIPerf
```

| Responsibility | Modules |
|---|---|
| Specification | `config.py`, `searchspace.py`, `workload.py` |
| Evaluation | `backends/` (`synthetic`, `replay`, `live`, `loadgen`, `aiperf`) |
| Optimisation | `optimizers/` (`random_search`, `tpe`, `transfer`) |
| State | `storage.py`, `budgets.py`, `procs.py`, `hostlock.py`, `study.py` |
| Analysis | `metrics.py`, `stats.py`, `transfer_study.py` |
| Interface | `cli.py`, `reporting.py`, `svgplot.py`, `verify.py`, `doctor.py` |

Backends return raw per-request records and evidence; they never compute headline metrics.
Details, the study directory layout and the crash-safety protocol: [docs/architecture.md](docs/architecture.md).

## Example result — measured on a CPU, with provenance

> **Measured on this configuration only:** llama.cpp `llama-server` 1.1.0-dev (commit
> `32da68d`, CPU build) serving SmolLM2-135M-Instruct Q8_0 with **one thread pinned to one core**
> of a 2-vCPU cloud VM (Intel Xeon @ 2.30 GHz, no GPU); load generator pinned to the other core.
> Study `runs/cpu-llamacpp-g1`, TITAN git `2e3fc77` (clean tree), `titan verify` 11/11 checks.

Workload: 48 streamed requests, Poisson arrivals at a nominal 1.0 req/s (realised: 1.27 req/s on the
search sample, 1.12 req/s on the confirmation sample), 60 % short / 40 % long prompts. SLOs per
request: TTFT ≤ 2 s and end-to-end ≤ 8 s. Feasible means pooled p95 TTFT (failures counted as
infinite) ≤ 2 s and ≥ 90 % of issued requests within SLO. Budget: 14 attempts, TPE. Search
space: 1/2/4/8 slots × ubatch 32/64/128/512. Baseline: a single-slot server with llama.cpp's
default ubatch of 512. (llama.cpp's own default at this commit is `--parallel -1`, which
resolves to four slots sharing a unified KV cache; that mode is outside this search space and
was not measured.)

| | slots × ubatch | goodput (req/s) | SLO attainment | p95 TTFT | feasible |
|---|---|---|---|---|---|
| Baseline (search sample, 1 run) | 1 × 512 | 0.261 | 25 % | 8.58 s | no |
| Selected (search sample, 1 run) | 8 × 128 | 1.254 | 100 % | 1.66 s | yes |
| **Confirmation**, baseline (fresh sample, 2 runs pooled) | 1 × 512 | 0.735 | 70 % | 3.19 s | no |
| **Confirmation**, selected (fresh sample, 2 runs pooled) | 8 × 128 | 1.086 | 100 % | 0.78 s | **yes** |

Verdict on these samples: `confirmed_baseline_infeasible` — the single-slot baseline missed the
SLOs on both samples, and the selected configuration met them on a sample it was not chosen on.
Goodput values from different workload samples are not comparable with each other (each is bounded
by its own arrival rate). The price of concurrency is visible too: per-token decode time rose from
about 15–17 ms with one slot to 60–70 ms with eight. An AIPerf 0.14.0 replay of the same schedule
against the selected configuration served 48/48 requests within SLO; AIPerf's own summary
(1.2562 req/s) agreed with TITAN's parsing of AIPerf's per-request export (1.2563 req/s), which
checks the adapter. TITAN's native load generator had measured the same configuration at
1.254 req/s with a p95 TTFT of 1.66 s against AIPerf's 1.11 s; one run per tool cannot separate a
tool effect from noise (§ E3).

**Did the verdict replicate? Not under the pre-declared rule.** Before re-measuring, DECISIONS D17
declared it replicated if, on at least 3 of 4 fresh samples of the same workload distribution,
8 × 128 is feasible and 1 × 512 is not. That held on 2 of 4 (one run per arm and sample):

| Fresh sample (seed) | realised rate | 8 × 128: attainment, p95 TTFT | 1 × 512: attainment, p95 TTFT |
|---|---|---|---|
| 3102 | 1.56 req/s | 0.90, 2.34 s — infeasible | 0.15, 16.4 s — infeasible |
| 3103 | 1.14 req/s | 1.00, 1.13 s — feasible | 0.29, 8.63 s — infeasible |
| 3104 | 0.95 req/s | 0.96, 1.72 s — feasible | 0.77, 4.90 s — infeasible |
| 3105 | 0.65 req/s | 1.00, 0.82 s — feasible | 0.96, 1.81 s — feasible |

8 × 128 had the higher attainment and goodput on every sample, but whether a configuration "meets
the SLOs" depends on how fast a 48-request Poisson sample happens to arrive (0.65–1.56 req/s
against a nominal 1.0). The verdict above describes G1's own samples, not a replicated property of
the operating point ([§ E7](docs/evidence.md)).

**What the search could and could not tell apart.** All ten search attempts offered the same 48
requests over 36.9 s, so no configuration could exceed 1.301 req/s. The four feasible ones scored
1.234–1.254 req/s: the selected 8 × 128 beat 4 × 512 by 0.3 % (48 rather than 47 requests within
SLO), while 4 × 128 had a 34 % lower per-token decode time (TPOT p50 40 vs 61 ms). The baseline is also a weak one:
llama.cpp's real default (four slots sharing a unified KV cache) was not measured, 4 × 512 — four
slots with the default ubatch, but separate caches — was feasible in the search, and how the
1.0 req/s operating point was chosen is not recorded.

![Search progress of the measured CPU study](docs/figures/g1_search_progress.svg)

What this does **not** show: anything about GPUs, larger models or other engines; a
significance claim (two confirmation runs per arm); or TPE's adaptivity — in this small
16-configuration space TPE kept re-proposing measured configurations and fell back to recorded
random choices, and the selected configuration came from one. [DECISIONS D12](project_state/DECISIONS.md)
replaced the random fallback with the nearest unvisited configuration, which is still a fallback: in
the transfer campaigns 252 of 320 adaptive TPE proposals came from it rather than from TPE.

## Workload-transfer result (preliminary)

Four workloads (chat-short, rag-long, gen-long, mixed) were each measured on the full 16-point
grid twice (128 live attempts on the same CPU setup). Holding out one workload at a time, 20
seeded search campaigns per method replayed those measurements with a six-attempt budget; the
reading rules were written down before the campaigns ran (DECISIONS D14).

| Mean attempts to reach 95 % of the best feasible goodput (misses count as 7) | random | TPE | warm start, nearest workload | warm start, random workload | fixed first guess 8 × 512, no history (post hoc) |
|---|---|---|---|---|---|
| chat-short / rag-long / gen-long / mixed | 1.05 / 4.05 / 1.65 / 1.65 | 1.05 / 4.00 / 1.90 / 1.85 | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 |
| equal-weight mean | 2.10 | 2.20 | 1.00 | 1.00 | 1.00 |

The last column was computed after the campaigns, from the same grids: 8 slots × ubatch 512 is
feasible in both recorded repetitions and within 95 % of the best on every workload.

![Attempts to target per held-out workload](docs/figures/transfer_attempts_to_target.svg)

What it shows, *for this workload family on this machine*: the warm start reached the target with
its first attempt on every workload, where random search and TPE needed 2.1–2.2 attempts on average
(≈ 4 on rag-long, where only 4 of 16 configurations are good enough). What it does **not** show is
that *history* helped: the space has a good region shared by every workload here, so the largest
setting, chosen with no measurements at all, does just as well, and warm starts from a randomly
chosen workload did too — workload *similarity* did not matter either. The evidence is also thinner
than "20 seeds × 4 workloads" suggests: each warm-start arm made the same first proposal in all 20
seeds, and gen-long and mixed have identical target sets, so the result rests on about four
workload-level outcomes. TPE did not beat random search (most of its proposals in this tiny space
were a recorded fallback), the out-of-distribution guard cost attempts, and the intervals reflect
optimizer seeds over one measured grid, not measurement noise.
A pre-declared live re-measurement on **fresh** workload samples confirmed the warm-start choice
on 3 of 4 workloads; on rag-long the fresh sample arrived 22 % faster and *no* tested
configuration met the SLOs, a reminder that 20-request cohorts make feasibility sample-dependent.
Details: [§ E4–E6](docs/evidence.md).

## Reproduce

* **Demo:** the quickstart above (`python scripts/reproduce_demo.py` does the same in one step).
* **Check the published numbers yourself:** unpack the evidence archive next to the source and run
  `titan verify --run <study>` on any study, or `python -I scripts/independent_recompute.py`, which
  re-implements the metric definitions without importing TITAN, recomputes the headline values and
  re-scores every replayed transfer campaign from the raw request records, and exits non-zero on any
  disagreement with what TITAN stored.
* **The measured CPU study** (≈ 11 minutes of measurements on 2 vCPUs, plus a one-off ~10-minute
  llama.cpp build). Prerequisites: Linux, git, CMake, Ninja, a C/C++ compiler, curl and
  `sha256sum`; about 0.5 GB of disk:

  ```bash
  scripts/fetch_cpu_lane_assets.sh /abs/path/titan-external   # pinned llama.cpp commit + SHA-256-checked model
  export TITAN_ALLOWED_ROOTS=/abs/path/titan-external
  # edit configs/cpu_llamacpp.yaml (and configs/transfer/cpu_base.yaml, configs/cpu_llamacpp_aiperf.yaml
  # if you use them): they carry this machine's /home/claude/titan-external paths; point server_binary
  # and model_path under your directory, and the CPU affinities at your machine
  titan optimize --config configs/cpu_llamacpp.yaml --output runs/cpu-study
  titan verify --run runs/cpu-study
  ```

  On different hardware the numbers will differ. Choose the arrival rate by a rule written down
  before the search (for example a fixed fraction of the rate the engine's default configuration
  sustains), not by tuning until the baseline fails (docs/gpu_runbook.md § 1).
* **Transfer study:** `titan transfer-study --config configs/transfer/cpu_study.yaml --output runs/transfer-cpu`
  (≈ 70 minutes of grid measurements, resumable), or the synthetic version in seconds:
  `configs/transfer/synthetic_study.yaml`.

## Running on a GPU

Use [docs/gpu_runbook.md](docs/gpu_runbook.md) § 2: install TITAN into the same environment as a
CUDA-enabled vLLM, check `titan doctor --json`, copy `configs/gpu_smoke.example.yaml`, fill in the
model and your vLLM version's defaults, then `titan benchmark` (smoke) and `titan optimize`.
Before claiming TITAN beats anything, run the native baselines (vLLM's `auto_tune.sh` and
`vllm bench sweep serve` over the same grid) under the same metric definitions. None of this has
been executed yet. TITAN reads back vLLM's settings from its current start-up log format, checked
against vLLM's source rather than a GPU run; the planned first GPU study is in the
[roadmap](docs/ROADMAP.md) (P2).

## Methodology and baselines

* Goodput = requests meeting **all** per-request SLOs ÷ (last terminal event − first issue),
  with timeouts and errors kept in the denominator; attainment is reported per *issued* and per
  *offered* request. Quantiles are nearest-rank on exact values; tails are failure-censored.
* Repetitions of a configuration are pooled; a configuration is feasible only if every
  repetition executed and the pooled constraints hold.
* Confirmation verdicts are descriptive: the default 2 % parity tolerance and two runs per arm are
  well below the measured run-to-run variation (5–15 % for the same configuration), and arms are
  interleaved ABAB rather than counterbalanced.
* Baselines: a declared baseline configuration (always measured first), seeded random search, cold-start TPE,
  and — for transfer — warm starts from randomly chosen sources. All methods get the same
  per-workload attempt budget; warm-start attempts are charged like any other.

Definitions and protocols: [docs/methodology.md](docs/methodology.md). Every number cited in this
README: [docs/evidence.md](docs/evidence.md).

## Limitations

CPU-only measurements with a 135M model on a shared cloud VM; no GPU, energy, memory or kernel
evidence; the objective cannot rank feasible configurations at a fixed load; 48-request Poisson
cohorts make feasibility verdicts depend on the sample (the CPU verdict did not replicate);
transfer results cover one model, one machine and four synthetic-prompt workloads and show no
advantage over a fixed first guess; confirmation is descriptive; cohorts of overloaded
configurations never reach steady state, so their tails depend on cohort length; llama.cpp batch
sizes are applied but cannot be read back from the server; no GPU telemetry; Linux is the only
tested platform; study directories must live on a local POSIX filesystem (not OneDrive/Dropbox).
Full list: [docs/limitations.md](docs/limitations.md).

## Learn the code

[docs/learning_guide.md](docs/learning_guide.md) walks the execution path from the CLI to the
report, explains the metrics and search methods against the actual functions, and ends with
interview-style questions and three hands-on exercises.

## Release documents

The release audit lives in [`docs/release/`](docs/release/): the
[engineering audit](docs/release/FINAL_ENGINEERING_AUDIT.md),
[release readiness report](docs/release/RELEASE_READINESS_REPORT.md),
[verified benchmark results](docs/release/VERIFIED_BENCHMARK_RESULTS.md),
[known limitations](docs/release/KNOWN_LIMITATIONS.md),
[security audit](docs/release/SECURITY_AUDIT.md),
[GitHub release checklist](docs/release/GITHUB_RELEASE_CHECKLIST.md) and the
[cold technical review of v0.1.0](docs/release/PRINCIPAL_ENGINEER_REVIEW.md) with its dispositions.
The maintainer's portfolio notes and interview preparation are kept apart, in [`dev-notes/`](dev-notes/).

## How this repository was built

TITAN was designed, implemented, measured and documented by an AI coding agent (Claude, by
Anthropic) working from a written engineering brief supplied by the maintainer, in a cloud
container without a GPU. The design decisions and two cold reviews by separate AI agent instances
are kept in the repository: the first with its dispositions in
[`project_state/REVIEW.md`](project_state/REVIEW.md), the second, made on the release candidate, in
[`docs/release/COLD_REVIEW.md`](docs/release/COLD_REVIEW.md). The second review found the
objective's ceiling, the missing zero-history control, the pseudo-replication and the signal
handling gap that the project's own audit had missed. A third, made after the release from a
GPU-inference engineer's perspective (by an AI agent, not by NVIDIA or any human engineer), is in
[`docs/release/PRINCIPAL_ENGINEER_REVIEW.md`](docs/release/PRINCIPAL_ENGINEER_REVIEW.md) with its
dispositions; it demonstrated two process-cleanup gaps, now fixed on `main`. No human has reviewed
the code yet: treat this release accordingly, and see the
[engineering audit](docs/release/FINAL_ENGINEERING_AUDIT.md) for what was and was not verified.

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md): tests and `ruff` must pass, new metrics need an
independent hand-calculated oracle test, and no change may let a failed, simulated or predicted
value reach an incumbent. TITAN's original code is licensed under **Apache-2.0** ([LICENSE](LICENSE)),
chosen for its explicit patent grant and compatibility with the ecosystem it builds on.
Third-party components keep their own licences and are not redistributed here: llama.cpp (MIT,
built from source by the fetch script), SmolLM2-135M-Instruct weights (Apache-2.0, downloaded),
AIPerf (Apache-2.0, optional), Optuna (MIT, optional), pydantic and PyYAML (MIT).
