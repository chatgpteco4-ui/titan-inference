# Final engineering audit — titan-inference v0.1.0 (release candidate)

> **After the release (2026-12-03).** This audit describes v0.1.0. A later cold review
> ([PRINCIPAL_ENGINEER_REVIEW.md](PRINCIPAL_ENGINEER_REVIEW.md)) found two process-cleanup defects
> this audit missed — a server left running when an interrupted session had requests in flight,
> and worker processes outliving their process-group leader — both fixed on `main` with tests.

| | |
|---|---|
| Date | 2026-12-03 |
| Scope | every tracked file on branch `main` at the audit commit, the full git history, the built wheel and sdist, and the evidence directories under `runs/` (shipped separately as the evidence archive) |
| Roles requested | ML-systems engineer, CUDA engineer, software architect, security auditor, research reviewer |
| Auditor | Claude (Anthropic), an AI model |
| Companion documents | [release readiness](RELEASE_READINESS_REPORT.md) · [verified results](VERIFIED_BENCHMARK_RESULTS.md) · [limitations register](KNOWN_LIMITATIONS.md) · [security audit](SECURITY_AUDIT.md) · [release checklist](GITHUB_RELEASE_CHECKLIST.md) · [interview guide](../../dev-notes/TECHNICAL_INTERVIEW_GUIDE.md) (moved to `dev-notes/` after publication) |

> **Independence disclosure.** This audit was performed by the same AI system lineage that
> built TITAN, in the same build container. It is not a human review and is not independent in the
> organisational sense. To limit self-grading, no conclusion here rests on an earlier completion
> report: each one rests on a command executed during this audit, a value re-derived from raw
> artifacts, or code read for this audit. One earlier cold review by a separate AI agent instance
> is recorded in [project_state/REVIEW.md](../../project_state/REVIEW.md); a second one, made on the
> release candidate before publication, is in [COLD_REVIEW.md](COLD_REVIEW.md) and its dispositions
> in § 10. It found two High-severity methodological problems that this audit had missed. **A
> human code review has not taken place and is the most valuable next step.**

## 1. Verdict

| Release question | Answer | Basis |
|---|---|---|
| Can it be published as **alpha research software** (source on GitHub, clearly labelled)? | **Yes, after the owner actions in § 9.** No open Critical or High engineering defect remains. | §§ 3–8 |
| Is it **production infrastructure**? | **No.** Single-host, Linux-only, alpha; no multi-user hardening, no GPU validation, no human review. | § 4.17 |
| Can any **GPU or CUDA** claim be made? | **No.** No GPU was available; no CUDA code exists; the vLLM path ran only against a fake CLI. | § 4.4 |
| Are the **published numbers** real and reproducible? | **Yes, within their stated scope** (CPU, 135M model, one VM). Every headline value was recomputed from raw request records by an independent implementation with zero difference. | § 4.7, [verified results](VERIFIED_BENCHMARK_RESULTS.md) |
| Are the **experimental conclusions** robust? *(added in the publication round)* | **No.** The G1 verdict did not replicate under its pre-declared rule (2 of 4 fresh samples); at a fixed offered load the objective cannot rank feasible configurations; the transfer benefit is matched by a fixed guess that uses no history. All three are disclosed in the README. | § 10 |

## 2. What was executed during this audit

All commands ran on 2026-12-03 in the build container (CPython 3.13.18, 2 vCPUs, no GPU) unless a
row says otherwise. Raw outputs are in `runs/audit/` of the evidence archive. This table records
the release-candidate audit (commit `9cb8c03`); every check was re-run on the published commit in
the publication round (§ 10.3), which supersedes the counts below.

| Check | Command / tool | Result |
|---|---|---|
| Unit and integration tests | `python -m pytest -q` | **128 passed** on CPython 3.13.18 (110 s) |
| Python version matrix (fresh venvs from `git archive` of the audit commit) | `uv venv --python 3.10/3.11/3.12/3.13`, `pip install ".[tpe,dev]"`, `pytest -q` | **128 passed on each**: 3.10.20 (119 s), 3.11.15 (114 s), 3.12.13 (107 s), 3.13.18 (110 s); dependencies resolved from the declared ranges, as CI does |
| Line coverage | `coverage run -m pytest` (subprocess patching on) | **89 %** of 5,349 statements including subprocesses (562 missed); least covered: `backends/aiperf.py` 73 %, `procs.py` 75 %, `provenance.py` 75 %, `doctor.py` 76 %, `backends/live.py` 78 % |
| Lint and format | `ruff check` / `ruff format --check` on `src tests scripts`, ruff 0.16.9 and 0.17.6 (the locked version) | clean with both |
| Type check (informational, not a gate) | mypy 2.4.1, default mode | 44 errors; triaged as annotation gaps, none a reachable runtime defect (§ 4.2) |
| Static security analysis | bandit 1.9.4 on `src/` | 27 Low (B603 ×12, B311 ×10, B404 ×5), 0 Medium, 0 High; each disposed in [SECURITY_AUDIT](SECURITY_AUDIT.md) |
| Secrets in tracked files | detect-secrets 1.5.0 | 14 hits in 4 files, all false positives (model revision hashes, SHA-256 checksums, a test fixture proving literal keys are rejected) |
| Secrets and personal data in history | regex scan of `git log -p --all` (every commit on every branch) for 9 credential patterns, e-mail addresses and personal strings; path and blob inventory (`runs/audit/history_scan.json`) | no credentials; personal details (the owner's first name, details about the owner's computer) exist **only in history** → squash before publishing |
| Known vulnerabilities | pip-audit 2.10.1 on both hashed locks | 0 known vulnerabilities (6 and 20 packages) |
| Evidence integrity | `titan verify` (read-only) on every saved study under `runs/` | **668 of 668 pass**; the 650 replayed campaign studies carry two expected warnings (request records discarded by policy) |
| Independent recomputation | `python -I scripts/independent_recompute.py` (standard library only; imports no TITAN code) | 28 compared values incl. all 400 transfer campaigns re-scored from 2,400 replayed observations: **max relative difference 0.0, no feasibility or attempts-to-target mismatch** |
| Sensitivity of that check | mutation: target fraction 0.95 → 0.999 | 288 of 400 campaigns then disagree — the check is not vacuous |
| Build and metadata | `uv build`, `twine check` 7.0.0, wheel inspection | wheel and sdist built; `twine check` passed for both; the wheel contains `titan_inference/data/demo.yaml` and declares both `titan` and `titan-inference` |
| Clean install and quickstart outside the checkout | fresh venv, `pip install` of the built wheel, `titan demo`, `verify`, SIGINT → exit 130 → `resume` → `verify`; TPE without Optuna → exit 5 | all passed (CPython 3.12.13, core dependencies only — 7 packages): `doctor`, `demo`, `verify` 11/11, SIGINT → exit 130, `resume` → 0, `verify` 11/11, TPE without Optuna → exit 5 with an install hint, `titan-inference` alias works |
| Name availability | PyPI JSON API; web search | `titan-inference` unregistered on PyPI (HTTP 404, 12:55 UTC); naming conflicts noted in § 4.16 |
| Documentation cross-check | every number in README and the release documents traced to artifacts; every repository path named in docs checked to exist; link test | the documentation defects in § 5 found and fixed |
| Flakiness check | full suite repeated during the audit | one run of seven with two intermittent failures; hardened (§ 5, D-16); no failure in the twelve full-suite runs after the hardening (two local runs, the four-version matrix on two commits, two coverage runs) |

## 3. Scorecard

Scores are 0–5 against fixed anchors: **0** absent or no evidence · **1** present but unreliable ·
**2** works in narrow cases, major gaps · **3** adequate, notable gaps · **4** strong, minor gaps,
backed by executed evidence · **5** exemplary within scope, independently verified, no known gap.
Scores grade the evidence in this repository, not the design's potential.

| # | Dimension | Score | Decisive evidence |
|---|---|---|---|
| 1 | Software architecture | **4** | Clear layering: backends return raw per-request records and never compute headline metrics; a single metric module; SQLite state machine with immutable artifacts; typed, strict configuration. Minus: a few god-functions (§ 4.2). |
| 2 | Implementation quality and maintainability | **3** | ~10 k lines, consistent style, explicit error taxonomy with exit codes. Minus: 14 functions over 100 lines (`verify._run_checks` 358), 44 mypy errors, no type checker in CI. |
| 3 | Mathematical and algorithmic correctness | **4** | Hand-oracle tests of every metric; exact-rational nearest-rank quantiles; failure-censored pooled tails; confirmation verdict as a pure, re-derived function. One edge-case defect still found here (§ 5, D-1). |
| 4 | GPU optimisation and CUDA implementation | **0** | No CUDA code exists and none is claimed; no GPU was available; the vLLM launcher is tested against a fake CLI only. |
| 5 | ML model validity (surrogate search, transfer method) | **2** | Grouped leave-one-workload-out holdouts with leakage checks are sound, but TPE was mostly a recorded fallback in the 16-point space, and random-source warm starts matched nearest-workload ones: the transfer mechanism is not supported by the data. |
| 6 | Benchmark methodology and reproducibility | **4** | Pre-declared reading rules (D14, D16), confirmation on fresh samples with interleaved arms, provenance per attempt, pinned engine commit and model hash, `verify`, hashed locks, fetch script. Minus: no native-tool baseline run. |
| 7 | Numerical correctness | **5** | Independent standard-library recomputation: 0.0 relative difference on every compared value (28 values, 2,400 replayed observations); AIPerf agreement to 7.2 × 10⁻⁵ on goodput (clock origin) and identical linear p95. |
| 8 | Inference output quality assurance | **2** | Only a 4-prompt greedy exact-match smoke check against a single-slot reference; adequate to catch gross corruption, not a quality evaluation. |
| 9 | Synthetic versus genuine results | **5** | `measurement_origin` on every record; SIMULATED banners; replayed values labelled; a contaminated run quarantined with an explanation; the eligibility rule rejects mixed and `predicted` origins (no backend produces predicted values). |
| 10 | Security | **4** | Loopback-only servers, argument-array subprocesses, `yaml.safe_load`, credentials only by environment-variable name and never echoed, authorised-root path checks, no secrets anywhere. Minus: personal data in history (squash), actions not SHA-pinned, no SBOM or signed artifacts. |
| 11 | Dependency management and licensing | **4** | Two core dependencies; optional extras; hashed locks; all licences permissive; nothing third-party redistributed. Minus: locks only for CPython 3.13/x86_64; CI installs version ranges. |
| 12 | Unit, integration and regression testing | **4** | 128 tests incl. crash injection at seven points, SIGKILL/SIGINT recovery, lock contention, host-lock semantics, tamper detection, mock servers and fake CLIs; 89 % line coverage. Minus: no live-engine test in CI (by design), no property-based or mutation testing, Windows untested. |
| 13 | Installation from a clean environment | **5** | Fresh virtual environments on CPython 3.10–3.13 from a `git archive` export: 128/128 tests on each; the built wheel installs with only the two core dependencies, and the README quickstart (including interrupt and resume) works outside the checkout. |
| 14 | Documentation accuracy | **4** | Extensive, scoped, provenance-linked. This audit still found six inaccurate or stale statements (§ 5), so drift is a real risk for a document set this large. |
| 15 | Research novelty and competitive differentiation | **2** | Engineering differentiation is real (server-side search with crash-safe accounting, `verify`, confirmation, grouped-holdout transfer harness); the research result is preliminary and partly negative, and no head-to-head against AIPerf's adaptive search or `vllm bench sweep` exists. |
| 16 | GitHub repository professionalism | **4** | README with diagrams, install, quickstart, results with provenance; CONTRIBUTING, SECURITY, Code of Conduct, issue/PR templates, CI, Dependabot, changelog, Apache-2.0. Minus: CI never run on GitHub; history and authorship need owner decisions. |
| 17 | Production readiness | **2** | Alpha research tool: robust crash recovery and accounting, but single host, Linux only, no service mode, no GPU validation, no human review. |
| 18 | Breadth of empirical evidence | **2** | One CPU VM, one 135M model, one engine, 18–48-request cohorts, four synthetic-prompt workloads. Honest, but thin. |

Unweighted mean **3.3 / 5**. The mean hides what matters most to an inference-systems reader: the
**0 for GPU/CUDA** and the **2 for evidence breadth**. Treat TITAN as a carefully engineered,
honestly reported *measurement and search harness* whose performance claims are confined to one
CPU setup.

## 4. Findings by dimension

### 4.1 Software architecture — 4

* **Separation of concerns holds in the code, not only in the diagram.** Backends (`synthetic`,
  `replay`, `live`, `aiperf`) return `AttemptOutcome` with raw `RequestRecord`s; every headline
  number is computed in `metrics.py` (`cohort_metrics`, `aggregate_candidate`). `verify.py` and the
  report builder recompute from stored artifacts, so a backend cannot inflate a result.
* **State is a small explicit state machine** (`storage.py`, `study.py`): budget charged at launch
  (`budget_before/after_json` per attempt), terminal records written after artifacts, sessions with
  heartbeats, an `flock` writer lock, processes identified by `(pid, start_ticks)` so recovery never
  signals a process TITAN did not start.
* **Optimisers are pure functions of `(seed, observation history)`** (TPE replays the history into
  a fresh Optuna study at every step), which is what makes resume deterministic.
* **Configuration is strict**: unknown keys are errors, semantic validation is centralised
  (`config.semantic_errors`), and the protocol is hashed so a changed protocol cannot resume.
* Weakness: `study.py` (979 lines), `config.py` (843), `backends/live.py` (827) and
  `transfer_study.py` (790) concentrate a lot; see 4.2.

### 4.2 Implementation quality and maintainability — 3

* 34 modules, 10,078 lines (`src/`), 2,236 lines of tests, 379 functions; 14 functions exceed 100
  lines, the largest being `verify._run_checks` (358), `reporting._build` (220),
  `reporting.render_markdown` (158), `metrics.aggregate_candidate` (153) and
  `transfer_study.run_transfer_study` (150). They are readable but costly to modify safely.
* **mypy 2.4.1 (default mode): 44 errors.** The suspicious ones were read: `float(obs.objective)`
  in TPE is guarded by `Observation.executed` (a property mypy cannot narrow through); `max()` over
  optional issue times runs only after `validate_request_records` guarantees them; the remaining
  are `**kwargs` typing in the AIPerf parser, duck-typed contexts and Windows-only `msvcrt`
  attributes. None was found to be a reachable runtime defect, but the package ships `py.typed`,
  so a downstream type checker will see these. Recommendation: add mypy to CI and burn the list
  down.
* Error handling is explicit: nine exit codes (`errors.py`), `CapabilityError` for missing optional
  features, no bare `except` (ruff `BLE`), and the remaining runtime invariants are explicit
  exceptions rather than `assert` (asserts disappear under `python -O`; fixed earlier in this audit).

### 4.3 Mathematical and algorithmic correctness — 4

Re-read line by line for this audit: `metrics.py`, `stats.py`, `confirmation.py`, the incumbent
selection and eligibility rules in `study.py`, `transfer_study.reference_table` and
`analyse_campaign`.

* **Goodput** = Σ qualified / T, T from first issue to last terminal event; timeouts end at the
  timeout instant and stay in the denominator; attainment per issued and per offered request;
  SLO bounds inclusive and compared at nanosecond resolution. Correct and tested against hand
  oracles (`tests/unit/test_metrics.py`).
* **Quantiles**: nearest-rank with exact rational arithmetic (`Fraction(repr(p))`, so 0.95 × 20 is
  exactly 19); failures enter tails as +∞, so a p95 constraint is unsatisfiable above 5 % failures —
  deliberate and documented.
* **Pooling**: repetitions pooled by summing qualified counts and durations (time-weighted);
  tails pooled over all issued requests, not averaged. Correct.
* **Feasibility**: requires every repetition executed, no unsent request, available objectives
  and all constraints satisfied; constraint bounds are validated strictly positive, so the
  normalised violations cannot divide by zero.
* **Confirmation verdicts** are a pure function re-derived by `verify`; the full set (including
  the rare `confirmed`, `not_confirmed` without a baseline and `confirmed_ratio_unavailable`) is now
  documented (methodology § 8).
* **Bootstrap** (`stats.bootstrap_mean_ci`): percentile bootstrap over campaigns, indices 250 and
  9,749 of 10,000 resamples; seed-deterministic. Correct; the experimental unit (campaign, never
  request) is stated.
* **Defect found and fixed (D-1, Low):** if the *last* issued request was cancelled without a
  terminal time, `T` ended at the previous terminal event — before that request was sent —
  shortening the denominator and making the drain negative. `T` now always reaches the last issue
  (regression test `test_cancelled_last_request_cannot_end_the_cohort_before_its_issue`, which
  fails on the old code). No saved study contains such a cohort; all 668 still verify.

### 4.4 GPU optimisation and CUDA implementation — 0

* **There is no CUDA, Triton or GPU kernel code in this repository, and none is claimed.** TITAN
  tunes server *settings*; it does not implement inference.
* The vLLM launcher (`backends/live.py`: GPU presence check via `nvidia-smi -L`, `vllm serve
  --help=all` flag verification, `max_num_seqs` / `max_num_batched_tokens` mapping, log read-back)
  is exercised only against `tests/fixtures/fake_vllm`. It has never started a real vLLM server.
* What an NVIDIA reviewer would ask for first, none of which exists: a GPU run of
  `docs/gpu_runbook.md`, the same grid swept with `vllm bench sweep serve` under identical metric
  definitions, NVML energy/memory instrumentation, and KV-cache-pressure behaviour at realistic
  context lengths. The score will stay 0 until one GPU study exists.

### 4.5 ML model validity — 2

TITAN trains no model; the "models" are the search surrogates and the transfer method.

* **TPE**: in the measured G1 study 5 of 6 adaptive proposals were recorded fallbacks (TPE kept
  re-proposing measured configurations of a 16-point space); after the D12 fix the fallback is the
  nearest unvisited configuration, and in the transfer campaigns most "TPE" proposals were that
  fallback (79 %, disclosed). TPE therefore did not beat random search (2.20 vs 2.10 mean attempts
  to target) — expected in so small a space, and not evidence about TPE in larger spaces.
* **Transfer warm start**: evaluated correctly — grouped leave-one-workload-out holdouts, prior
  built only from source workloads (leakage checks in `splits.json`), equal budgets, 20 paired
  seeds, warm-start attempts charged, reading rules declared before running. The outcome
  (1.00 attempts vs 2.10 for random) is real but **random-source warm starts also scored 1.00**, so
  "similarity" is not what helped: in this family 4–8 slots with ubatch ≥ 128 are near-best for
  every workload. The guarded variant cost attempts (1.44). The bootstrap intervals describe
  optimiser-seed variability over one measured grid, not measurement noise.
* A live re-measurement on fresh samples confirmed the warm-start choice on 3 of 4 workloads; on
  rag-long the fresh sample arrived 22 % faster and no tested configuration was feasible.

### 4.6 Benchmark methodology and reproducibility — 4

Strengths: per-attempt fresh server (cold caches; `cache_prompt: false`); server and client pinned
to different cores; host-wide measurement lock; load averages recorded; effective settings read
back from `/props` and logs with unverifiable ones listed; warm-up excluded; confirmation on an
independent workload sample with seeded interleaving; analysis rules written before the data
(D14, D16); negative results reported; a contaminated run quarantined rather than deleted; the
CPU lane reproducible from a pinned llama.cpp commit and a SHA-256-checked model
(`scripts/fetch_cpu_lane_assets.sh`, hardened in this audit to verify the download before it takes
its final name).

Gaps: no native-tool baseline (AIPerf adaptive search, `vllm bench sweep`); cohorts of 18–48
requests make feasibility sample-dependent; overloaded configurations varied up to 2.7× between two
runs of the same protocol (feasible ones within 6 %); llama.cpp batch sizes are applied but cannot
be read back without debug logging; no automatic contamination rule.

### 4.7 Numerical correctness — 5

The decisive check is `scripts/independent_recompute.py`: a standard-library re-implementation of
the written definitions that imports no TITAN code. It reads raw `requests.jsonl` records, the
effective configurations, the AIPerf summary, the replay dataset and the campaign databases'
proposal order, and compares with what TITAN stored:

* the 12 G1 trials (10 search, 2 confirmation), the AIPerf cross-check, the 4 transfer reference
  tables and the 6 live transfer confirmations — identical goodput and feasibility;
* all **400 replayed campaigns**: each of their 2,400 observations recomputed from the grid
  observation it replayed; the incumbent sequence rebuilt; attempts-to-target re-scored — identical
  for every campaign, and identical equal-weight means (random 2.10, TPE 2.20, nearest 1.00,
  random-source 1.00, guarded 1.4375).

Maximum relative difference: **0.0**. Mutating the target rule makes 288 campaigns disagree, so
the comparison is discriminating. AIPerf 0.14.0's own summary agrees with TITAN's accounting of
the same records: 48/48 good requests, goodput 1.2563 vs 1.2562 req/s (difference from the
reconstructed schedule origin), identical linear-interpolation p95 TTFT.

### 4.8 Inference output quality assurance — 2

The quality gate (`backend.quality_check`) runs four greedy prompts with 16 output tokens
and requires ≥ 75 % exact prefix agreement with a single-slot reference. It passed on every
measured attempt. It can catch gross corruption from a serving change (garbage under batching,
wrong template), not subtle numeric drift, and no task-level evaluation exists. Settings that
change outputs by design (quantisation, speculative decoding) are out of scope and the code
refuses to treat such parameters as performance-only.

### 4.9 Synthetic versus genuine results — 5

Every record, attempt and report carries `measurement_origin` (`simulated`,
`measured_local_cpu`, `replayed_measured`, …); synthetic reports carry a SIMULATED banner; the
eligibility rule admits only trials whose attempts share the study's single origin and never the
`predicted` origin (a code-level rule; prediction mode is not implemented, so no backend produces
such values); replayed campaigns are labelled as
replay in every table and chart; `runs/excluded/` keeps the contaminated run with its explanation;
`VERIFIED_BENCHMARK_RESULTS.md` excludes the simulated runs entirely. No mixing was found.

### 4.10 Security — 4

Summarised from [SECURITY_AUDIT.md](SECURITY_AUDIT.md): no credentials in the tree or history; no
shell execution, `eval`/`exec`, pickle or unsafe YAML (guarded by a test); servers bound to
127.0.0.1 on ephemeral ports; credentials only by environment-variable *name*, literal keys
rejected and never echoed, the key excluded from `repr`; filesystem access limited to the working
directory plus `TITAN_ALLOWED_ROOTS` with symlinks resolved; recovery signals only processes whose
`(pid, start_ticks)` TITAN recorded. Residual: personal details in git history (squash),
tag-pinned rather than SHA-pinned CI actions, no SBOM or release signing, and run directories that
record host names and absolute paths (documented).

### 4.11 Dependency management and licensing — 4

Core: `pydantic>=2.6,<3`, `PyYAML>=6.0`. Extras: `tpe` (`optuna>=5,<6`, with a runtime version
check), `aiperf` (`==0.14.0`), `dev`. Hashed locks for CPython 3.13/x86_64 Linux
(`requirements/`). All resolved licences are permissive (MIT, BSD, Apache-2.0, PSF; `tqdm` is
MPL-2.0 AND MIT via Optuna, file-level copyleft that applies only if its files are modified and
redistributed — TITAN does neither). llama.cpp (MIT), the SmolLM2 weights (Apache-2.0) and AIPerf
(Apache-2.0) are fetched, never redistributed. Gaps: no locks for other Python versions; the CI
test job installs ranges, so a future dependency release can change results (Dependabot added to
surface this).

### 4.12 Testing — 4

128 tests (90 unit, 38 integration), 89 % line coverage including subprocesses (5,349 statements). The least covered modules are `backends/aiperf.py` (73 %), `procs.py` (75 %), `provenance.py` (75 %), `doctor.py` (76 %) and `backends/live.py` (78 %); their largest uncovered blocks drive the real AIPerf executable (exercised live in E3, not in the suite) or handle rare error branches. Notable: crash injection at seven
named points with resume; SIGKILL and SIGINT recovery; lock contention; protocol and source-change
refusal; trial timeout with late-result refusal; tamper detection for records, workloads,
effective configuration, eligibility, verdicts and uncharged attempts; AIPerf parsing against real
0.14.0 exports; llama.cpp and vLLM lifecycles against mock servers and fake CLIs; documentation
link integrity; security guards; host-lock semantics and the PID-reuse guard (both added in this audit). Gaps: live-engine tests are not in CI (they need a model and a
build — by design); no property-based tests of the metric definitions; no mutation testing of the
suite; the GPU path is protocol-tested only.

### 4.13 Installation from a clean environment — 5

From a `git archive` export of the audit commit, fresh virtual environments were created with uv for
CPython 3.10.20, 3.11.15, 3.12.13 and 3.13.18; `pip install ".[tpe,dev]"` resolved the declared ranges
from PyPI and all 128 tests passed on each. The wheel built from the same export was installed
into an empty CPython 3.12 environment with no extras (seven packages in total), and the README
quickstart ran from an empty directory outside the checkout: `doctor`, `demo`, `verify` (11/11),
`optimize` interrupted with SIGINT (exit 130), `resume`, `verify` (11/11), and a TPE request without
Optuna failing with exit 5 and an install hint. `twine check` passed for the wheel and the sdist.

### 4.14 Documentation accuracy — 4

The documentation is unusually explicit about provenance and limits, and the cross-check in this
audit traced every README number to an artifact. It nevertheless found six inaccurate or stale
statements (§ 5, D-3 to D-8), including one that understated the evidence ("transfer selections
were not re-measured live" — they were, E6) and one that overstated it ("reproduces every published
number"). A link test guards file references; nothing guards numbers in prose except the
independent recomputation script.

### 4.15 Research novelty and competitive differentiation — 2

Differentiation (documented with sources in [related_work.md](../related_work.md)): AIPerf's
adaptive search varies client-side load, not server settings, and does not resume interrupted
searches; `vllm bench sweep` runs full Cartesian grids without SLO-constrained adaptive search;
Dynamo's profiler chooses parallelism for disaggregated deployments. TITAN's contribution is
engineering — crash-safe budgeted server-side search with verifiable evidence — plus a
carefully run but small and partly negative transfer study. A reviewer would ask for the
head-to-head against `vllm bench sweep` on a GPU before accepting any claim of practical advantage.

### 4.16 GitHub repository professionalism — 4

Present: README (problem, status, install, quickstart, Mermaid and text architecture diagrams,
results with provenance and what they do not show, reproduction, GPU path, limitations,
build provenance), CONTRIBUTING, SECURITY, Code of Conduct (Contributor Covenant 2.1 by link),
issue and PR templates, CI (lint, 3.10–3.13 matrix, out-of-checkout quickstart with
interrupt/resume, build, twine check, wheel-content checks), Dependabot, changelog, Apache-2.0.
Owner decisions outstanding: authorship and history (§ 9), and the name. `titan-inference` is free
on PyPI, but "TITAN" is also an NVIDIA GPU brand, Amazon's Titan model family and the TitanML /
Doubleword "Titan Takeoff Inference Server" — an LLM inference product in the same domain — and
an unrelated PyPI project named `titan` exists (a `titan-inference` command alias was added). This
is a confusion risk, not a legal opinion.

### 4.17 Production readiness — 2

Robust where it matters for a research harness (durable state, accounting, recovery, explicit
failure). Not production infrastructure: single host and single writer, Linux only, CLI only,
no service or multi-tenant mode, no observability integration, no GPU validation, unreviewed by a
human, and a documented gap where a server started during preparation is not in the process table.

### 4.18 Breadth of empirical evidence — 2

See [VERIFIED_BENCHMARK_RESULTS.md](VERIFIED_BENCHMARK_RESULTS.md) § 5 and
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md). All live measurements: one 2-vCPU VM, one model
(SmolLM2-135M Q8_0), one engine build, four synthetic-prompt workload families.

## 5. Defects corrected during this audit

| ID | Sev. | Defect | Correction | Evidence |
|---|---|---|---|---|
| D-1 | Low | Cohort window could end before the last issue when that request was cancelled without a terminal time | `T` reaches at least the last issue (code, methodology § 4, independent script) | new test fails on old code, passes now; 668/668 studies verify |
| D-2 | Med | Distribution name `titan-inference-lab`; demo config missing from wheels (`titan demo` failed outside a checkout) | renamed `titan-inference`; demo config packaged with a parity test | `tests/integration/test_cli_surface.py`; quickstart outside the checkout |
| D-3 | Med | README claimed the independent script reproduced "every published number"; it covered only part | claim made exact; script extended to re-score all 400 campaigns | `runs/audit/independent_recompute.json` |
| D-4 | Med | limitations.md said transfer selections were never re-measured live (contradicted E6) | corrected | — |
| D-5 | Low | Confirmation verdict list incomplete in methodology | completed | — |
| D-6 | Low | Stale test counts (112) in README, evidence, technical report, portfolio, acceptance ledger, resume notes | updated to 128 | `pytest --collect-only` |
| D-7 | Med | Portfolio and CV drafts described the owner as having built and reviewed the code; no AI-assistance statement in the README | truthful wording; README section "How this repository was built" | — |
| D-8 | Low | A detail about the owner's computer in the progress log | neutralised in the tree; history to be squashed | history scan |
| D-9 | Med | Runtime invariants expressed as `assert` (vanish under `-O`) | explicit `BackendError` / `ConfigError` | bandit B101 gone |
| D-10 | Low | API key visible in the load-generator config `repr` | `repr=False` | `tests/unit/test_security.py` |
| D-11 | Low | Model download moved into place before its hash was checked | verify `.part` first | script review |
| D-12 | Low | CI: unpinned linter; Node-20 action majors | ruff pinned to the locked 0.17.6; checkout v5 / setup-python v6 (Node 24); Dependabot; wheel entry-point check | YAML parsed; steps run locally (§ 2) |
| D-13 | Low | Generic `titan` command may collide with another package's | identical `titan-inference` alias | CI wheel check |
| D-14 | Low | `doctor --json`, the packaged demo, and `verify`'s detection of edited workloads, an edited effective configuration and an uncharged attempt were untested | tests added | `tests/integration/test_cli_surface.py` |
| D-15 | Low | An API key could be sent in clear text to a non-loopback `http://` endpoint | configuration validation refuses it (https or a loopback tunnel required) | `test_api_key_is_never_sent_in_clear_text_to_a_remote_endpoint` |
| D-16 | Med | Intermittent test failure: in one of seven full-suite runs before the final matrix, two live-mock tests failed together (SIGKILL reconciliation, then fake vLLM); not reproduced in five further runs, and the first failure's output was not captured, so its root cause is **not established**. The most likely reason the pair failed together (consistent with the code, not confirmed): all tests shared the machine-wide host lock, and the SIGKILL test left its study running when it failed, so the next live test could not get the lock | each test now gets its own host lock; the SIGKILL test always kills its study and any orphaned server; its registration wait is 60 s instead of 20 s; host-lock semantics are now unit-tested (they had no test) | `tests/unit/test_hostlock.py`; final runs in § 2 |
| D-17 | Med | The PID-reuse guard — the property that recovery never signals a process TITAN did not start — had no direct test (`procs.py` was the least-covered module) | tests: a process with a mismatched start time or no recorded start time is never signalled; command names with spaces and parentheses parse; the proven identity is stopped | `tests/unit/test_procs.py` |

## 6. Open issues (not release-blocking)

| ID | Sev. | Issue | Recommendation |
|---|---|---|---|
| O-1 | Med | No human code review | Request one before any claim beyond alpha |
| O-2 | Med | No GPU execution; vLLM path protocol-tested only | Run `docs/gpu_runbook.md` on one GPU with a `vllm bench sweep` baseline |
| O-3 | Med | ~~44 mypy errors; no type checking in CI~~ **Resolved in the publication round**: mypy clean (default mode) and a CI gate | Tighten towards `--strict` |
| O-4 | Low | Long functions (14 > 100 lines) | Split `verify._run_checks` per check; split report builders |
| O-5 | Low | Locks only for CPython 3.13 / x86_64 | Generate per-version locks or a constraints file for CI |
| O-6 | Low | ~~CI actions pinned by tag~~ **Resolved**: pinned by commit SHA | Review Dependabot's proposals |
| O-7 | Low | ~~Preparation-time quality-reference server not in the process table~~ **Resolved**: registered and reconciled (tested by killing TITAN during preparation) | — |
| O-8 | Low | No automatic contamination rule | Flag attempts whose load average or client lag exceeds declared bounds |
| O-9 | Low | Batch sizes not read back from llama.cpp | Parse the `-lv 4` startup lines in a separate verification run |
| O-10 | Low | CPU affinity is applied with `preexec_fn`, which Python documents as unsafe in multi-threaded programs (servers are started from a worker thread) | Set the affinity on the child PID right after spawning, or launch through `taskset` |

## 7. What was not verified

GPU behaviour of any kind; vLLM against a real server; energy and memory; behaviour on Windows,
macOS or network filesystems; any model other than SmolLM2-135M Q8_0; any machine other than the
build VM; comparison against AIPerf's adaptive search or `vllm bench sweep`; the CI workflow on
GitHub's runners; long-run stability beyond ~70-minute studies; concurrency with other users'
workloads on a shared host.

## 8. Reproducing this audit

```bash
python -m pytest -q
ruff check src tests scripts && ruff format --check src tests scripts
bandit -r src -f json -o bandit.json            # 27 Low expected, dispositions in SECURITY_AUDIT.md
pip-audit -r requirements/lock-tpe-dev-py313-linux.txt --disable-pip --require-hashes
# with the evidence archive unpacked at the repository root:
python -I scripts/independent_recompute.py --runs runs --out recompute.json   # exit 0 = all equal
titan verify --run runs/cpu-llamacpp-g1
```

## 9. Remaining blockers (all owner decisions; none is an engineering defect)

1. **Explicit authorisation to publish** (the brief forbids publishing without it).
2. **Rewrite history before the first push**: the development history on `main` contains the owner's first
   name and details about the owner's computer. A squashed branch `release/v0.1.0` was
   prepared locally (see the checklist); publish that, not `main`.
3. **Authorship statement**: all commits are authored by the AI agent identity. Keep that truthful
   (for example the owner as committer with a `Co-Authored-By` trailer), and keep or adapt the
   README's build-provenance section; confirm the `authors` name in `pyproject.toml`.
4. **Name decision**: `titan-inference` is available on PyPI but collides in meaning with existing
   "Titan" products in the same domain (§ 4.16).
5. **First CI run on GitHub** must pass before tagging; until then the README must keep saying
   that CI has not run.

## 10. Publication round (2026-12-03, after the owner's ten evidence questions)

Before publishing, the owner asked ten questions — from "does it solve a meaningful problem?" to
"would it withstand a technical interview?" — and required an evidence-based answer to each,
correction of feasible problems and re-verification. Three things were done.

1. **A second cold review.** A separate AI agent instance that had not seen the project reviewed
   the release-candidate archives (source and evidence) under a no-modification constraint, with
   its own standard-library recomputation scripts. It reproduced every headline number (within
   2.2 × 10⁻¹⁶), confirmed the core engineering mechanisms, found no Critical defect, and reported
   19 findings: 2 High, 4 Medium, 13 Low. Its report is kept verbatim in
   [COLD_REVIEW.md](COLD_REVIEW.md); the claims it makes about the evidence were re-checked here
   before they were adopted (target sets, first proposals, offering windows, D14 timing).
2. **A pre-declared replication** of the G1 result on four fresh samples (DECISIONS D17), written
   before measuring. **Not replicated: 2 of 4 samples** (evidence § E7).
3. **Fixes, corrections and re-verification** (below).

### 10.1 Dispositions of the cold review

| ID | Sev. | Finding (short) | Disposition |
|---|---|---|---|
| F-01 | High | At a fixed offered load the objective has a ceiling (G1: 1.3011 req/s for any server), so ranking among feasible configurations is noise | **Disclosed, not fixed** — README, evidence E2, limitations E-12 and the technical report now describe the search as a feasibility search; a capacity objective is the first item of future work. Re-checked: offering window 36.892 s in all ten search attempts. |
| F-02 | High | The transfer study has no zero-history control; a fixed 8 × 512 guess also scores 1.00 | **Disclosed, not fixed** (a fair test needs a new pre-declared study). Re-checked from the grids: 8 × 512 is in all four target sets. README, evidence E4 and verified results § 3 now say history is not shown to help. |
| F-03 | Med | Pseudo-replication: one deterministic warm-start proposal per target across 20 seeds; gen-long and mixed share a target set | **Disclosed** (evidence E4, README, technical report). Re-checked from `transfer_results.json`. |
| F-04 | Med | Single-slot baseline; the runbook advised calibrating the load until only the many-slot configuration passes | **Runbook corrected; disclosed** (evidence E2, limitations E-14); the D17 replication then showed the verdict is sample-dependent. |
| F-05 | Med | `confirmed_improvement` / `confirmed_regression` fire at 2 % with n = 2 | **Disclosed** (README methodology, limitations E-7). Defaults unchanged in v0.1.0 so that stored verdicts keep re-deriving. |
| F-06 | Med | SIGTERM/SIGHUP end TITAN without stopping its server; docs overclaimed "crashes never orphan a server" | **Fixed**: both signals take the checkpointed Ctrl-C path, the attempt and session record the signal; synthetic and live-mock tests (both fail without the fix). Docs corrected. Residual: hard kill, and the instant between spawn and registration (limitations S-6). |
| F-07 | Low | Read-only SQLite URI not percent-encoded | **Fixed** (security audit H-10; test). |
| F-08 | Low | Literal credentials accepted in the two-token form | **Fixed** (H-9; parametrised test). |
| F-09 | Low | `verify` reported PASS for trial aggregates it could not recompute | **Fixed**: WARN with counts (test). |
| F-10 | Low | `resume` wrote before taking the writer lock; reports written after its release | **Fixed** (lock first, report under the lock; test). Two concurrent `create`s remain an unverified concern (S-14). |
| F-11 | Low | Unknown-feasibility trials replayed to TPE as feasible | **Fixed** (execution constraint violated; test). |
| F-12 | Low | Quickstart output collides with the evidence layout | **Fixed** (`runs/my-demo`). |
| F-13 | Low | The recompute script read SLOs from the source tree with PyYAML | **Fixed**: reads the recorded `effective_config.json`, runs from any directory; output unchanged. |
| F-14 | Low | Four documentation overclaims ("fixed afterwards", AIPerf agreement, "six points", "1 request/s") | **Fixed.** |
| F-15 | Low | D14 says "before its results" but followed the first grid | **Erratum** added under D14. |
| F-16 | Low | Confirmation arms ordered ABAB, not counterbalanced | **Disclosed** (limitations); unchanged so stored confirmations re-derive. |
| F-17 | Low | No unit test for `analyse_campaign` | **Fixed** (hand-oracle test). |
| F-18 | Low | `preexec_fn` from a worker thread | **Disclosed** (S-13, O-10). |
| F-19 | Low | CPU-lane prerequisites and absolute config paths undocumented | **Fixed** (README prerequisites; the three path-bearing configs named). |

The review's unverified concerns (shared SQLite connection, concurrent create, port race, late
thread holding the host lock, `not_issued` classification of overrunning threads, no boot
identity) are listed as S-14 in the limitations register.

**Found during re-verification (D-18).** The new live-mock SIGTERM test passed on CPython 3.13 but
failed on the 3.10 and 3.11 matrix runs: the server outlived TITAN. Cause, reproduced in isolation
on 3.10.20, 3.11.15 and 3.12.13 against 3.13.18: on CPython < 3.13 a `Thread.join` interrupted by a
signal marks the still-running thread as stopped, so the "wait up to 20 s for the backend" after
Ctrl-C returned at once — this had silently affected **Ctrl-C** since the first release, and the
documentation's claim that TITAN waits was untrue on those versions. Fixed by signalling completion
through an `Event` set in the worker's `finally`; the test now passes on all four versions.

### 10.2 What the replication changes

The G1 verdict `confirmed_baseline_infeasible` stands as a record of G1's own two samples, and
8 × 128 beat 1 × 512 on goodput and attainment in all six samples measured so far. But the claim a
reader would take from it — that at this operating point the single-slot baseline fails and the
selected configuration passes — held on only 2 of 4 fresh samples, because 48-request Poisson
samples of a nominal 1.0 req/s arrived at 0.65–1.56 req/s. The README states this next to the
original table.

### 10.3 Checks re-run on the published commit

All checks below ran on 2026-12-03 in the build container (2 vCPUs, no GPU). The test matrix,
coverage, build and quickstart ran on `ac49ff3`, the last code commit; the published tree differs
from it only in documentation and the audit records filled in afterwards. Raw outputs:
`runs/audit/` in the evidence archive (`final_verification_ac49ff3.txt` and the files named below).

| Check | Command / tool | Result |
|---|---|---|
| Tests, four interpreters | fresh `uv` environments from `git archive`, `pip install ".[tpe,dev]"`, `pytest -q` | **145 passed on each**: CPython 3.10.20 (167 s), 3.11.15 (160 s), 3.12.13 (151 s), 3.13.18 (155 s) |
| Coverage | `coverage run -m pytest` on 3.13, subprocesses measured | **90 %** of 5,428 statements (566 missed) (`coverage.txt`) |
| Lint and format | ruff 0.17.6 (the CI pin) on `src tests scripts` | clean |
| Type check | mypy 2.4.1 (the CI pin), default mode | no issues in 34 source files (`mypy.txt`) |
| Build | `uv build`, `twine check` 7.0.0, wheel inspection | wheel and sdist pass; the wheel contains the demo configuration and both entry points |
| Clean install and quickstart outside the checkout | core-only install of the built wheel (CPython 3.12.13, 7 packages) | `doctor`; `demo` → `runs/my-demo`, `verify` 11/11; SIGINT → exit 130 → `resume` → `verify` 11/11; **SIGTERM → exit 130 → `resume` → `verify` 11/11**; TPE without Optuna → exit 5; `titan-inference` alias |
| Evidence integrity | `titan verify` (read-only) on every study in the evidence archive | **677 of 677 pass**, 0 failures; the 650 replayed campaign studies warn that their request records were discarded by policy (`verify_sweep.json`) |
| Independent recomputation | `python -I scripts/independent_recompute.py` | 36 values, maximum relative difference **0.0**; 400 campaigns re-scored from 2,400 observations, 0 mismatches; includes the eight D17 studies (`independent_recompute.json`) |
| Static analysis | bandit 1.9.4 on `src/` (9,048 lines) | 27 Low (B603 ×12, B311 ×10, B404 ×5), 0 Medium, 0 High (`bandit.json`) |
| Secrets in tracked files | detect-secrets 1.5.0 | 15 hits in 4 files, all false positives (security audit § 5) |
| Known vulnerabilities | pip-audit 2.10.1 on both hashed locks | 0 in 20 packages (`pip-audit.json`) |
| Personal data in the published tree | text search of every tracked file | only the package author's first name in `pyproject.toml` (deliberate) and the public repository URL |

### 10.4 Revised scorecard

Only rows whose evidence changed are listed; all other scores in § 3 stand.

| # | Dimension | § 3 | Now | Why |
|---|---|---|---|---|
| 2 | Implementation quality and maintainability | 3 | 3 | mypy now clean and a CI gate; the long functions remain |
| 5 | ML model validity | 2 | **1** | Neither learned component shows value over a fixed rule in this evidence: TPE was mostly a fallback, and the transfer warm start is tied by a zero-history guess |
| 6 | Benchmark methodology and reproducibility | 4 | **3** | Numbers reproduce exactly, but the design has major gaps the RC audit did not weigh: the objective's ceiling, a weak baseline, an unrecorded operating point, 48-request cohorts — and the headline verdict did not replicate |
| 10 | Security | 4 | 4 | Three more Low issues found and fixed; actions SHA-pinned; still no SBOM or signed artifacts |
| 12 | Unit, integration and regression testing | 4 | 4 | 145 tests; signal handling and the campaign scorer now tested |
| 14 | Documentation accuracy | 4 | **3** | The second review found overclaims this audit had passed; corrected, but drift in a ~4,000-line document set is demonstrated |
| 16 | GitHub repository professionalism | 4 | 4 | Community files, CI with SHA-pinned actions and a type-check job, Dependabot (which opened two update PRs at publication). Minus: CI has never run on GitHub — GitHub did not start the jobs at publication (platform-side restriction on the hosting account) |

Unweighted mean 3.2 / 5 (was 3.3). The lowest scores are the ones that matter most to an
inference-systems reader: GPU/CUDA 0, ML model validity 1, evidence breadth 2.
