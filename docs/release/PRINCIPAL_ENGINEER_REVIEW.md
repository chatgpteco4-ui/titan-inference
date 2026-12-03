# Cold technical review of titan-inference v0.1.0 — GPU-inference engineer's perspective

> **Who wrote this.** A separate AI agent instance (Claude, by Anthropic) with no part in building
> TITAN, instructed to review the public repository cold and skeptically *from the perspective of* a
> principal inference-performance engineer at NVIDIA. It is **not** a review by NVIDIA or by any
> human engineer, and it implies no endorsement. Reviewed: `main` at `a063906` (tag `v0.1.0` =
> `48be9ef`) and the six release assets, on 2026-12-03, after the release. The text below is the
> reviewer's, unedited except for this header; paths such as `/tmp/review/` and the analysis run
> ids refer to the reviewer's sandbox. The maintainer's dispositions are in § 9, and every number
> that the documentation now cites from this review was recomputed independently first.

Reviewer stance: principal inference-performance engineer (TensorRT-LLM, Triton, Dynamo, vLLM,
AIPerf/GenAI-Perf, Model Analyzer, AIConfigurator, serving benchmarks and their statistics),
reviewing cold to decide whether the project deserves my team's attention.
Date: 2026-12-03. Every finding below cites a file:line or a command I ran, with its real output.
Anything I could not verify is listed in § 7.

**What I reviewed.** Public repository `chatgpteco4-ui/titan-inference`, `main` at `a063906`
(tag `v0.1.0` = `48be9ef`; `git diff --stat 48be9ef a063906` touches only
`docs/release/GITHUB_RELEASE_CHECKLIST.md` and three `project_state/` files). I also downloaded and
checked all six v0.1.0 release assets. Work was done under `/tmp/review/` only:

* `repo/`: fresh clone. The evidence archive's `runs/` was copied in next to the source.
* `dl/`: the downloaded assets. Each archive was unpacked into its own directory
  (`src-release/`, `evidence-release/`, `sdist-release/`, `wheel-release/`).
* `upstream/`: read-only sparse clones of vLLM, AIPerf, Triton Model Analyzer and AIConfigurator,
  used for the positioning section.
* `probes/`: two small scripts that I wrote to test process cleanup.

Shell commands covered the repository work (tests, lint, `titan verify`, the project's own
scripts). The statistical checks on the evidence ran in a Claude Science Python kernel in the same
cloud container. Run ids are given in § 8.

---

## 1. Verdict

TITAN is an unusually honest, well-engineered **measurement harness** wrapped around a
**measurement methodology that cannot yet support its purpose**. Several parts are good enough to
borrow:

* the attempt ledger in SQLite, with budgets charged at launch;
* failure-censored tails, explicit denominators and a provenance label on every value;
* PID-reuse-safe process ownership, crash injection at seven points, and `titan verify` plus an
  independent stdlib recomputation that reproduce every published number (I re-ran both: 677/677
  studies OK, 36 values with a relative difference of 0.0).

The science is not there yet:

* At a fixed offered load the objective cannot rank feasible configurations. The project admits
  this.
* Feasibility is decided from 48-request (and 18–36-request) cohorts. That gives a
  near-coin-flip test at the SLO boundary, and overloaded configurations never reach steady
  state.
* The headline verdict did not replicate.
* TPE in a 16-point space is mostly a fallback heuristic.
* The transfer warm start is tied by a zero-history guess.
* There is no GPU evidence. The vLLM path has only been tested against a fake CLI whose log
  format does not match current vLLM.

I also demonstrated two process-lifecycle gaps that contradict the README's signal-handling claim:
an orphaned server after a single SIGTERM, and surviving process-group members. These matter for
any multi-process GPU engine.

**Decision:** the project is not ready for my team to adopt or integrate. The audit/provenance
ideas deserve a 30-minute read as a reference design, and they would also improve tools we already
use (vLLM's `auto_tune.sh` decides P99 feasibility from 100 prompts). Revisit at v0.2 if it
delivers three things: a capacity objective with statistically sized, steady-state cohorts; one
real GPU study against native baselines (vLLM `auto_tune`/grid, AIPerf SLA-saturation, engine
defaults); and fixes for the process-cleanup gaps.

### Scores (1 = poor, 5 = excellent)

| Area | Score | One-line reason |
|---|---|---|
| Methodology | **2** | Fixed-load objective; 37-second, 48-request cohorts with no steady-state window; warm-up of 3 sequential requests; latency measured from issue time. Positives: failure-censoring, explicit denominators, ITL reported only when token-verified. |
| Statistics | **2** | Feasibility test with P(accept) = 0.57 at the boundary and 0.13 at twice the allowed exceedance (n = 48). Replication is confounded by arrival-rate draws. Confirmation uses 2 runs of one sample. Positives: pre-declared reading rules and negative results reported. |
| Search design | **2** | Objective cannot rank; 79 % of "TPE" proposals come from a fallback; no capacity search. Positives: Optuna 5.1 constraint replay is correct, resume is deterministic, budget accounting is sound. |
| Systems engineering | **4** | Strong ledger and crash-safety design. Two demonstrated cleanup gaps (M-1, M-2); `preexec_fn` used with live threads; GPU path unvalidated. |
| Code quality | **4** | ruff and mypy clean; 145 meaningful tests (7 crash points, signals, tamper detection); 90 % coverage with subprocesses. Minus: fixture invents vLLM's log format; timing-dependent signal tests; CI never ran. |
| Evidence / claims integrity | **4** | Exceptionally candid and fully reproducible from raw records. Minus: a few claims stated unconditionally, superseded numbers in layered audit docs, pre-registration timestamps unverifiable after the squash, related work that omits the closest prior art. |
| Documentation | **3** | Thorough and provenance-linked, but sprawling (about 3,900 doc lines for about 10k LOC), with portfolio and interview material and agent build notes in the public tree. |
| Novelty / positioning | **2** | Server-side SLO-constrained config search already exists (vLLM `auto_tune`, Triton Model Analyzer incl. LLM mode, SCOOT). Capacity search exists in AIPerf. What is distinctive is the audit ledger, verify and the provenance taxonomy, not the search or the transfer idea. |

---

## 2. Prioritised findings

Severity: **blocker** prevents the central use (credible SLO-constrained configuration selection)
or NVIDIA relevance. **major** materially affects validity, correctness or credibility. **minor**
has real but bounded impact. **nit** is polish. Findings marked "self-disclosed" are already
admitted in the project's own docs; they are kept because they still drive the priority order.

| ID | Sev | Category | Location | Evidence (actual code or output) | Recommended fix | Fix class |
|---|---|---|---|---|---|---|
| B-1 | blocker | Methodology / search | README.md:64-73; metrics.py:17,240; study.py:824-833 | Self-disclosed: "48 requests offered over 36.9 s cap goodput at 1.301 req/s for any server". My recomputation from the raw records: the four feasible G1 configurations score 1.2343 / 1.2507 / 1.2523 / 1.2545 req/s, and the incumbent beat 4 × 512 by one request (48 vs 47 qualified). Incumbent selection is `rows.sort(key=lambda t: (-float(t["objective_value"]), t["seq"]))`. | Replace the objective with a **capacity** objective: per configuration, the highest Poisson rate (or concurrency) at which the TTFT/TPOT attainment has a one-sided lower confidence bound ≥ target, found by bracketing plus bisection (or by AIPerf's `max-goodput-under-slo` / `smooth_isotonic` as the inner loop). Until then, call v0.1's output a "feasibility screen" in the README and CLI summary. | roadmap (v0.2.0+); fix now (doc) for the wording |
| B-2 | blocker | Statistics | metrics.py:61-70,442-488; configs/cpu_llamacpp.yaml (48 requests); transfer workloads 18–36 requests | My operating-characteristic calculation (binomial, i.i.d. requests, which is optimistic): with n = 48 the rule "nearest-rank p95 ≤ limit" allows 2 exceedances, and **P(declared OK) = 0.99 / 0.93 / 0.57 / 0.25 / 0.13** at true exceedance 1 / 2 / 5 / 8 / 10 %. "Attainment ≥ 0.90" allows 4 misses: P = 0.91 / 0.66 / **0.47** at a true miss rate of 5 / 8 / 10 %. At n = 20: P(p95 OK) = 0.74 at 5 % and 0.39 at 10 %. The sample maximum of 48 bounds the true p95 only with 91.5 % confidence and the true p99 with 38.3 %; at least 59 samples are needed for the max to be a 95 % bound on p95, and 299 for p99. Verdicts flip on single requests: replication s3102, 8 × 128 → 43/48 = 0.8958 attainment (infeasible by one request). MLPerf Inference suggests 57,344 queries for a p95 claim at 99 % confidence and a 600 s minimum run. | Make verdicts three-valued (feasible / infeasible / **inconclusive**). Base them on exact binomial (Clopper–Pearson) bounds on exceedance counts. Use sequential sampling until a decision or the budget is reached. Size cohorts to the percentile. Publish the OC curve in methodology.md now. | fix now (doc) + roadmap (v0.2.0+) |
| B-3 | blocker (NVIDIA relevance) | Evidence / GPU path | backends/live.py:424-441; tests/fixtures/fake_vllm:31-33; vLLM `vllm/entrypoints/common/startup.py:94-96`, `vllm/config/vllm.py:3123ff` (commit 0cb2bcd, 2026-12-03) | No GPU result exists (self-disclosed). The vLLM effective-config read-back is `re.search(rf"{k}=(\d+)", log)`, and the fake CLI prints `max_num_seqs={applied}`. Current vLLM logs `non-default args: %s` (a dict repr, `'max_num_seqs': N`), and its engine-config string has no `max_num_seqs`, so a real run would mark it "not observable" (`verified=False`). `max_num_batched_tokens=` does appear (`scheduler.py:395`). The test validates an invented format. | Run one real GPU study (§ 6). Replace the fixture with a captured real vLLM startup log. Parse `non-default args` plus the `KV cache size: N tokens, Maximum concurrency for M tokens per request` line (`vllm/v1/core/kv_cache_utils.py:1216-1223`), and scrape `/metrics` (`vllm:cache_config_info`, preemptions, queue depth). | roadmap (v0.2.0+); fixture: fix now (code, small) |
| M-1 | major | Systems (signals) | README.md:51-52; study.py:594-603; backends/loadgen.py:243-244; backends/live.py:735-738 | README: "Ctrl-C, SIGTERM and SIGHUP stop the server before TITAN exits." **Demonstrated false when in-flight requests outlast 20 s.** Probe `probes/probe_sigterm_orphan.py` (fake llama-server, 1 slot, 40 queued requests, one SIGTERM): `TITAN exit code 130 after 20.1 s; server pid 5441 alive after TITAN exited: True; processes.status='running'`. The next `titan resume` killed it. Cause: the main thread waits `done.wait(timeout=20.0)`, while the backend first joins every request thread (`th.join(timeout=request_timeout_s + 30)`) and only then calls `launcher.stop`. Cancellation never aborts in-flight HTTP requests. Until someone runs `resume`, a new study on the same host can start next to the orphan, which still holds its memory (and CPU or GPU, if it is still working through queued requests), because the host flock is released when TITAN exits. | On cancel, stop the server (or close the request sockets) **before** joining request threads. Make the main-thread wait cover the server stop. Add a test with slow in-flight requests. Qualify the README sentence until then. | fix now (code, small) + fix now (doc) |
| M-2 | major | Systems (GPU path) | procs.py:123-148, 151-172 | `terminate()` returns as soon as the group leader exits; SIGKILL is sent to the group only if the leader is still alive. `terminate_recorded()` acts only on the leader's identity. Probe `probes/probe_orphan.py` (leader exits on SIGTERM, forked worker ignores it): `worker pgid == leader pid: True` then `terminate() returned 0` and `worker still alive after terminate(): True`. vLLM (API server + EngineCore + TP workers), TRT-LLM (MPI ranks) and SGLang are multi-process, so a surviving worker keeps GPU memory and contaminates or OOMs the next attempt. | After the leader exits, enumerate `/proc/*/stat` for `pgrp == leader`, SIGTERM then SIGKILL the survivors, and record them as a contamination event. On GPU, wait until NVML shows the memory released before the next attempt. On resume, kill the recorded process group even when the leader has exited (check the members' start times). | fix now (code, small) |
| M-3 | major | Methodology | backends/live.py:683-699; configs (`warmup_requests: 3`); metrics.py:212-229 | Cohorts are entirely transient. In my analysis of the G1 raw records, TTFT rises through the cohort for overloaded configurations: 1 × 512, Spearman ρ(TTFT, issue order) = **+0.88** (p = 8e-17), median TTFT of the first 16 requests 1,949 ms vs the last 16, 6,348 ms. 1 × 128: ρ = +0.84. Feasible configurations show no trend (4 × 512 ρ = +0.04, 8 × 128 ρ = +0.05). The baseline's "p95 TTFT 8.58 s" is therefore a function of cohort length (an unstable queue diverges), not a property of the configuration. Warm-up is `arrival_process="closed_loop", concurrency=1` for every configuration, so batched paths are never warmed; on GPU, batch-size-dependent CUDA-graph and allocator paths would not be either. | Use a time-based warm-up at the target load. Measure in a window that excludes ramp-up and drain. Set a minimum duration (minutes on GPU) and add a steady-state check (TTFT or queue-depth trend test). Report an unstable queue as "overloaded" rather than as a finite p95. | roadmap (v0.2.0+) |
| M-4 | major | Statistics / design | README.md:207-221; docs/evidence.md § E7; project_state/DECISIONS.md:118-147; workload.py:140-143 | My calculation, realised rate (n−1)/span against Gamma(47, λ = 1). The project's generator is correct: 4,000 seeds give a 2.5–97.5 % range of [0.763, 1.368] vs the theoretical [0.766, 1.361], KS p = 0.28. But two of the four pre-declared replication samples are extreme draws: **s3102 1.559 req/s, P(rate ≥ obs) = 0.0027**; **s3105 0.649 req/s, P(rate ≤ obs) = 0.0006** (G1 search 1.274, P = 0.061). The "not replicated" outcome is therefore driven by tail draws of the nuisance variable, which the README presents as ordinary variation ("0.65–1.56 req/s against a nominal 1.0"). | Now: report each sample's realised-rate quantile next to the verdict. v0.2: remove the nuisance by design: fixed-span (rate-conditioned) Poisson schedules or identical arrival times across arms, ≥ 5 samples, and seed derivation fixed by a rule written before measuring (e.g. a hash of the declaration). | fix now (doc) + roadmap (v0.2.0+) |
| M-5 | major | Positioning / claims | docs/related_work.md:9-16; docs/technical_report.md:12-25 | The related work omits the closest prior art. I checked each upstream: (1) **vLLM `benchmarks/auto_tune/auto_tune.sh`**: grid over `max-num-seqs` × `max-num-batched-tokens`; for each configuration it decrements `--request-rate` until "P99 E2EL" ≤ `MAX_LATENCY_ALLOWED_MS`, then keeps the best throughput (auto_tune.sh:168-243; README.md:3). That is server-side, SLO-constrained, with a per-configuration capacity search. (2) **Triton Model Analyzer**: brute / quick (hill climbing) / Optuna search over model-config parameters, constraints `perf_latency_p99`, `perf_throughput`, `gpu_used_memory`, an LLM mode with GenAI-Perf TTFT/ITL, and checkpointing on SIGINT (config_search.md:24-49, 226-238, 358-375, 496-519; checkpoints.md). (3) **SCOOT** (arXiv 2408.04323): BO tuning of vLLM/TRT-LLM parameters under SLOs with hidden-constraint learning. (4) **AIPerf** `monotonic_sla` / `smooth_isotonic` planners (bisection with 2-trial agreement; PAVA+PCHIP boundary with bootstrap CI): the capacity search TITAN lacks (bayesian-optimization.md:447-458, 528-568). The technical report says the tools "do not document … SLO-constrained adaptive search". | Add these with sources and redo the differentiation honestly. TITAN's distinct contribution is the audit, accounting and provenance contract. Treat AIPerf's SLA-saturation recipes as the natural inner loop. | fix now (doc) |
| M-6 | major | Search design | optimizers/tpe.py:156-185; README.md:233-238; pyproject.toml:14 | Self-disclosed: "252 of 320 adaptive TPE proposals came from [the fallback]". With ≤ 14 trials TPE's "below" group is 1–2 trials, so in a 16-point space it re-proposes visited points. The repository advertises `bayesian-optimization` as a keyword. No tested space shows search beating an exhaustive grid ("an exhaustive grid also costs about as much", related_work.md:30-31). | For about 50 configurations or fewer: exhaustive measurement with replicate-aware racing or successive halving. Reserve model-based search (constrained, noise-aware GP-BO, e.g. BoTorch qLogNEI with outcome constraints, plus multi-fidelity with short cohorts as the low fidelity) for real GPU spaces, and demonstrate it there. Drop the BO keyword until then. | roadmap (v0.2.0+); keyword: fix now (code, small) |
| M-7 | major | Statistics / claims | confirmation.py:64-78; config.py:436; README.md:193-198 | Verdict labels such as `confirmed_baseline_infeasible` and `confirmed_improvement` rest on 2 runs of **one** sample with a 2 % parity tolerance. Same-sample spread in my recomputation: baseline 1 × 512 goodput 0.6755 vs 0.7942 (**16.2 %**), p95 TTFT 3,490 vs 2,720 ms; 8 × 128 TPOT p50 **38.1 vs 58.3 ms** across consecutive runs. methodology.md § 8 asks readers to treat these as "observed", but the labels still read as statistical confirmation. | Rename the labels (`observed_*`), or require ≥ 5 counterbalanced (ABBA) replicates across ≥ 2 samples and an interval-based decision rule. | fix now (doc) + roadmap (code) |
| m-1 | minor | Methodology | metrics.py:84-90,279-283; loadgen.py:92-97; config.py:433 | TTFT and E2E are measured from **issue** time, and client lag above `max_client_lag_ms` (default 50) only adds a warning; feasibility is unaffected. Coordinated omission is therefore not prevented. In the evidence it is immaterial: my scan shows a maximum lag of 4.45 ms across G1 and the replication. It matters for high-rate GPU runs with a thread-per-request Python client. | Also report latency from the **scheduled** time. Treat lag above the threshold like unsent requests (feasibility `unknown`). | fix now (code, small) |
| m-2 | minor | Metrics | metrics.py:452-454 | The TPOT constraint uses `tpot_conditional_on_success`, while the TTFT and E2E constraints are failure-censored. Failed or timed-out multi-token requests vanish from the TPOT tail. | Censor TPOT for issued requests that did not succeed (or document the asymmetry). | fix now (code, small) |
| m-3 | minor | Provenance | backends/live.py:344,357 | `origin = "measured_local_gpu"` is hard-coded for the vLLM launcher, and `TITAN_SKIP_GPU_CHECK=1` skips the GPU check. vLLM also has CPU builds, so a mislabelled origin is possible, which breaks the project's own "never fabricate" invariant. | Derive the origin from detected hardware (NVML device present and used). Refuse the bypass outside the test suite. | fix now (code, small) |
| m-4 | minor | Transfer | workload.py:225-230 | The transfer descriptor uses the **nominal** rate, but the measured grid samples were realised at −11 % to **+33 %** of nominal (my calculation: gen-long 0.788 vs 0.60; rag-long confirmation 0.934 vs 0.70). Retrieval distance is computed on a quantity that is not what was measured. | Use schedule-derived features (planned realised rate, burstiness) and larger cohorts. | roadmap (v0.2.0+) |
| m-5 | minor | Evidence integrity | single squashed commit `e53d97d`; project_state/DECISIONS.md D14–D17 | Pre-declaration times ("pre-declared … ≈ 14:12 UTC, before measuring") cannot be verified from the public history; the development history is private (commit message of `e53d97d`). D14 already carries an erratum on its timing. | For future pre-registrations, publish them **before** measuring: a signed tag or commit, a public issue, or OSF. | fix now (doc) |
| m-6 | minor | Tests | tests/integration/test_resume.py:165-175 | The signal tests use a fixed `time.sleep(1.2)` and assume the signal lands mid-attempt. Under subprocess coverage instrumentation all three variants failed (`assert end_reason == reason and n_int == 1` → `n_int == 0`); they passed in a plain run. CI has never run, so slow runners are untested. | Wait for an `attempt_running` event in the DB before signalling. | fix now (code, small) |
| m-7 | minor | CI | .github/workflows/ci.yml:58-59,77-81 | `timeout --preserve-status -s INT 5 titan optimize …` then `test "$code" -eq 130`: an unhandled SIGINT death also yields 130, so the check cannot tell them apart. The recompute script is only AST-parsed. Dependabot cannot refresh `requirements/*.txt`. `on: push` plus `pull_request` produces duplicate runs. | Assert the session `end_reason == 'interrupted_by_user'` (it is, locally). Run `independent_recompute.py` against the demo study. Add a `requirements/` updater, or note that it is manual. | fix now (code, small) |
| m-8 | minor | Claims / docs | release notes ("`titan verify` passes on all 677 studies"); docs/release/FINAL_ENGINEERING_AUDIT.md:38-49; requirements/README.md:15 | My sweep: `studies=677 fail=0 with_warnings=655`; the 650 campaign studies report "metrics not re-derivable here (records discarded)". The layered audit docs carry superseded counts (128 tests, 668 studies, 28 values, 89 %) next to current ones, and `requirements/README.md:15` still says "112 tests". | State "0 failures; 655 with expected warnings (records discarded by policy; re-derived via replay.json by the independent script)". Collapse the superseded tables. | fix now (doc) |
| m-9 | minor | Docs / positioning | docs/portfolio.md; docs/release/TECHNICAL_INTERVIEW_GUIDE.md; project_state/; CLAUDE.md | The public tree contains portfolio drafts ("Two-minute demonstration script"), an interview-preparation guide ("prepares you to discuss TITAN with a demanding interviewer"), and the agent's working state. To an engineering audience this signals a portfolio artifact rather than a maintained tool, and it buries the technical message. | Move this material to a separate branch or repository, or to a clearly labelled `dev-notes/`. | fix now (doc) |
| m-10 | minor | Naming / branding | docs/release/GITHUB_RELEASE_CHECKLIST.md:13; README.md (no disclaimer) | The project itself notes that "TITAN" is an NVIDIA GPU brand ("confusion risk"), yet the README, CLI help and reports headline "TITAN" with no non-affiliation statement. | Add "not affiliated with or endorsed by NVIDIA" near the top of the README. Prefer "titan-inference" in titles. | fix now (doc) |
| m-11 | minor | Packaging | pyproject.toml:6-44 | No `[project.urls]` (Homepage, Repository, Issues, Changelog); no `Programming Language :: Python :: 3.10`–`3.13` classifiers; the `dev` extra lacks mypy (CI pins it separately); the `bayesian-optimization` keyword (see M-6). | Add the URLs, version classifiers and `mypy` to `dev`. | fix now (code, small) |
| m-12 | minor | Systems | procs.py:88-101 | `preexec_fn=_pre` (CPU affinity) is used while TITAN already runs threads (heartbeat thread; the attempt worker in the AIPerf path). The Python docs warn that `preexec_fn` is not safe in the presence of threads (the child can deadlock before exec). | Wrap with `taskset -c`, or set affinity with `os.sched_setaffinity(child_pid, …)` immediately after spawn. | fix now (code, small) |
| m-13 | minor | Quality gate | backends/live.py:630-658 | Greedy exact match against a single-slot reference: 4 prompts × 16 tokens, threshold 0.75. On GPUs, batch-variant kernels legitimately change greedy continuations, so the gate will be flaky or too loose to detect real corruption. | Use token-level or logprob agreement with a tolerance, or a small task-accuracy probe. Record the engine's determinism settings. | roadmap (v0.2.0+) |
| m-14 | minor | GPU telemetry | backends/live.py:444-462 | Only `nvidia-smi --query-gpu=name,memory.total,driver_version` is captured. There are no clocks, power, temperature, throttle reasons or memory samples during the cohort, no engine `/metrics` (preemptions, KV usage, waiting queue), and no GPU-idle precheck. | Sample NVML (or DCGM) at 10 Hz into the attempt artifacts. Invalidate attempts on throttle or clock changes. Scrape engine metrics before and after the cohort. | roadmap (v0.2.0+) |
| n-1 | nit | Docs | backends/loadgen.py:6 vs :92-97 | The docstring says `issued` is taken "immediately before the request is written to the socket". It is actually taken before the connection object and the TCP connect, so TTFT includes connect time. | Fix the wording, or move the timestamp. | fix now (doc) |
| n-2 | nit | Systems | backends/live.py:54-57 | `free_loopback_port()` binds port 0, closes it, and passes the port to the server (a TOCTOU race). Readiness polling could then reach whichever process holds the port. | Give the server a per-attempt random alias and check it via `/v1/models` or `/props` before measuring. | fix now (code, small) |
| n-3 | nit | Systems | storage.py:151,409-418 | One `sqlite3` connection is shared across threads (`check_same_thread=False`). Writes are serialised by an RLock, but reads are not, so a read on the main thread can observe another thread's uncommitted transaction on the same connection. The risk is low given the short transactions. | Take the lock for reads too, or use a read-only second connection. | fix now (code, small) |
| n-4 | nit | Code quality | `mypy --strict src/titan_inference` | `Found 8 errors in 5 files` (the default config is clean, as claimed). | Optional: work towards strict mode. | roadmap (v0.2.0+) |
| n-5 | nit | Claims | release notes ("90 % line coverage") | Reproduced at **90 %** (5,428 statements, 562 missed) only with subprocess patching. In-process coverage is 79 % (`study.py` 78 %, `verify.py` 82 %). | State the method next to the number (the audit does; the release notes do not). | fix now (doc) |

---

## 3. Supporting analyses (all computed here, from the release evidence)

### 3.1 Operating characteristic of the feasibility rules

P(declared OK) against the true per-request exceedance (or miss) probability, with requests
treated as i.i.d. (optimistic: queueing makes requests within a cohort correlated).

| Rule | n | allowed | p = 1 % | 2 % | 5 % | 8 % | 10 % | 15 % | 20 % |
|---|---|---|---|---|---|---|---|---|---|
| nearest-rank p95 ≤ limit | 20 | 1 exceedance | 0.98 | 0.94 | 0.74 | 0.52 | 0.39 | 0.18 | 0.07 |
| nearest-rank p95 ≤ limit | 48 | 2 | 0.99 | 0.93 | **0.57** | 0.25 | **0.13** | 0.02 | 0.00 |
| nearest-rank p95 ≤ limit | 96 | 4 | 1.00 | 0.96 | 0.47 | 0.11 | 0.03 | 0.00 | 0.00 |
| attainment ≥ 0.90 | 20 | 2 misses | 1.00 | 0.99 | 0.92 | 0.79 | 0.68 | 0.40 | 0.21 |
| attainment ≥ 0.90 | 48 | 4 | 1.00 | 1.00 | 0.91 | 0.66 | **0.47** | 0.13 | 0.02 |
| attainment ≥ 0.90 | 96 | 9 | 1.00 | 1.00 | 0.98 | 0.76 | 0.50 | 0.07 | 0.00 |

Distribution-free facts:

* P(sample max ≥ true p95) is 0.642, 0.915 and 0.993 at n = 20, 48 and 96.
* P(sample max ≥ true p99) is 0.182, 0.383 and 0.619 at the same sizes.
* A two-sided 95 % order-statistic CI for p95 does not exist at n = 48. At n = 96 the shortest
  one is (X₍₈₇₎, X₍₉₆₎), with 97.1 % coverage.

### 3.2 Realised arrival rates of the 48-request samples (nominal 1.0 req/s)

| Sample | span (s) | realised (n−1)/span | P(rate ≤ obs) | P(rate ≥ obs) |
|---|---|---|---|---|
| G1 search (seed 101) | 36.892 | 1.274 | 0.939 | 0.061 |
| G1 confirmation | 41.958 | 1.120 | 0.763 | 0.238 |
| replication s3102 | 30.149 | **1.559** | 0.997 | **0.0027** |
| replication s3103 | 41.410 | 1.135 | 0.789 | 0.212 |
| replication s3104 | 49.395 | 0.952 | 0.348 | 0.653 |
| replication s3105 | 72.372 | **0.649** | **0.0006** | 0.999 |

Theory (n = 48): 95 % range [0.766, 1.361]. The project's generator over 4,000 seeds gives
[0.763, 1.368], KS test against Gamma(47, 1): p = 0.281. The generator is fine; the samples were
unlucky, and the design lets that luck decide the verdict.

### 3.3 Non-stationarity inside a cohort (G1 raw records)

| Attempt | Config | Spearman ρ(TTFT, issue order) | median TTFT, first 16 vs last 16 (ms) | drain / total (s) |
|---|---|---|---|---|
| A00001 | 1 × 512 | +0.88 (p = 8.2e-17) | 1,949 vs 6,348 | 9.1 / 46.0 |
| A00004 | 1 × 128 | +0.84 (p = 5.7e-14) | 1,652 vs 5,445 | 6.6 / 43.5 |
| A00002 | 4 × 512 | +0.04 (p = 0.79) | 654 vs 465 | 0.7 / 37.6 |
| A00007 | 8 × 128 | +0.05 (p = 0.73) | 409 vs 388 | 1.4 / 38.3 |
| A00012 | 8 × 128 (confirmation) | +0.32 (p = 0.024) | 324 vs 565 | 1.9 / 43.8 |

### 3.4 Run-to-run spread on the same sample (G1 confirmation, 2 runs per arm)

| Arm | Goodput | p95 TTFT (ms) | TPOT p50 (ms) |
|---|---|---|---|
| 1 × 512 | 0.6755 vs 0.7942 (16.2 %) | 3,490 vs 2,720 | 14.9 vs 13.9 |
| 8 × 128 | 1.0952 vs 1.0775 (1.6 %) | 783 vs 741 | 38.1 vs 58.3 |

### 3.5 Process-cleanup probes (scripts in `/tmp/review/probes/`)

* `probe_sigterm_orphan.py` printed `TITAN exit code 130 after 20.1 s; server pid 5441 alive after TITAN exited: True; processes.status='running'; last attempt=('interrupted', 'interrupted by SIGTERM')`, then `after titan resume (exit 0): server alive: False`.
* `probe_orphan.py` printed `leader pid 5404 worker pid 5405 worker pgid == leader pid: True` and `terminate() returned 0 | worker still alive after terminate(): True`.

---

## 4. Checked and found correct (what held up)

* **Release integrity.** `sha256sum -c SHA256SUMS` is OK for all four listed assets (src, evidence,
  wheel, sdist). The src tarball is byte-identical in content to `git archive 48be9ef`
  (`diff -rq` empty). The wheel and sdist package sources are identical to `src/` at the tag. HEAD
  differs from the tag only in docs and project_state (4 files).
* **Build and tests.** Fresh venv, CPython 3.13.18, `pip install -e ".[tpe,dev]"`: `145 passed in
  160.74s`. `ruff check src tests scripts`: "All checks passed!". `ruff format --check`: 57 files
  already formatted. `mypy` (project config): "Success: no issues found in 34 source files".
  `bandit -r src`: 27 Low, 0 Medium, 0 High (matches the claim).
* **Coverage claim.** Reproduced at 90 % with subprocess patching (see n-5).
* **Evidence verification.** `titan verify` returned OK on all 677 studies with 0 failures
  (warnings explained in m-8). The G1 study passes 11/11 checks.
  `python -I scripts/independent_recompute.py --runs runs` exits 0 with `"values_compared": 36,
  "max_relative_difference": 0.0, "campaigns_rescored": 400, "attempts_to_target_mismatches": []`.
* **Headline numbers re-derived from the raw outcome records.**
  * G1 table: 1 × 512 at 0.261 req/s, 25 %, 8,578.6 ms; 8 × 128 at 1.2545, 100 %, 1,657 ms.
  * Confirmation pooled: 67/96 = 0.698 and 0.7345 req/s (baseline); 96/88.38 s = 1.086 req/s
    (selected).
  * Goodput cap: 48/36.892 = 1.301. Realised rates: 1.274 and 1.120.
  * Replication table: all eight rows match.
  * TPOT claims: 14.7–17.3 ms with one slot vs 60.8–70.1 ms with eight; 4 × 128 at 40.2 vs
    8 × 128 at 60.8 ms (33.9 % lower).
* **Load generator kept up.** Maximum client lag was 4.45 ms across all G1 and replication
  attempts (threshold 50 ms).
* **ITL is legitimate where reported.** `token_timestamps` was true for 48/48 succeeded requests in
  every G1 and replication attempt (chunk count = server completion tokens), so the inter-chunk gaps
  really are token-level.
* **Poisson generator.** Correct; see § 3.2.
* **Optuna constraint replay.** Correct: Optuna 5.1.0 `create_trial(..., constraints=...)` exists,
  and `TPESampler._split_trials` ranks by `_get_infeasible_trial_score(trial) = sum(v for v in
  trial.constraints.values() if v > 0)`. Infeasible and failed trials are ordered by violation, as
  tpe.py documents.
* **Durability and concurrency primitives.**
  * Atomic writes: temp file, fsync, `os.replace`, directory fsync (canonical.py:94-113).
  * SQLite: `BEGIN IMMEDIATE`, `synchronous=FULL`, `journal_mode=DELETE`; exactly-once terminal
    records with late-result rejection (storage.py:449-518).
  * Locking: writer `flock` and a host-wide `flock`, the latter exclusive for live attempts.
  * Process identity: `(pid, start_ticks)` from `/proc/<pid>/stat` field 22 (procs.py:23-51), with
    reconciliation on resume. My SIGTERM probe confirms that `resume` kills the orphan.
  * Crash injection at all 7 named points, with resume equivalence asserted
    (test_resume.py:43-88).
* **Configuration safety.** `extra="forbid"` on every config section (config.py:57-58);
  `yaml.safe_load` only; argument-array subprocesses, no `shell=True`; credentials taken only from
  environment-variable names.
* **CI workflow.**
  * The pinned action SHAs match their tags: `git ls-remote` gives `fbc6f399…` for checkout
    `v5.1.0` and `ece7cb06…` for setup-python `v6.3.0`.
  * `permissions: contents: read`; concurrency group with cancel-in-progress; a 3.10–3.13 matrix.
  * The quickstart interrupt/resume sequence works locally: exit 130, resume completes, verify OK,
    session `end_reason` is `interrupted_by_user`.
* **Evidence archive hygiene.** No model weights, tokenizers or secrets: no `*.gguf`,
  `*.safetensors` or `tokenizer*` files, and no `hf_`/`ghp_`/`sk-`/`AKIA`/private-key patterns.
  Prompts are generated pseudo-text. The only personal-looking strings are `/home/claude` paths from
  the build container.
* **Honest reporting.** The README leads with the failed replication, the objective ceiling, the
  zero-history tie, TPE's fallback rate, the weak baseline and the absence of GPU evidence. That is
  rare and valuable.

---

## 5. Positioning: what is novel and what is re-implemented

| Tool | What it does that overlaps TITAN | What TITAN has that it lacks | What it has that TITAN lacks |
|---|---|---|---|
| **AIPerf** (ai-dynamo; docs at commit 2059e86) | Goodput under SLOs (DistServe formulation); BO, `monotonic_sla` and `smooth_isotonic` SLA-saturation planners with boundary CI; pooled percentiles; BoTorch constraints; Prometheus server metrics; k8s sweep controller. It searches **client-side load** and treats "the inference server as a black box" (adaptive-search.md:23). | Owning the server lifecycle per attempt, an attempt-level crash-safe budget ledger, a provenance taxonomy, `verify` | Capacity search with CIs; scale; a GPU-proven measurement stack; a mature metric catalogue |
| **vLLM `bench sweep` / `auto_tune.sh`** (commit 0cb2bcd) | `sweep serve`: grid over server params with restarts, `--resume`; `serve_workload`: serial→batch workload exploration ("our equivalent of GuideLLM's --profile sweep", sweeps.md:147); `auto_tune.sh`: server-param grid **with a per-configuration max-rate search under P99 E2EL** | Statistically careful bookkeeping (failure-censoring, explicit denominators, confirmation). Note: auto_tune decides P99 from `--num-prompts 100`, a weakness TITAN's discipline could fix upstream. | Real GPU use, engine-native knobs, a capacity objective |
| **Triton Model Analyzer** (commit f21f610) | Server-side model-config search: brute, quick (hill climbing) and Optuna modes; latency/throughput/GPU-memory constraints; LLM mode with GenAI-Perf TTFT/ITL; checkpoint and resume on SIGINT | Finer-grained audit trail and provenance | Breadth (multi-model, ensembles, BLS), GPU memory constraints, a production user base |
| **AIConfigurator → AISimulate** (commit 6cd6f96, maintenance-only) | Predicts TTFT/TPOT-SLA-optimal (disaggregated) configs from per-machine performance data and emits Dynamo/llm-d configs | Measured (not predicted) values, kept strictly separate from `predicted` | Speed (thousands of configurations), parallelism and disaggregation decisions |
| **SCOOT** (arXiv 2408.04323) | BO tuning of vLLM/TRT-LLM parameters for SLOs, with hidden-constraint learning and parallel suggestions | Open audit and recompute tooling | Demonstrated GPU results |

**Novel in TITAN:** the measurement-integrity contract (attempt ledger plus budget semantics,
failure-censored tails with explicit denominators, `measurement_origin` separation that keeps
predicted, replayed and simulated values out of selection, `verify` plus an independent
recompute). **Re-implemented or unproven:** the load generator, the TPE search (a fallback in
practice), the transfer warm start (tied by a zero-history control).

**What would interest NVIDIA engineers:**

1. Package the integrity contract as an **AIPerf plugin or wrapper**: a server-lifecycle outer
   loop around AIPerf's `max-goodput-under-slo`.
2. A **predict-then-measure** study: AIConfigurator/AISimulate predictions as warm starts, measured
   and confirmed by TITAN. This quantifies the prediction gap under strict provenance, a question
   NVIDIA actually cares about.
3. Upstream fixes to `auto_tune.sh` (sample sizes, censoring).

---

## 6. Concrete v0.2.0 suggestions (to become credible to GPU inference engineers)

1. **Objective: throughput at SLO.** Per configuration, find λ*: the highest Poisson rate (also
   report max concurrency) at which the one-sided 95 % lower confidence bound on attainment meets
   the target.
   * Attainment: P(TTFT ≤ X ∧ TPOT ≤ Y), the DistServe goodput definition with a 90–95 % target.
   * Search: exponential bracketing plus bisection with sequential (SPRT-style or Clopper–Pearson)
     stopping at each probe, or AIPerf `smooth_isotonic` as the inner loop.
   * Report λ* with its interval, output tokens/s/GPU at λ*, and TPOT p50/p90 at λ*.
   * Rank configurations by the lower bound of λ*, not by a point estimate.
2. **Measurement protocol.**
   * Time-based warm-up at the target load.
   * A steady-state window of ≥ 3–5 min per probe on GPU, excluding ramp-up and drain.
   * A stationarity check (§ 3.3 shows its absence).
   * Fixed-span or common arrival schedules across arms.
   * Latency from the scheduled time; lag above the threshold makes the run invalid.
   * ≥ 3 independent runs per point, treating runs (not requests) as replicates for CIs (batch
     means or sectioning).
   * Report CV per configuration.
   * Size samples to the percentile (MLPerf: 600 s minimum, 57,344 queries for p95 at 99 %
     confidence, early stopping allowed).
3. **Verdicts.** Three-valued (feasible / infeasible / inconclusive), with OC curves published.
   Confirmation with ≥ 5 counterbalanced (ABBA) replicates over ≥ 2 fresh samples and an
   interval-based improvement rule. Rename the `confirmed_*` labels.
4. **One real GPU study** (the experiment that matters):
   * Hardware and engines: 1× H100 or L40S, vLLM (current V1) plus TRT-LLM via `trtllm-serve`.
   * Model: Llama-3.1-8B-Instruct BF16, plus FP8 as a separate study.
   * Workloads: ShareGPT-like and two synthetic ISL/OSL mixes.
   * Search space: `max_num_seqs` × `max_num_batched_tokens` × chunked prefill × CUDA-graph
     capture sizes / `enforce_eager` × async scheduling (≈ 100–300 configurations).
   * Baselines: (a) engine defaults; (b) vLLM `auto_tune.sh` on the same grid; (c) an exhaustive
     grid with the capacity objective (ground truth); (d) AIConfigurator/AISimulate's
     recommendation; (e) TITAN's search.
   * Report GPU-hours to reach within 5 % of grid-best λ*, over ≥ 10 search seeds and with fresh
     measurement replicates.
5. **GPU telemetry and validity.**
   * NVML/DCGM sampling: SM clock, memory clock, power, temperature, throttle reasons, memory used.
   * Engine `/metrics`: preemptions, KV usage, waiting queue; plus the KV-cache-capacity log line.
   * Invalidate attempts on clock or throttle changes.
   * Idle-GPU precheck; kill group survivors (M-2) and wait for memory release.
   * Record driver, CUDA, engine build, `CUDA_VISIBLE_DEVICES`, MIG and persistence mode.
6. **Search where it can matter.**
   * Racing or successive halving for small spaces.
   * Constrained, noise-aware GP-BO (BoTorch qLogNEI with outcome constraints, heteroscedastic
     noise from the replicates) plus multi-fidelity (short probes promote to long ones) for large
     ones.
   * Transfer via multi-task GP or RGPE-style priors, always against zero-history controls
     (largest setting, vendor default, AIConfigurator prediction).
7. **Metrics alignment.**
   * Adopt AIPerf's metric names and definitions (TTFT, ITL, request latency, output throughput per
     user).
   * Publish both nearest-rank and interpolated percentiles.
   * Add tokens/s/user at SLO and, with NVML, J/token.
8. **Engineering.**
   * Fix M-1 and M-2, m-1, m-3 and m-12.
   * Get CI green once billing allows; add an end-to-end CI job running `independent_recompute.py`
     on the demo.
   * Publish to PyPI only after the GPU study.
9. **Documentation.**
   * Cut the README to one page: claims, a limits box, quickstart, links.
   * Move the portfolio and interview material and the agent state out of the tree.
   * Add the NVIDIA non-affiliation note.
   * Rewrite related work per M-5.

---

## 7. What I could not verify

* No GPU was available, so nothing about the vLLM path beyond static reading and the fake-CLI
  tests. Statements about current vLLM logging are from source at commit 0cb2bcd, not from a run.
* I did not rebuild llama.cpp or re-measure any CPU study. All measured-value checks are from the
  saved raw records.
* AIPerf 0.14.0 was not installed or run. The adapter was reviewed statically, and its fixtures
  were exercised only through the test suite.
* CI was not run on GitHub (the account restriction is stated by the project).
* Windows and macOS were not tested.
* The pre-declaration timestamps (m-5) and the 3.10–3.12 matrix results (I ran 3.13.18 only).
* Whether llama.cpp actually applied `ubatch_size`: it is unverifiable by the project's own
  account.

---

## 8. Appendix: how to reproduce these checks

```bash
# assets and integrity
cd /tmp/review/dl && sha256sum -c SHA256SUMS
git -C /tmp/review/repo archive 48be9ef | tar -x -C /tmp/review/tagtree && diff -rq /tmp/review/tagtree /tmp/review/src-release/titan-inference
# environment, tests, static checks
python3 -m venv /tmp/review/venv && . /tmp/review/venv/bin/activate && pip install -e ".[tpe,dev]" mypy types-PyYAML
python -m pytest -q; ruff check src tests scripts; ruff format --check src tests scripts; mypy; mypy --strict src/titan_inference
# evidence
titan verify --run runs/cpu-llamacpp-g1
python -I scripts/independent_recompute.py --runs runs
for d in $(find runs -name study.sqlite -exec dirname {} \;); do titan verify --run "$d" | head -1; done
# probes
/tmp/review/venv/bin/python -I /tmp/review/probes/probe_sigterm_orphan.py
/tmp/review/venv/bin/python -I /tmp/review/probes/probe_orphan.py
```

Statistical checks (Claude Science kernel in the cloud container; code and outputs are in its run
record):

* `run_gybnq9pksvtrv5g3j67t6pa13q`: realised rates and the generator test.
* `run_py7r2gdbc7erpk3x4njwqxh06j`: OC tables and per-attempt evidence.
* `run_gxtb8amf3c6ktdsc74dcg2b4p1`: TPOT claims and transfer realised rates.
* `run_q44pvynswaar4zctb8xka56s9k`: non-stationarity.

Upstream sources consulted (read-only):

* vLLM `0cb2bcd` (`benchmarks/auto_tune/`, `docs/benchmarking/sweeps.md`, `vllm/benchmarks/sweep/`,
  `vllm/entrypoints/common/startup.py`, `vllm/config/{vllm,scheduler}.py`,
  `vllm/v1/core/kv_cache_utils.py`).
* AIPerf `2059e86` (`docs/sweeping/bayesian-optimization.md`, `docs/tutorials/adaptive-search.md`).
* Triton Model Analyzer `f21f610` (`docs/config_search.md`, `docs/config.md`,
  `docs/checkpoints.md`).
* AIConfigurator `6cd6f96` (`README.md`).
* MLCommons inference rules (`inference_rules.adoc`, fetched 2026-12-03).
* SCOOT, arXiv 2408.04323 (abstract page).

---

## 9. Dispositions (maintainer's response, 2026-12-03)

*Fixed* means changed on `main` after the release, with a test where code changed; the `v0.1.0`
tag and its assets are unchanged. *Documented* means the limitation is now stated where readers
meet the claim. *Roadmap* items are in [ROADMAP.md](../ROADMAP.md). Numbers this review computed
that the documentation now quotes (operating characteristics, realised-rate quantiles, the
generator's distribution, the within-cohort TTFT trend, the maximum client lag) were recomputed
independently from the binomial and gamma distributions and from the release evidence before use.

| ID | Disposition |
|---|---|
| B-1 | **Documented** — the README calls v0.1.0's selection a *feasibility screen*; **roadmap** P1 (capacity objective ranked by its lower confidence bound). |
| B-2 | **Documented** — operating-characteristic table in methodology § 5; order-statistic limits in the limitations; **roadmap** P1/P3 (three-valued verdicts, exact bounds, sequential sampling). |
| B-3 | **Partly fixed** — the vLLM read-back parses the current `non-default args` line and records each value's source (`observed_from`); the test double prints vLLM's current format instead of an invented one (checked against vLLM's source, not a GPU run). **Roadmap** P2 (GPU study) and P3 (KV-cache line, `/metrics`). |
| M-1 | **Fixed** — cancellation abandons in-flight requests and stops the server first; the interrupted main thread waits long enough for a full stop. Regression test with requests in flight for minutes; the reviewer's probe now reports exit after 0.2 s with the server stopped. |
| M-2 | **Fixed** — the whole process group is stopped (survivors get SIGKILL and are recorded); the leader is not reaped until the group is gone; workers are registered by `(pid, start_ticks)` for `resume`; recorded workers are signalled directly. Two tests; the reviewer's probe now reports the worker gone. |
| M-3 | **Documented** (limitations; trend recomputed: ρ = +0.88 / +0.84 for the two overloaded configurations, +0.04 / +0.05 for two feasible ones). **Roadmap** P2 (time-based warm-up, steady-state windows, trend test). |
| M-4 | **Documented** — realised-rate quantiles beside each replication sample in evidence § E7 (recomputed). **Roadmap** P2 (fixed-span or shared arrival schedules, more samples). |
| M-5 | **Fixed** (docs) — related work adds vLLM `auto_tune.sh`, Triton Model Analyzer, SCOOT and AIPerf's SLA planners, each checked against its source; a novelty statement says the search is not new and the measurement-integrity contract is; the technical report's claim to the contrary is corrected. |
| M-6 | **Fixed** (presentation) — the `bayesian-optimization` keyword and topic are dropped. **Roadmap** (racing or successive halving for small spaces; constrained, noise-aware BO only where spaces are large). |
| M-7 | **Documented** — the README says the `confirmed_*` labels are observations from two runs of one sample. **Roadmap** P3 (ABBA replicates over ≥ 2 samples; rename the labels). |
| m-1 | **Documented** (methodology § 3, with the maximum observed lag of 4.45 ms). **Roadmap** (scheduled-time latency; invalidate runs whose client falls behind). |
| m-2 | **Documented** (limitations). **Roadmap** P3. |
| m-3 | **Fixed** — `TITAN_SKIP_GPU_CHECK` is refused outside the test suite and the GPU check performed is recorded. Deriving the origin from observed GPU use is **roadmap** (telemetry). |
| m-4 | **Roadmap** (schedule-derived workload descriptors). |
| m-5 | **Documented** (`project_state/README.md`, limitations). **Roadmap**: publish pre-registrations before measuring. |
| m-6 | **Fixed** — the signal tests wait for a running attempt instead of a fixed sleep. |
| m-7 | **Fixed** in part — CI checks the session's `end_reason` after the interrupt and runs on pushes to `main` only. Running the independent recomputation on a demo study in CI and keeping `requirements/` locks current are **roadmap**. |
| m-8 | **Fixed** — the stale test count is corrected; the audit already marks its superseded tables; the release notes on the release page now say "0 failures, with expected warnings" (the attached notes file is part of the unchanged assets). |
| m-9 | **Fixed** — portfolio and interview material moved to `dev-notes/`; `project_state/README.md` explains the build log and decision records. |
| m-10 | **Fixed** — non-affiliation statements in the README, the roadmap and the release notes. |
| m-11 | **Fixed** — project URLs, Python 3.10–3.13 and typing classifiers, `mypy` in the `dev` extra. |
| m-12 | **Fixed** — CPU affinity is applied to the started process's threads, not in a `preexec_fn`; test added. |
| m-13, m-14 | **Documented** (limitations). **Roadmap** P3. |
| n-1 | **Fixed** — docstring and methodology say that TTFT includes the loopback connect. |
| n-2, n-3, n-4 | **Documented** (limitations). **Roadmap** P3. |
| n-5 | **Fixed** — the release notes on the release page state the coverage method (90 % counting subprocesses, 79 % in-process). |
