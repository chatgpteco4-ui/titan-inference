<!--
Kept verbatim as delivered, apart from this preface. Line references point into the reviewed
release-candidate archive (squashed commit 830a627's tree), not into later commits. Dispositions of
every finding: FINAL_ENGINEERING_AUDIT.md § 10.1.
-->

> **About this document.** This cold review was written on 2026-12-03 by a separate instance of an
> AI agent (Claude), started without access to the project's build history, commissioned by the
> build agent before publication as the owner's instructions asked. The "senior review" roles it names are review perspectives, **not a human
> reviewer**. It reviewed the release-candidate archives under a no-modification constraint. Every
> finding's disposition — fixed, disclosed or open — is in
> [FINAL_ENGINEERING_AUDIT.md § 10.1](FINAL_ENGINEERING_AUDIT.md); the numbers it quotes describe
> the release candidate (for example, its 44 mypy errors and 128 tests were later 0 and 145).

# Cold review: titan-inference v0.1.0 (release candidate)

**Reviewer:** independent senior review (ML systems, inference serving, statistics, Python architecture, security). I had not seen the project before this review.
**Date:** 2026-12-03.
**Materials:** `titan-inference-0.1.0-src.tar.gz` and `titan-inference-0.1.0-evidence.tar.gz`, unpacked to `/tmp/titan-cold-review/titan-inference/`.
**Constraints kept:**
- Nothing under `/home/claude/titan-inference-lab` was modified.
- No git commands, no network publishing.
- None of these were run: integration tests, `optimize`, `transfer-study`, servers.
- The unit tests ran once and `independent_recompute.py` ran once.
- `titan verify` ran on 6 studies.
- My own recomputation scripts are in `/tmp/titan-cold-review/review-scripts/`. They use only the standard library, run with `python3 -I`, and import no TITAN code.

## Executive summary

**The numbers are real and reproducible from the shipped artifacts.** I wrote my own recomputation and checked:
- all 14 G1 attempts and both pooled confirmation arms;
- the four transfer reference tables, rebuilt from the raw gzipped grid records rather than `replay.json`;
- attempts-to-target for all 400 replayed campaigns (0 mismatches);
- the six live transfer confirmations.

Every value matches the stored values within 2.2e-16.

**The engineering is genuinely good.** These mechanisms are correct by design:
- crash ordering;
- budget charge point;
- exactly-once terminal commits;
- `(pid, start_ticks)` identity;
- pure-function optimizers;
- `verify`.

**The weak part is the science.** Three problems matter most:
1. **The objective cannot rank feasible configurations (F-01).** Goodput at a fixed offered load hits a ceiling set by the arrival schedule, so the "selected" configuration is chosen by noise.
2. **The transfer result has no zero-history control (F-02).** A fixed first guess, "8 slots × ubatch 512", reaches the target in one attempt on all four workloads, exactly like the warm start.
3. **The "20 seeds" overstate the evidence (F-03).** Each warm-start arm is one deterministic proposal copied 20 times, and two of the four workloads have identical target sets.

No Critical defect was found.

## Findings, ranked by severity (verified only)

| ID | Sev. | Location | Defect | Evidence (command output, artifact or code) | Suggested fix |
|---|---|---|---|---|---|
| F-01 | **High** | `metrics.py:212-243` (T = first issue → last terminal; goodput = q/T); `study.py:804-813` (strict argmax, no tolerance); `README.md:173-178`; `transfer_study.py:331` | **At a fixed offered load the objective hits a ceiling, so ranking among feasible configurations is noise.** T is at least the offering duration, which the schedule fixes. Goodput therefore has an upper bound of N / offering whatever the server does. Feasible configurations differ only by about one request and by the drain time of the last requests. The optimizer picks the argmax of this noise. The transfer "95 % of best" target collapses to "feasible". | **G1 search sample.** The offering duration is 36.892 s in all 10 search attempts (`review-scripts/drain.py`), so the bound is 48/36.892 = 1.3011 req/s for any server. The four feasible configurations score 1.2343–1.2545. They differ by 47 vs 48 qualified requests and by drain times of 0.69–1.44 s. The selected 8×128 (1.2545, TPOT p50 60.8 ms) beat 4×512 (1.2507) by 0.3 %. 4×128 has TPOT p50 40.2 ms, which is 34 % lower than the selected configuration's 60.8 ms. **Grids** (`review-scripts/recompute_grids.py`): chat-short's 12 feasible configurations span 1.2438–1.2582 (1.2 %), so all 12 count as "≥ 95 % of best". gen-long and mixed: 7 of 8. rag-long: 4 of 4. Partly disclosed: "choice among them carries no information" (VERIFIED §1), "close to attempts-to-first-feasible" (evidence E4). The tool's design is not changed by these notes. | Any of: (a) a capacity objective, i.e. the maximum arrival rate that meets an attainment SLO ([DistServe's goodput definition](https://arxiv.org/html/2401.09670v3); AIPerf's `max-goodput-under-slo` recipe); (b) a lexicographic tie-break inside a declared tolerance, using a secondary latency or resource objective; (c) report the feasible set with uncertainty instead of one winner. State the transfer target as "feasible". |
| F-02 | **High** | `README.md:209-215` ("starting from previously measured workloads cut the measured attempts"); `docs/evidence.md:185-187` (H1 "supported"); `transfer_study.py:53` (no static or default arm) | **The transfer study has no zero-history control.** A fixed first guess ties the warm start, so "history helped" is not shown. | Target sets (`review-scripts/target_sets.json`): rag-long's {4×128, 4×512, 8×128, 8×512} is contained in every other workload's target set. Both recorded repetitions of 8×512 and of 8×128 are individually feasible on all four workloads (p95 TTFT 117–1774 ms, attainment 1.0; `review-scripts/static_baseline.py`). Their pooled values are ≥ 95 % of each reference. A rule of "start at maximum slots and ubatch" therefore scores 1.00 attempts everywhere, the same as `transfer_nearest`. The warm-start first proposals were exactly 8×512 (targets chat-short, mixed, rag-long) and 4×128 (gen-long). | Add static-heuristic, engine-default and "global prior" arms. Re-word the result as "the space has a workload-invariant good region", not as a transfer benefit. |
| F-03 | Medium | `docs/evidence.md:177-187`; `project_state/DECISIONS.md:71-88` (D14 rule); `stats.py:20-33` | **Pseudo-replication.** "20 paired seeds × 4 workloads" overstates the evidence, and the D14 rule ("CI excludes 0 on at least half the workloads") is met by about 2 distinct facts. | `transfer_nearest`'s first proposal is the same configuration in 20/20 seeds for every target, and attempts-to-target is 1 in 20/20. gen-long and mixed have **identical** target sets. The random arm, with common random numbers, therefore produces identical outcome distributions ({1:12, 2:4, 3:3, 4:1}; 1.65 each). chat-short is "uninformative" by D14's own clause (12/16 configurations reach the target). The campaign bootstrap intervals are driven entirely by the random and TPE arms' variance. | Treat the workload as the experimental unit. Add more, and more diverse, workloads. Report per-workload binary outcomes and exact or permutation reasoning over workloads. |
| F-04 | Medium | `configs/cpu_llamacpp.yaml` baseline `parallel: 1`; `docs/gpu_runbook.md:26-28`; `README.md:241-242` | **The headline verdict is close to true by construction.** The baseline is single-slot, while llama.cpp's real default is 4 slots with a unified KV cache and was never measured (disclosed at `README.md:169-171`). The runbook also tells users to "pick a rate where only the [many-slot configuration] meets the SLOs". | Runbook quote, lines 26-28. 4×512, the engine's slot count with the default ubatch, was feasible in G1 (1.2507 req/s, within 0.3 % of the selected configuration). It is also in the target set of all four grids: chat-short 1.2438 ≥ 1.1953, gen-long 0.7633 ≥ 0.7388, mixed 0.9152 ≥ 0.8845, rag-long 0.7364 ≥ 0.7229. Against the real default, G1 would plausibly be parity. Unified KV is not identical, so this is not verified. There is no record of how 1.0 req/s was chosen for G1. | Use the engine's actual default as the baseline. Fix the operating point by an external rule declared before the search, for example a fraction of the default's measured capacity. |
| F-05 | Medium | `config.py:434` (`parity_tolerance` 0.02); `confirmation.py:71-78` | **`confirmed_improvement` and `confirmed_regression` fire at a 2 % ratio with n = 2 per arm, well below the measured noise.** The label says "confirmed". | Same configuration, same sample: rag-long 4×128 repetitions 0.6895 vs 0.7944 req/s (15 %, E6). Across two runs of the same protocol: 4×512 1.183 vs 1.251 (5.7 %), and 1×512 p95 TTFT 5612 vs 8579 ms (recomputed from `runs/excluded/...`). (G1's own verdict, `baseline_infeasible`, is robust: both baseline repetitions are infeasible at attainment 0.646 and 0.750, and both incumbent repetitions are feasible.) | Derive the default tolerance from measured repeatability. Require at least 3–5 repetitions plus an interval, or rename the labels to `observed_*`. |
| F-06 | Medium | No SIGTERM or SIGHUP handler anywhere (`grep -rn signal src` shows only `procs.py`); `procs.py:99` (`start_new_session=True`, no `PDEATHSIG`); `live.py:265-266` (registration only after `Popen`); `live.py:579-581` and `801-814` (`_PrepContext.register_process` returns `None`) | **Orphaned servers.** `kill`, `docker stop`, a CI timeout or a closed terminal ends TITAN without cleanup. The task-owned `llama-server`, in its own session, keeps running until a later `titan resume`. The quality-reference server and any server killed in the `Popen`→register window are never reconciled. The docs overclaim: `README.md:46-49`; `learning_guide.md:217` ("crashes never orphan a server"). | Code reading; not executed under the CPU constraint. `KNOWN_LIMITATIONS` S-6 covers only the preparation server. SIGTERM is documented nowhere. An orphan does not hold the host lock, because the flock fd is not inherited, so a new study can start beside it. | Install SIGTERM/SIGHUP handlers that take the existing KeyboardInterrupt path. Use `PR_SET_PDEATHSIG` or a pipe-gated launcher so the process is registered before exec. Register the preparation server. Correct the docs. |
| F-07 | Low | `storage.py:145`; `scripts/independent_recompute.py:124,278` | **The read-only SQLite URI is not percent-encoded.** A study path containing `#` or `?` makes `titan verify` crash with an uncaught `sqlite3.OperationalError`, and it **creates a stray empty file** beside the study, because `?mode=ro` is cut off. | Copied `runs/demo` to `pathtest1/demo#x` and ran `titan verify --run "demo#x"`. Result: traceback `no such table: meta`, and a new empty file `pathtest1/demo`. | `Path(db).resolve().as_uri() + "?mode=ro"`. Map `sqlite3.Error` to `TitanError`. |
| F-08 | Low | `config.py:775-778`; contradicts `SECURITY.md:24-26` | **The literal-credential guard is bypassed by the two-token form.** The secret is persisted to `effective_config.json`, the process table and reports. | `load_config(..., overrides=['backend.fixed_args=["--api-key", "sk-live-123"]'])` is **accepted**, while `--api-key=sk-live-123` is rejected. | Flag credential-named flags whatever follows them. Redact persisted args. |
| F-09 | Low | `verify.py:277-278, 304-310` | `trial_aggregates` reports **PASS, "every complete trial's pooled aggregate … recompute exactly"**, when zero trials were recomputed because records were discarded. The "400/400 campaigns pass verify" claim is partly vacuous. | `titan verify --run runs/transfer-cpu/campaigns/rag-long/random/s1`: records discarded (WARN), yet `[PASS] trial_aggregates`. | Emit WARN with a count of trials actually recomputed. |
| F-10 | Low | `study.py:249-266` vs `305`; `cli.py:225-230`, `179-183` | `resume` writes meta (`source_changes`) and runs preflight **before** taking the writer lock. Reports are written **after** the lock is released. | Code order. A concurrent writer can get a spurious `source_changes` entry. | Acquire the flock in `Study.resume` and `Study.create` before any write. Write the report under the lock. |
| F-11 | Low | `study.py:414-425`; `metrics.py:478-487`, `514-521` | A trial with feasibility `unknown` because of unsent requests, but whose pooled constraints pass, is replayed to TPE as **feasible**. `constraint_vector` ignores the unsent gate. | Code path. Not triggered in the shipped studies (no unsent requests). | Map `feasibility == "unknown"` to an execution violation. |
| F-12 | Low | `README.md:94` vs `EVIDENCE_README.md:3-4` | Following the documented layout (evidence unpacked into the source tree) breaks the quickstart. | `titan demo --output runs/demo` → "output directory … already exists", **exit 4**. | Use `runs/my-demo` in the quickstart. |
| F-13 | Low | `scripts/independent_recompute.py:197-200`; `runs/transfer-cpu/transfer_manifest.json` | The "standard library only" recompute script imports PyYAML. It reads the SLOs from the **current source tree** through a cwd-relative path (`configs/transfer/cpu_base.yaml`), not from recorded evidence. It fails outside the repository root, and it would silently use edited SLOs. The shipped manifest lacks `base_config` and `base_config_hash` (older writer; current `transfer_study.py:392-404` writes them). | `json.load(transfer_manifest)` keys: `['config', 'config_hash', 'created_at', 'plan']`. Today the shipped YAML equals the grids' SLOs. | Read the SLOs from each grid's `effective_config.json`. |
| F-14 | Low | `README.md:193`; `README.md:183-186`; `learning_guide.md:216-218`; `VERIFIED_BENCHMARK_RESULTS.md:26` | **Documentation overclaims and drift:** (1) "fixed afterwards" for the TPE re-proposal issue, yet 252 of the 320 adaptive TPE proposals (79 %) were still fallbacks after D12; (2) the AIPerf "agreed with TITAN's own accounting" line compares TITAN's parsing of AIPerf's records with AIPerf's summary, not with TITAN's native measurement (1.2545 req/s, p95 TTFT 1657 vs 1114 ms); (3) "fault injection at six points" (there are seven); (4) "Poisson arrivals at 1 request/s" (the realised rate was 1.274 req/s). | `transfer_results.json` proposal sources: `tpe_nearest_unvisited` 252, `tpe` 68. Realised rate computed from `workloads/search.json`. | Correct the wording. |
| F-15 | Low | `project_state/DECISIONS.md:71` | D14's heading says it was written "≈ 09:55 UTC, **before its results**". | The chat-short grid completed at 09:50:13Z (`grids/chat-short/study.sqlite`). PROGRESS item 14 records looking at grid data before or around then ("chat-short saturates…; rag-long is selective… so far"). D14 preceded the campaigns, not the grid results. There is no git history in the archive to check. | Say "before the campaigns, after the first grid". Use an external, timestamped registry. |
| F-16 | Low | `study.py:883-884` | The confirmation order is ABAB, not counterbalanced ABBA. With two repetitions, a monotonic drift (thermal, noisy neighbour) always favours the same arm. | G1 order: A00011 baseline, A00012 incumbent, A00013 baseline, A00014 incumbent. | ABBA, or randomise each pair. |
| F-17 | Low | `tests/unit/test_transfer_scoring.py`; `.github/workflows/ci.yml` (recompute script only `ast.parse`d) | **Test gap.** There is no unit test for `analyse_campaign`, the function behind the headline transfer numbers (ties, first-feasible, off-by-one in cumulative attempts). It is guarded only by the recompute script, which CI does not run. | File contents; `pytest --collect-only` lists no such test. | Add a hand-oracle test for `analyse_campaign`. |
| F-18 | Low | `procs.py:100` | `preexec_fn` is used from a worker thread of a multi-threaded process. CPython documents that this can deadlock the child. Disclosed as O-10. | Code. | `os.sched_setaffinity(child_pid, …)` after spawn, or launch through `taskset`. |
| F-19 | Low | `scripts/fetch_cpu_lane_assets.sh` (`-G Ninja`); `README.md:229-245` | The CPU-lane prerequisites (git, cmake, Ninja, a C/C++ compiler, curl) are undocumented. The transfer-study reproduction does not mention that `configs/transfer/cpu_base.yaml` also contains `/home/claude/titan-external` paths. | `titan validate-config configs/cpu_llamacpp.yaml` → paths outside authorised roots (the README documents this one). | Add a prerequisites block. Point both configs at an overridable root. |

### Unverified concerns (suspicions, not findings)

- **Shared SQLite connection.** One connection is used across threads (`check_same_thread=False`). Reads (`storage.py:294`, `555-563`) are not under `_tx_lock`, so they can observe another thread's open transaction. I saw no failure.
- **Concurrent create race.** `Study.create` checks that the output directory is empty, but the writer lock is taken only in `run()`.
- **Port TOCTOU.** `free_loopback_port` (`live.py:53-56`) has a race: readiness could poll a foreign server.
- **Late thread holding the host lock.** After a trial timeout, a late worker thread may still hold the host lock. The next attempt then waits up to `startup_seconds` and fails as transient, which consumes budget.
- **Misclassified requests.** `run_cohort` (`loadgen.py:242-258`) records an issued request whose thread outlives `request_timeout_s + 30` as `not_issued`.
- **No boot identity.** Process identity has no `boot_id`. A PID and start-tick match after a reboot is theoretically possible.
- **TPE constraint dictionaries.** TPE receives per-trial constraint dictionaries with different keys for executed and failed trials. Behaviour depends on Optuna internals; the unit tests pass on Optuna 5.x.

## Answers to the ten questions

### 1. Does it solve a meaningful engineering problem? **3 / 5**

**Where TITAN adds something.** There is a real gap, which I verified against current documentation:
- [AIPerf's Bayesian/adaptive search](https://docs.nvidia.com/aiperf/latest/sweeping-adaptive-search/bayesian-optimization) searches **client-side load** (concurrency, rate, users). It supports SLA filters and a `max-goodput-under-slo` recipe. It documents no server lifecycle, no resume and no warm start.
- [`vllm bench sweep`](https://docs.vllm.ai/en/stable/benchmarking/sweeps/) restarts `vllm serve` for each `--serve-params` combination. It runs Cartesian grids with `--num-runs` 3 by default, supports `--resume` and `serve_workload` load sweeps, and has no SLA-constrained search.

TITAN's addition is the evidence discipline around server-side search: task-owned server lifecycle, crash-safe budgets, confirmation on a fresh sample, and `verify`. Those are the TITAN-specific features.

**Where TITAN does not add something:**
- In the only measured space (16 configurations), TITAN's 14-attempt "TPE" search measured 10 of the 16 configurations. 5 of its 6 adaptive proposals were random fallbacks, and the selected configuration (T0007) came from one. An exhaustive grid would cost two more attempts.
- The objective is weaker than the standard capacity formulation (F-01).
- Any Optuna loop wrapped around `vllm serve` restarts can do server-side search; TITAN's differentiation is accounting and evidence, not search capability.

### 2. Is the implementation mathematically defensible? **3 / 5**

**The definitions are correct as specified.** My implementation, written separately and without TITAN's rounding, reproduces every stored goodput within 2.2e-16 (`review-scripts/recompute_g1.py`). I checked each element:
- The **goodput denominator** keeps timeouts and failures, and T reaches at least the last issue (`metrics.py:219`).
- **Inclusive bounds** are compared at nanosecond rounding.
- **Nearest-rank** uses `Fraction(repr(p))`, so it is exact. The TPOT p50 values match nearest rank, not the interpolated median.
- **Failure censoring** counts failures and succeeded-without-content as +∞, consistently at cohort and pooled level.
- **Pooling** is a time-weighted ratio estimator (Σq / ΣT).
- The **feasibility rule** gates on all repetitions executed, no unsent requests and available objectives.
- The **bootstrap** indices 250 and 9749 of 10,000 are symmetric.
- The **censored median** is the upper median and needs a strict majority.
- **Attempts-to-target** re-scored identically for all 400 campaigns (`review-scripts/rescore_campaigns.py`: 0 mismatches; means 2.10 / 2.20 / 1.00 / 1.438 / 1.00).

I found no off-by-one or NaN path in the metric code. Attainment rounding cannot flip a verdict for n ≤ 10^6.

**The defects are statistical and semantic, not arithmetic:**
- the objective's ceiling and noise-driven selection (F-01);
- verdict thresholds below the noise floor (F-05);
- pseudo-replication (F-03);
- TPE fed `unknown` trials as feasible (F-11);
- with 18–20 requests per repetition, the nearest-rank p95 is the largest or second-largest value; pooled over two repetitions it is the second- or third-largest. Feasibility therefore hinges on 1–3 requests.

That last point is disclosed in general terms; its impact on the grid verdicts is not. For example, rag-long 1×512 has a pooled p95 of 2010 ms against a 2000 ms limit.

### 3. Genuine engineering depth, or superficial? **4 / 5**

**Deep and correct:**
- `atomic_write_bytes`: temporary file in the same directory, then fsync, rename, and fsync of the directory.
- Artifacts are written before `commit_terminal`, which stores their SHA-256.
- The budget charge (`consumed=1`) happens in the same transaction as pending → running (`storage.py:424-434`).
- `commit_terminal` refuses a later, different result and logs the refusal in its own committed transaction.
- Sessions are bounded by a 1 Hz heartbeat.
- The writer lock is an flock and is released by the kernel on death.
- `(pid, start_ticks)` parsing handles `)` in command names.
- Optimizers are pure functions of (seed, history, k); TPE replays the history into a fresh Optuna study at every step.
- There are 7 fault-injection points (`TITAN_FAULT_INJECT`).
- `verify` recomputes everything recomputable, including eligibility in both directions.

**Gaps:**
- orphan paths and SIGTERM (F-06);
- writes before the lock (F-10);
- URI encoding (F-07);
- `preexec_fn` (F-18);
- the vacuous verify PASS (F-09).

### 4. Are performance claims reproducible from the shipped artifacts? **4 / 5**

**Yes.** My own code reproduced every headline below.

**G1 search sample:**

| Configuration | Goodput (req/s) | Within SLO | p95 TTFT (ms) | Matches |
|---|---|---|---|---|
| Baseline 1×512 | 0.260993 | 12/48 | 8578.6 | README and VERIFIED |
| Selected 8×128 | 1.254485 | 48/48 | 1657.0 | README and VERIFIED |

**G1 confirmation (pooled):**

| Arm | Goodput (req/s) | Within SLO | p95 TTFT (ms) |
|---|---|---|---|
| Selected 8×128 | 1.086247 | 96/96 | 783.0 |
| Baseline 1×512 | 0.734516 | 67/96 | 3191.6 |

**Transfer references:** 1.2581925, 0.7609788, 0.7777315, 0.9310649. Feasible counts and target counts are 12/12, 4/4, 8/7, 8/7. These were recomputed from the raw `requests.jsonl.gz` files, not from `replay.json`.

**Attempts-to-target table:** 2.10, 2.20, 1.00, 1.00, 1.44. E6 values: 1.8158, 0.7003, 0.7415, 0.6341, 0.6183, 1.1109.

**Other checks:** client lag 2.76 ms (G1) and 18.97 ms (grids); load average 0.45–1.19; the run-to-run claims (2.7×, 6 %, identical verdicts for 9 configurations) all verified.

**Not 5 because:**
- the project's own recompute script depends on the cwd and the source-tree YAML (F-13);
- `verify` passes vacuously on the campaigns (F-09);
- the evidence was produced by older source trees (`b86eaab…`, `dc4ee1e…`), while the release tree hashes to `8710fb37…`;
- live re-measurement is fragile: rag-long's feasibility flipped on a fresh sample.

### 5. Is the architecture maintainable? **3 / 5**

**Strengths:**
- Module boundaries are clean: backends return raw records and never compute headline metrics, and one metrics module serves both the engine and `verify`.
- The configuration is strict (`extra="forbid"`, semantic validation, protocol hash).
- Errors use explicit exit codes.
- `ruff check` and `ruff format` are clean.
- 128 tests are collected; the 90 unit tests pass in 7.6 s.

**Weaknesses:**
- 14 functions exceed 100 lines (`verify._run_checks` has 358) and 34 exceed 50 lines (`review-scripts/fnsizes.py`).
- `study.py` (979 lines) mixes search, confirmation and summaries.
- mypy reports 44 errors (self-reported; I did not re-run it).
- The headline scoring function has no unit test (F-17).

### 6. Are the experiments scientifically credible? **2 / 5**

**Credible elements:**
- reading rules declared before the campaigns ran (D14, D16);
- negative results reported (similarity, TPE, OOD guard, the rag-long confirmation);
- a contaminated run quarantined rather than deleted;
- confirmation on a fresh sample;
- per-attempt provenance.

**Not credible enough to support the headline framing:**
- **Cohorts are tiny:** 18–48 requests, and 2 repetitions per configuration.
- **One environment:** one VM, one 135M model, one core.
- **The baseline is a straw man and the operating point is calibrated against it** (F-04).
- **The objective has a ceiling** (F-01).
- **No zero-history or default control** (F-02).
- **Pseudo-replication** (F-03).
- **The pre-declaration came after the first grid** (F-15).
- **"TPE" was mostly a fallback.**
- **Realised arrival rates deviate from nominal by up to 33 %.** G1 search 1.274 vs 1.0 req/s; G1 confirmation 1.120; the rag-long fresh sample 0.934 vs 0.7, which is 22 % faster than its grid sample.

**What would strengthen them:**
1. A capacity objective, or load-latency curves, per configuration.
2. Static, engine-default and global-prior arms in the transfer study.
3. At least 8–10 diverse workloads, with the workload as the experimental unit.
4. Rate-controlled arrivals, or conditioning on the realised rate, with cohorts of at least 200 requests.
5. 3–5 repetitions and repeatability-derived tolerances.
6. A `vllm bench sweep` grid baseline on a GPU.
7. Pre-registration with an external timestamp.

### 7. Can an independent engineer install and execute it? **4 / 5**

**Verified working:**
- `uv venv` plus `uv pip install "./titan-inference[tpe,dev]"` (4.9 s, CPython 3.12.13);
- the unit tests (90 passed);
- `titan doctor` and `titan validate-config configs/demo.yaml`;
- `titan verify` on 6 shipped studies, all OK.

**Problems:**
- The quickstart collides with the evidence layout (F-12, exit 4).
- The live lane needs undocumented build tools and path edits in two configurations (F-19).
- `validate-config configs/cpu_llamacpp.yaml` fails until paths are edited and `TITAN_ALLOWED_ROOTS` is set. This is documented.

I did not run the demo, `optimize` or the integration tests, because of the CPU constraint.

### 8. Is the differentiation clearly and honestly explained? **3 / 5**

`docs/related_work.md` is accurate against the current AIPerf and vLLM pages I fetched, and it is candid that no head-to-head comparison was run.

**What is missing:**
- TITAN's "goodput" (qualified requests per second at one fixed load) differs from the capacity-style goodput used for configuration selection in the serving literature ([DistServe](https://arxiv.org/html/2401.09670v3): "the maximum request rate that can be served adhering to the SLO attainment goal"). AIPerf already operationalises the capacity version in `max-goodput-under-slo`.
- This difference decides whether TITAN's objective is useful (F-01), yet it is not discussed.
- The README does not mention that, in the measured space, an exhaustive grid costs about the same as the search.

### 9. Are limitations honestly disclosed? **3 / 5**

Disclosure is unusually candid: no GPU, no native baseline, similarity not supported, the TPE fallback share, the contaminated run, rag-long not confirmed, the preparation server (S-6).

**Missing, or contradicted by artifacts:**
- the objective's ceiling as a structural limitation (F-01);
- the zero-history control (F-02);
- pseudo-replication (F-03);
- the calibrated operating point (F-04);
- SIGTERM and the orphan window (F-06);
- the credential bypass (F-08);
- the vacuous verify PASS (F-09);
- "fixed afterwards", "crashes never orphan a server", "six points", and "1 request/s" (F-14);
- D14 timing (F-15).

### 10. Would it withstand a technical interview with a senior inference engineer? **2 / 5**

The engineering questions (crash safety, charge point, PID reuse, exactly-once commits, resume determinism) have strong answers in the code and in `TECHNICAL_INTERVIEW_GUIDE.md` (now in `dev-notes/`). The three hardest questions do not.

**Q1. "At a fixed offered load, isn't goodput just the arrival rate for every feasible configuration? Your winner beat 4×512 by 0.3 % and has 51 % worse TPOT than 4×128. What does the optimizer optimise?"**
The repository gives only an acknowledgement: "choice … carries no information" (VERIFIED §1). It has no design answer: no capacity objective and no tie-break. **Weak.**

**Q2. "Why credit history? 'Start at 8 slots × 512' needs no data and also gets 1.00. And your 20 seeds are one deterministic proposal copied 20 times."**
The guide's answer ("warm starts helped, but a random source helped equally") is rebutted by F-02 and F-03. **Missing.**

**Q3. "Your baseline is single-slot, not llama.cpp's 4-slot default, and your runbook tunes the arrival rate until the baseline fails. Isn't `confirmed_baseline_infeasible` true by construction? And in a 16-point space, why not run the 16-attempt grid instead of 14 attempts of mostly-random 'TPE'?"**
The guide says to raise the default issue pre-emptively. It has no answer to calibration-by-construction or to grid versus search. **Weak.**

## Commands run and key outputs

| # | Command | Key output |
|---|---|---|
| 1 | `tar -xzf …-src.tar.gz; tar -xzf …-evidence.tar.gz` (in `/tmp/titan-cold-review`) | Tree unpacked; `runs/` is 252 MB. |
| 2 | `uv venv .venv && uv pip install --python .venv/bin/python "./titan-inference[tpe,dev]"` | Done in 4.9 s (CPython 3.12.13). |
| 3 | `python -m pytest tests/unit -q -p no:cacheprovider` (`TITAN_HOST_LOCK` set) | **90 passed in 7.62 s.** |
| 4 | `python -m pytest --collect-only -q tests` | **128 tests collected** (matches the claim). |
| 5 | `titan verify --run` on `cpu-llamacpp-g1`, `cpu-aiperf-crosscheck`, `transfer-cpu/grids/rag-long`, `demo`, `excluded/cpu-llamacpp-g1-contaminated` | All OK, 11 pass / 0 warn. |
| 6 | `titan verify --run runs/transfer-cpu/campaigns/rag-long/random/s1` | OK, 8 pass / 3 warn. Records discarded, yet `trial_aggregates` PASS (F-09). |
| 7 | `python -I scripts/independent_recompute.py --runs runs --out …/independent_recompute_rerun.json` | 28 values; max relative difference 0.0; 400 campaigns, 2,400 trials; 0 mismatches; exit 0. |
| 8 | `python3 -I review-scripts/recompute_g1.py runs/cpu-llamacpp-g1` (own code) | All 14 goodputs equal (difference ≤ 2.2e-16); confirmation pooled 1.086247 and 0.734516; p95 783.0 and 3191.6 ms. |
| 9 | `python3 -I review-scripts/tpot_check.py …` | TPOT p50 = nearest rank (60.792, 70.086, 17.301 ms). Prompt tokens observed − planned ∈ {0, 1}. Output tokens = max; chunks = tokens. |
| 10 | `python3 -I review-scripts/drain.py …` | Offering duration 36.892 s for all search attempts; bound 1.3011 req/s; drain times 0.69–9.09 s (F-01). |
| 11 | `python3 -I review-scripts/recompute_grids.py runs/transfer-cpu` | References equal; counts 12/12, 8/7, 8/7, 4/4; per-configuration tables. |
| 12 | `python3 -I review-scripts/rescore_campaigns.py runs/transfer-cpu` | 400 campaigns, 0 mismatches. Equal-weight means: random 2.10, TPE 2.20, nearest 1.00, guarded 1.438, random-source 1.00. |
| 13 | `python3 -I review-scripts/static_baseline.py …` | 8×512 and 8×128: both repetitions feasible on all 4 workloads (F-02). |
| 14 | Python: target sets and first proposals from `transfer_results.json` | gen-long target set == mixed target set; `transfer_nearest` has 1 distinct first proposal per target and 20/20 at attempt 1 (F-03). TPE sources: nearest-unvisited 252, `tpe` 68. |
| 15 | `recompute_pooled.py` on `transfer-cpu-confirm/*/*` | E6 values reproduced (e.g. rag-long 8×512 0.700281 at 77.5 %). |
| 16 | Python: grid and campaign timestamps | chat-short grid done at 09:50:13Z; campaigns 10:39:26–10:40:38Z (F-15). |
| 17 | Python: realised rates | G1 search 1.2740 (nominal 1.0), confirmation 1.1202; rag-long fresh / grid = 1.221. |
| 18 | `titan demo --output runs/demo` (evidence unpacked) | "already exists…", **exit 4** (F-12). |
| 19 | `titan verify --run "demo#x"` (copy in `pathtest1/`) | `sqlite3.OperationalError: no such table: meta`, plus a stray empty file `pathtest1/demo` (F-07). |
| 20 | `load_config(..., fixed_args=["--api-key","sk-live-123"], check_paths=False)` | **Accepted** and persisted; the `=` form is rejected (F-08). |
| 21 | `titan validate-config configs/demo.yaml` / `configs/cpu_llamacpp.yaml`; `titan doctor` | Demo OK. cpu: paths outside authorised roots (expected). Doctor: lane A, no GPU. |
| 22 | `ruff check src tests scripts`; `ruff format --check`; `review-scripts/fnsizes.py` | Clean; 379 functions, 14 over 100 lines. |
| 23 | Python on `runs/audit/verify_sweep.json` | 668/668 OK. The excluded study is not in the sweep (669 DBs shipped). |
| 24 | Web: [vLLM sweeps](https://docs.vllm.ai/en/stable/benchmarking/sweeps/), [AIPerf adaptive search](https://docs.nvidia.com/aiperf/latest/sweeping-adaptive-search/bayesian-optimization), [DistServe](https://arxiv.org/html/2401.09670v3) | Used for Q1 and Q8 as described above. |

**Reviewer artifacts:**
- `/tmp/titan-cold-review/review-scripts/` (`recompute_g1.py`, `recompute_pooled.py`, `tpot_check.py`, `drain.py`, `recompute_grids.py`, `rescore_campaigns.py`, `static_baseline.py`, `fnsizes.py`, `target_sets.json`)
- `/tmp/titan-cold-review/independent_recompute_rerun.json`
- `/tmp/titan-cold-review/pathtest1/` (F-07 reproduction, including the stray file)
