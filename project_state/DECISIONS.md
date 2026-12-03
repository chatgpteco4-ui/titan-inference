# Decisions

Each entry: context → decision → alternatives → consequences → revisit when.

## D01 Execution environment and lane (2026-12-03)
- **Context:** Commands run in a cloud Linux container (Ubuntu 24.04, Python 3.13, 2 vCPU Xeon @ 2.3 GHz, 8 GiB RAM, ~30 GiB free). No GPU device nodes, no `nvidia-smi`. PyPI, Hugging Face and GitHub reachable through an egress proxy. The user's linked personal computer had no folder connected; no command ran on it.
- **Decision:** Lane A (CPU-only) for the engineering foundation, plus a task-owned llama.cpp CPU server for real `measured_local_cpu` experiments.
- **Alternatives:** wait for GPU access (blocks everything); install vLLM CPU build (multi-GB, fragile on 2 vCPU).
- **Consequences:** No GPU claims are possible from this session. CPU measurements are labelled `measured_local_cpu` and scoped to this container.
- **Revisit when:** a task-controlled GPU with a compatible serving stack is available (see docs/gpu_runbook.md).

## D02 Thin independent orchestrator that reuses AIPerf/Optuna rather than extending AIPerf's planner
- **Context:** AIPerf 0.14.0 already provides Optuna/BoTorch adaptive search over *client-side load* parameters (concurrency, request rate) with SLO filters and goodput; it does not start or reconfigure servers, and documents no warm start, transfer or resume of an interrupted search. vLLM `bench sweep serve` restarts servers per configuration but only enumerates grids.
- **Decision:** TITAN owns server lifecycle, budgets, durable attempt-level state and transfer; it reuses AIPerf as an optional load generator and Optuna's TPE as the adaptive sampler.
- **Consequences:** TITAN's contribution is auditable budgeted *server-configuration* search plus a measured transfer warm start, not a new optimiser or load generator. No claim of superiority over AIPerf or vLLM tools is made without running them as baselines.

## D03 Optimizers are pure functions of the observation log
- **Decision:** every proposal is `f(seed, history, k)`; TPE rebuilds a fresh Optuna study from recorded observations at each step with a derived seed (bounded to 2^32 for numpy).
- **Alternatives:** pickling sampler state (fragile across versions, unsafe to load).
- **Consequences:** resumed studies reproduce uninterrupted proposal sequences exactly (tested at three crash points). Cost: O(n) replay per suggestion, negligible at these budgets.

## D04 Budget charge point = commit to launch
- **Decision:** an attempt is consumed at `pending → running`; crashes after that leave `interrupted` (consumed); never-launched attempts are `cancelled` (free). Retries (transient failures and interruptions only, ≤ 2 per repetition) are new consumed attempts.
- **Consequences:** budgets can never be refunded by crashing; a crash mid-attempt costs one extra attempt on resume.

## D05 Time budget is a launch rule
- **Decision:** launch only if remaining active time covers the worst observed attempt duration for this attempt and every reserved confirmation attempt; the first launch needs only `trial_seconds`. In-flight attempts are bounded by `trial_seconds`, not killed for the study budget.
- **Why:** a worst-case (`trial_seconds`) reservation made the demo's first launch impossible (found by running it).

## D06 Metric policies (all declared in config `measurement` and documented in docs/methodology.md)
- Finite-cohort full-drain duration; issue time as request origin; nearest-rank quantiles (exact rational ⌈p·n⌉); failure-censored pooled tails for constraints; time-weighted pooled candidate aggregation; feasibility requires every repetition executed plus pooled constraints; inclusive SLO bounds at nanosecond resolution; ITL only with verified one-token chunks.

## D07 Synthetic backend is a discrete-event simulation, not a formula
- **Decision:** a seeded DES of a continuous-batching server (capacity cliff, admission-window trade-off, deterministic start-up failure region, seeded transient faults per launch).
- **Why:** it exercises the real metrics pipeline from per-request records; its feasible optimum can be found by an independent exhaustive oracle (tested), while no test encodes that any optimiser "wins".
- **Constants tuned once** (rate 4 req/s, prefill overhead 0.08 s) so the demo has infeasible, failing and feasible regions; documented in the scenario dataclass.

## D08 Storage: SQLite (rollback journal, synchronous=FULL) + immutable artifacts; flock single writer
- Local POSIX filesystems only for the writer. Network/sync folders unsupported (documented).

## D09 Packaging
- Core dependencies: pydantic, PyYAML. Extras: `tpe` (optuna), `aiperf` (pinned 0.14.0), `dev`. Apache-2.0 for original code (explicit patent grant; same licence family as vLLM/AIPerf).
- Spelling: the project uses the brief's US technical spelling for identifiers and docs (optimize, optimizer) to avoid mixed spelling across code and prose.

## D10 Git identity
- Local commits use the session's configured identity with a Co-Authored-By trailer. The owner may re-author/squash before publishing; nothing is pushed.

## D11 Host measurement lock + load-average capture (after a self-inflicted contamination)
- **Context:** while the first live llama.cpp study was measuring, the build session started a CPU-heavy synthetic
  harness in the same 2-vCPU container (≈ 09:11–09:13:34 UTC). Attempts A00006–A00008 overlapped it.
- **Decision:** quarantine that study (`runs/excluded/cpu-llamacpp-g1-contaminated`, with EXCLUDED.md), re-run it
  cleanly, and add `hostlock.py`: live attempts take an exclusive host lock from server start to stop; all other
  TITAN attempts take it shared. Live cohorts record `/proc/loadavg` before and after.
- **Consequences:** TITAN processes can no longer overlap a measurement window. Unrelated processes are not
  prevented, only detected; operators must still keep the host quiet (documented in the runbook).

## D12 TPE in small discrete spaces: nearest-unvisited instead of random fallback
- **Observation:** in the 16-configuration llama.cpp space, Optuna's TPE repeatedly re-proposed the measured
  incumbent (its l(x)/g(x) favours it), so proposals fell back to *random* after 9 asks (recorded as
  `tpe_duplicate_fallback_random` in the G1 study, which ran with the earlier code).
- **Decision:** after the retries, propose the unvisited configuration nearest (normalised L1) to TPE's last
  proposal, recorded as `tpe_nearest_unvisited` with the original proposal in the metadata.
- **Why:** keeps TPE's exploitation intent without re-measuring outside declared repetitions; transparent and
  deterministic. Applies to studies created after this change (source hash changes are refused on resume).

## D13 Measured transfer study design
- Four CPU workloads (chat-short, rag-long, gen-long, mixed), exhaustive 4×4 grid (`parallel` × `ubatch_size`),
  2 repetitions each, then leave-one-workload-out replay campaigns (20 seeds, budget 6, initial design 2, two warm
  starts). Grids run sequentially with nothing else running; campaigns replay recorded data.

## D14 Pre-declared reading of the measured transfer study (written 2026-12-03 ≈ 09:55 UTC, before its results)
- **Erratum (release audit, 2026-12-03 ≈ 15:00 UTC):** "before its results" overstates it. At ≈ 09:55 UTC
  the chat-short grid had finished (09:50:13 UTC) and PROGRESS item 14 had already noted early grid
  observations; the other three grids finished 10:06–10:39 UTC. D14 preceded the 400 replayed campaigns
  (10:39:26–10:40:38 UTC) and three of the four grids, not all grid data. The text below is unchanged.
- **Hypothesis H1:** on a held-out workload, the nearest-workload warm start (`transfer_nearest`) reaches 95 % of
  the grid's best feasible pooled goodput in fewer measured attempts than `random` and cold-start `tpe`, with the
  same per-workload budget (6 attempts, warm-start attempts charged).
- **Primary measure:** attempts-to-target per campaign, capped at budget + 1 when not reached; per held-out
  workload the mean over 20 seeds; overall the equal-weight mean over the four workloads. Paired by seed.
- **H1 counts as supported only if** `transfer_nearest` has a lower capped mean than both `random` and `tpe`
  overall *and* its paired 95 % bootstrap interval against each excludes 0 on at least half of the workloads.
  The harness reports `transfer_nearest − tpe`; `transfer_nearest − random` is computed from
  `transfer_results.json` with the same bootstrap (scripts/transfer_extra_comparisons.py).
- **Similarity matters only if** `transfer_nearest` also beats `transfer_random_sources`; if random sources do as
  well, the gain comes from "good configurations are good everywhere" in this family, not from workload similarity.
- **Negative transfer:** any workload where `transfer_nearest` is worse than `random` or `tpe` (capped
  attempts-to-target higher, or mean normalised final value lower by > 0.01) is reported as such.
- **Known threat before seeing data:** the G1 study showed goodput saturating once every request meets its SLO;
  if most configurations reach 95 % of the reference, every method succeeds within one or two attempts and the
  study cannot discriminate between methods. That outcome would be reported as "uninformative", not as support.

## D15 Review-driven contract changes (after the independent review of 5ac169e)
- **Unsent requests:** a repetition with any never-issued request cannot support a feasibility verdict
  (`unknown`). Alternative considered: count unsent requests in the attainment denominator and as +∞ in
  tails — rejected because an unsent request is a client failure, not server behaviour; `unknown` says
  "the protocol was not executed" without blaming the server.
- **Preparation failure is fatal before any budget** (quality reference unavailable → exit 5, resume
  retries). Alternative: continue with quality `not_assessed` — rejected as a silent weakening of a
  declared check.
- **Named confirmation failures:** `not_confirmed` (incumbent failed to run) and
  `confirmed_baseline_failed`; `provisional` only for budget stops/unfinished arms.
- **Resume re-runs preflight** and refuses changed engine/model/tool evidence (like source changes).
- **Report schema 2** adds per-attempt evidence; an older-schema report is a verify *warning*, so
  saved evidence never "fails" because the report format improved.
- **Revisit when:** a GPU lane adds new failure modes (e.g. OOM during warm-up) that need their own verdicts.

## D16 Live confirmation of transfer selections (pre-declared 2026-12-03 ≈ 11:12 UTC, before measuring)
- **Why:** gate G2 asks for independent confirmation; the campaigns only replayed recorded grids.
- **What:** for each held-out workload, re-measure live, on a *fresh* sample of the same workload
  distribution (workload seed + 1000), two repetitions each: (a) the nearest-workload warm start's
  first proposal and (b) the workload's grid-reference configuration (when different). Same engine,
  model, pinning, SLOs and constraints as the grids; `titan benchmark`, sequential (not interleaved).
- **Confirmed** for a workload when (a) is feasible on the fresh sample and its pooled goodput is
  ≥ 95 % of (b)'s on the same sample (if (a) = (b): feasible). Otherwise "not confirmed" for that
  workload, reported as such. Descriptive (two repetitions); no significance claim.

## D17 Replication of the G1 result on fresh samples (pre-declared 2026-12-03 ≈ 14:12 UTC, before measuring)
- **Why:** the G1 conclusion — the single-slot baseline (1 × 512) misses the SLOs at this load while the
  selected configuration (8 × 128) meets them — rests on one search sample and one confirmation sample
  (two runs per arm). E2 showed large run-to-run variance for overloaded configurations and E6 showed
  that a fresh sample can flip feasibility verdicts, so the conclusion needs replication.
- **What:** four new samples of the G1 workload distribution (workload seeds 3102–3105; G1's search
  sample used seed 101), each measured once per arm with `titan benchmark` (same engine build, model,
  CPU pinning, SLOs, constraints and quality check as G1); arm order alternates by sample (odd samples:
  baseline first). Nothing else runs on the host during the measurements. Script:
  `scripts/replicate_g1.py`; output `runs/g1-replication/`.
- **Replicated** if, on at least 3 of the 4 samples, 8 × 128 is feasible and 1 × 512 is infeasible;
  otherwise "not replicated", reported as such in the README and the evidence. Per-sample goodput,
  attainment, p95 TTFT, realised arrival rate and goodput ratio are reported descriptively; one
  measurement per arm and sample; no significance test.
- **Outcome (recorded 2026-12-03 ≈ 14:35 UTC, after measuring 14:21–14:29 UTC): not replicated —
  2 of 4 samples meet the rule.** All eight studies pass `titan verify`; 1-minute load average
  0.15–0.95 throughout.

  | Seed | Realised rate (req/s) | 8 × 128 goodput · attainment · p95 TTFT | 1 × 512 goodput · attainment · p95 TTFT | Meets rule |
  |---|---|---|---|---|
  | 3102 | 1.559 | 1.370 · 0.896 · 2342 ms (infeasible) | 0.157 · 0.146 · 16 400 ms (infeasible) | no |
  | 3103 | 1.135 | 1.109 · 1.000 · 1131 ms (feasible) | 0.273 · 0.292 · 8633 ms (infeasible) | yes |
  | 3104 | 0.952 | 0.891 · 0.958 · 1718 ms (feasible) | 0.678 · 0.771 · 4898 ms (infeasible) | yes |
  | 3105 | 0.649 | 0.659 · 1.000 · 817 ms (feasible) | 0.632 · 0.958 · 1809 ms (feasible) | no |

  Descriptively, 8 × 128 had the higher goodput and attainment on all four samples (goodput ratio
  1.04–8.7), but the feasibility verdict tracks the realised arrival rate of each 48-request Poisson
  sample (0.65–1.56 req/s against a nominal 1.0): at the highest realised rate neither configuration met
  the SLOs, at the lowest both did. The G1 verdict `confirmed_baseline_infeasible` is therefore a
  statement about G1's own samples, not a replicated property of the nominal operating point.
