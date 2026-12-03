# Learning guide: understand, explain, debug and extend TITAN

This guide follows the code. Read it with the repository open; every section names the file and
function that implements the idea.

## 0. Honest ownership first

The initial implementation of this repository was produced by an AI coding assistant working
from your written brief, in one unattended session, and every claim in it is tied to evidence
files. Before presenting it as portfolio work, make it yours: run the tests and the demo, read
the modules below, do the three exercises in § 11, and be ready to say plainly which parts you
designed, verified or changed yourself. Interviewers value that honesty far more than a claim
of sole authorship, and the evidence discipline in this project is exactly what makes it
credible.

## 1. The execution path, end to end

`titan optimize --config X --output runs/s` (`cli.py: _run_study`):

1. **Load and validate** — `config.load_config`: YAML → `--set` overrides → `--output` →
   pydantic schema (unknown keys rejected) → `semantic_errors` (relationships) → the
   *effective* config and its two hashes (`config_hash`, `protocol_hash`).
2. **Create the study** — `study.Study.create`: refuses an existing output directory, runs
   backend `preflight` (binaries, flags, model hash), writes `effective_config.json`, generates
   both workloads (`workload.build_workload`), records provenance (`provenance.collect`), creates
   the SQLite store (`storage.StudyStore.create`) and the manifest.
3. **Run** — `Study.run`: take the writer lock, reconcile any crashed session (heartbeat), start
   a session, reconcile attempts and owned processes, prepare the backend (quality references),
   then `_search` → `_confirm` → `_finalize`.
4. **Each candidate** — `_search` asks the optimiser (`optimizers/*.suggest`) for a proposal,
   allocates a trial, and for each repetition calls `_ensure_repetition`, which allocates an
   attempt, charges the budget (`mark_running`), runs the backend in a watchdog thread under the
   host lock (`_evaluate`), writes artifacts, computes cohort metrics (`metrics.cohort_metrics`),
   and commits the terminal record once (`commit_terminal`).
5. **Aggregate** — `_finish_trial` pools repetitions (`metrics.aggregate_candidate`), decides
   feasibility and eligibility.
6. **Confirm** — `_confirm` re-measures incumbent and baseline on the fresh workload sample in
   interleaved order; `_confirmation_result` issues the verdict.
7. **Report and verify** — `reporting.write_report` rebuilds everything from the store;
   `verify.verify_study` recomputes and compares.

## 2. Vocabulary

| Term | Meaning in TITAN | Where |
|---|---|---|
| workload | the planned list of requests: arrival times, prompt/output lengths (checksummed) | `workload.py` |
| configuration / candidate | one assignment of server settings (`{"parallel": 4, "ubatch_size": 64}`), identified by `candidate_id` | `searchspace.py` |
| trial | one candidate's evaluation in a phase (search or confirmation), with R repetitions | `trials` table |
| attempt | one launch: a repetition or a retry; the unit of budget | `attempts` table |
| study | one directory: config, workloads, state, artifacts, reports | `study.py` |
| session | one TITAN process lifetime working on a study (crashes end sessions) | `sessions` table |

## 3. Throughput, goodput and latency

* **Throughput** counts completed requests (or tokens) per second. It ignores whether users
  were served on time.
* **Goodput** counts only requests that met their per-request SLOs. A server that finishes
  everything but makes half the users wait 10 s has high throughput and low goodput. TITAN's
  denominator is the full drain time, so slow stragglers count against the configuration.
* **TTFT** (time to first token) is what a chat user perceives as "it started answering"; it is
  dominated by queueing and prefill (processing the prompt).
* **TPOT** (time per output token) is the decode speed after the first token; batching more
  sequences usually raises total throughput but slows each sequence. In the measured CPU study
  (docs/evidence.md E2) the median TPOT was 14.7–17.3 ms with one slot, 40–43 ms with four and
  61–70 ms with eight — and yet eight slots met the SLOs while one slot did not, because with one
  slot requests queue for seconds before their first token.
* **ITL** (inter-token latency) needs token-level timestamps. A streamed chunk can carry zero,
  one or several tokens, so TITAN reports ITL only when it can prove one token per chunk;
  otherwise it reports an *inter-chunk gap* labelled as a proxy.
* **Tail latency** (p95/p99) matters because users notice the slow requests. Tails need
  samples: with 48 requests, the p99 *is* the maximum. TITAN prints such notes.

## 4. Why GPU timing is tricky (for the GPU lane)

GPU kernels are launched **asynchronously**: the CPU enqueues work and returns immediately. Timing
`start = time(); kernel(); end = time()` measures the enqueue, not the kernel. Correct timing
synchronises (`torch.cuda.synchronize()` or CUDA events), warms up first (JIT compilation, CUDA
graph capture, allocator growth), and repeats. Profilers add overhead, so profiled runs and
headline measurements are separate. TITAN avoids the issue at the serving level by measuring
*end-to-end request timestamps at the client*, which already include all device work.

## 5. Why a faster kernel may barely matter

If an operation is a fraction `p` of total time and you make it `s` times faster, the idealised
total speed-up is `1 / ((1 − p) + p / s)` (Amdahl). A 10× faster kernel that is 5 % of request
time yields ≈ 1.047× — under 5 %. Batching, overlap and memory traffic can change the
decomposition, so the formula is a diagnostic, never a substitute for end-to-end measurement.

## 6. Search methods

* **Random search** (`random_search.py`) samples unvisited configurations uniformly. It is a
  strong baseline in small spaces and the honest yardstick for anything smarter.
* **TPE** (`tpe.py`, Optuna): splits past observations into "good" and "bad" groups, fits a
  density to each, and proposes configurations where `p(x | good) / p(x | bad)` is high.
  Infeasible observations are ranked by how badly they violated constraints. TITAN rebuilds the
  sampler from the observation log at every step, so resuming reproduces the same proposals.
* **Surrogate prediction** (not used for selection here): a model's prediction is a *guess*
  about an unmeasured configuration. TITAN never stores a prediction as an observation.
* **Transfer warm start** (`transfer.py`): use measurements from *other* workloads to choose the
  first few configurations to try on a new workload. They are still measured on the target and
  charged to its budget. If the new workload is unlike all previous ones, an optional guard
  falls back to the cold-start path.

## 7. Feasibility, uncertainty and the winner's curse

A configuration is **feasible** only if all its repetitions ran and the pooled measurements meet
every constraint. When you pick the best of many noisy measurements, its value is biased upwards
(you probably picked one that got lucky): the **winner's curse**. That is why TITAN re-measures
the winner and the baseline on a *fresh* workload sample before calling an improvement
"confirmed". The transfer study scores selections against the full reference table (both
recorded repetitions), which still includes the observation that selected them — a review caught
that the docs once called this "independent"; a held-out-repetition analysis now checks it.

## 8. Grouped evaluation and leakage

Repeated measurements of the same workload are related. If you train on some repetitions of a
workload and test on others, you leak target information and overestimate how well transfer
works. TITAN's harness holds out **whole workloads** (leave-one-task-out) and refuses any prior
that contains the target's id or checksum (`TransferWarmStart.__init__`). Descriptors use only
the *planned* workload (lengths, rate), which is legitimately known before tuning.

## 9. What resumption guarantees — and what it cannot

Guaranteed (tested in `tests/integration/test_resume.py`): completed trials are never re-measured;
budgets and active time are never reset; an in-flight attempt becomes `interrupted` (never
"succeeded"); owned server processes from the dead session are found by `(pid, start_ticks)` and
stopped; a crash at a clean boundary resumes into exactly the same sequence of proposals.

Not guaranteed: "exactly once" execution of external effects (a server may have processed
requests before the crash), identical *measurements* after a resume (live systems are noisy), or
correctness on network/synced filesystems.

## 10. What this repository implements vs. reuses

Implemented here: configuration schema and validation, metric definitions, the study engine
(state, budgets, retries, confirmation, recovery), process ownership, the synthetic simulator,
the replay backend, the native load generator, the llama.cpp/vLLM launchers and AIPerf adapter,
the transfer warm start and harness, reports and verification.

Reused: Optuna (TPE sampler), pydantic and PyYAML (configuration), llama.cpp (the serving
engine on CPU), AIPerf (optional measurement tool), SQLite (state). The model (SmolLM2-135M,
Apache-2.0) is downloaded, not redistributed.

## 11. Reading a measured study yourself (30 minutes)

Work through `runs/cpu-llamacpp-g1` (in the evidence archive) with these steps; each one
answers a question an interviewer may ask.

1. `titan inspect --run runs/cpu-llamacpp-g1` — the trial table: which trials were feasible,
   where each proposal came from (`initial_design`, `tpe`, `tpe_duplicate_fallback_random`), and
   the confirmation verdict.
2. `titan verify --run runs/cpu-llamacpp-g1` — eleven checks. Read `metric_recomputation`: it
   recomputes every attempt's metrics from `requests.jsonl` and compares them with the stored
   values.
3. Open `attempts/A00007/outcome.json` → `outcome.effective_config`: `parallel: 8` and
   `n_ctx_per_slot: 512` were read back from the running server (`/props`), threads from its log;
   `environment.unverifiable_settings` lists `ubatch_size`, which llama.cpp accepted on the command
   line but reports only at debug verbosity (`-lv 4`). Compare with `server.log`
   (`n_slots = 8, n_ctx_slot = 512`).
4. Same file → `outcome.quality`: greedy exact-match of four prompts against the single-slot
   reference — a smoke check that concurrency did not corrupt outputs, not a quality benchmark.
5. Same file → `environment.loadavg_before_after_cohort` (≈ 1.0: the two pinned busy processes)
   and `metrics.client_scheduling_lag_ms` (max ≈ 3 ms): evidence that the client kept to the
   schedule and nothing else was competing for the CPU.
6. The budget ledger, straight from the database:
   `python -c "import sqlite3; c = sqlite3.connect('runs/cpu-llamacpp-g1/study.sqlite'); print(c.execute('select attempt_id, trial_id, status, consumed from attempts').fetchall())"`
   — 14 attempts, all consumed, all `succeeded`.

Then notice the most important property of this result: **goodput saturates.** Four feasible
configurations scored 1.234–1.254 req/s because once every request meets its SLO, goodput can
only equal the cohort size divided by the drain time, which is bounded by the workload's own
arrival rate. Under a fixed offered load the objective cannot rank configurations that all keep
up — their differences are noise. Separating them needs a different question, for example the
highest arrival rate each configuration can sustain within the SLOs (see § 13, question 15).

## 12. Exercises (with expected outcomes)

1. **Add a validation rule.** Make `semantic_errors` (config.py) reject `warmup_requests`
   greater than `num_requests`. Warm-up requests are generated separately from the measured
   cohort (`workload.build_workload`), so this is a policy rule — a warm-up longer than the
   measurement is almost always a typo — not a correctness rule; say so in the message. Add a
   parametrised case to `tests/unit/test_config.py`. *Expected:* `titan validate-config` on a
   config with `warmup_requests: 500, num_requests: 48` exits 3 with your message; all other tests
   still pass.
2. **Modify a baseline method.** Give `RandomSearch` a `max_per_value` option that avoids
   proposing the same `batch_cap` more than twice in a row; keep it a pure function of
   `(seed, history, k)`. *Expected:* the crash/resume equivalence test still passes (proof that
   you kept determinism), and the demo's proposal sequence changes.
3. **Reproduce a metric by hand.** In your demo run, pick an attempt whose `outcome.json` has
   `"execution_status": "succeeded"` (failed attempts, such as a simulated out-of-memory launch,
   have no `requests.jsonl`). From its `requests.jsonl`, keep the requests with
   `status == "succeeded"`, TTFT = `first_content_offset_s − issued_offset_s` ≤ 0.5 s and
   E2E = `completed_offset_s − issued_offset_s` ≤ 5 s; divide their count by
   (largest `completed_offset_s` − smallest `issued_offset_s`, counting failed requests' terminal
   times too) and compare with `metrics.rates.request_goodput` in `outcome.json` (for example
   64 qualified ÷ 61.2255 s = 1.04532 req/s for A00002 of the reference demo). *Expected:*
   agreement to at least 9 significant digits — then run `titan verify` and read the
   `metric_recomputation` check, which does the same for every attempt. Bonus: change one
   `completed_offset_s` in a copy of the study and watch `verify` fail on that attempt's hash.

## 13. Interview questions, answered from this repository's evidence

Short answers you can defend line by line; each points at the file or result behind it.

1. **Why does TITAN exist when AIPerf already tunes parameters?** AIPerf's adaptive search
   (0.14 documentation) tunes the *benchmark* — client-side variables such as concurrency and
   request rate — against a deployment someone else runs; its documentation does not describe
   starting servers, searching server settings, or resuming an interrupted search. TITAN searches
   the *server's* settings, owns every server it starts, and keeps crash-safe attempt-level
   accounting, while using AIPerf as an optional measurement tool (docs/related_work.md). If
   AIPerf adds server-side search, what remains distinct is the accounting and evidence
   discipline and the transfer study.
2. **What is the distinct engineering contribution?** Not a new optimiser or load generator —
   the contract around them: metric definitions with failure-censoring and an explicit
   denominator, tested against hand-calculated oracles; an attempt state machine that charges
   budget at launch, writes artifacts before terminal records and never resets budgets on resume
   (fault injection at seven points, SIGKILL, SIGINT, SIGTERM, SIGHUP); owned-process identity so
   that a server left behind by a crash is stopped by the next `titan resume` (signals stop it
   before exit; a hard kill leaves it running until then); confirmation on a fresh sample; and
   `titan verify`, which recomputes every number from raw records.
3. **What research claim has actually been tested?** Whether, on four CPU workloads with a
   16-configuration llama.cpp grid measured exhaustively twice, a nearest-workload warm start
   reaches 95 % of the grid's best feasible goodput in fewer attempts than random search or
   cold-start TPE under a six-attempt budget, with whole workloads held out. Outcome: the
   pre-declared rule was met (mean 1.00 attempts vs 2.10 random and 2.20 TPE), but warm starts from
   a *random* other workload did exactly as well, and a fixed first guess that uses no history
   (8 slots × ubatch 512) would also have scored 1.00 on every workload: the space has a good region
   shared by all four workloads, so neither history nor similarity is shown to help. A live
   re-measurement on fresh samples confirmed the warm-start choice on 3 of 4 workloads
   (docs/evidence.md § E4–E6; reading rules fixed in advance, question 4).
4. **What would falsify the transfer hypothesis?** Written down before the campaigns ran, after
   the first of the four grids had finished (project_state/DECISIONS.md D14 and its erratum): the warm start not needing fewer attempts than both
   random and TPE, with paired bootstrap intervals excluding zero on at least half of the held-out
   workloads; warm starts from *randomly chosen* sources doing as well (then similarity is not
   what helps); and any workload where transfer does worse (negative transfer). If most
   configurations reach the target anyway, the study is uninformative rather than supportive.
5. **Why is your metric denominator correct?** Goodput divides qualified requests by the full
   drain — first issue to last terminal event, failures and timeouts included. Ending the window
   at the last *issue* would ignore the backlog a slow configuration leaves behind, and counting
   only successful requests would reward a server that drops work. `tests/unit/test_metrics.py`
   checks the hand-calculated example (goodput 0.3 req/s over T = 10 s), inclusive bounds, and
   an unsent request counting against *offered* attainment (and blocking a feasibility verdict); the AIPerf cross-check matched AIPerf's own
   benchmark duration within 0.2 ms (§ E3).
6. **How do you handle an infeasible default?** The declared baseline is measured first and is
   the baseline arm of confirmation. When it is infeasible, a speed-up ratio is meaningless, so
   the verdict is `confirmed_baseline_infeasible`: the selection meets the SLOs on a fresh sample
   and the baseline does not — exactly the measured CPU result (single-slot baseline 25 % and
   70 % attainment; selection 100 % on both samples). Be precise about what the baseline is:
   there it was a single-slot server, *not* llama.cpp's own default, which at that commit is
   `--parallel -1` (auto: four slots with a unified KV cache) and was not measured — an
   honest gap to name before anyone else does.
7. **How do you stop failures from biasing results?** Failures stay in every denominator; in the
   p95 constraint a failed request counts as infinitely slow, so more than 5 % failures makes a
   configuration infeasible; a configuration is feasible only if every repetition executed and
   every scheduled request was actually sent (otherwise the load was not delivered and the verdict
   is `unknown`); failed and incomplete trials are never eligible; interrupted attempts stay
   charged; retries are allowed only for transient failures (at most two) and are charged too.
   `verify` re-derives eligibility and the confirmation verdict from stored records.
8. **What happens if a trial crashes halfway through?** Outcome files are written atomically
   before the database record that stores their hashes. On restart `resume` detects the dead
   session by its stale heartbeat, relabels the in-flight attempt `interrupted` (still charged),
   stops the server it owned if `(pid, start_ticks)` still match, and repeats that repetition. At
   a clean boundary the study continues with exactly the same proposals
   (`tests/integration/test_resume.py`, seven crash points). Resume also re-runs the backend
   preflight and refuses a changed engine, model or tool. Not guaranteed: identical measurements
   after a resume, or exactly-once effects on the server.
9. **What does the CPU demo prove?** Two different things. The synthetic demo proves software
   behaviour only (search, budgets, failures, resume, reports) and says so on every page. The
   measured CPU study proves that the whole measurement path works on a real engine — server
   lifecycle, settings read back from the server, streamed timestamps, metrics, quality smoke
   check, confirmation — and that on this machine concurrency turned an infeasible single-slot
   baseline into a feasible configuration, confirmed on a sample it was not selected on.
10. **What does it leave unproven?** GPUs and vLLM on real hardware (only a fake CLI was
    exercised); larger models; whether TITAN beats AIPerf or `vllm bench sweep` (not run); TPE's
    advantage over random (in G1 it mostly fell back to random); output quality beyond a
    four-prompt smoke check; energy and memory; statistical significance (two confirmation runs
    per arm).
11. **Why did you choose this optimizer?** TPE is established, handles categorical and
    conditional parameters natively, works with few observations, and is available in Optuna,
    so TITAN reuses it. It is wrapped so proposals are a pure function of seed and history, which
    makes resume exact. A Gaussian-process method (BoTorch) would add a heavy dependency for small
    categorical spaces. Honest caveat: in the 16-point CPU space TPE kept re-proposing measured
    points; the random fallback was replaced by nearest-unvisited (D12). In spaces this small,
    exhaustive or random search is hard to beat — which is why both are always reported.
12. **How do you prevent workload leakage?** Whole workloads are held out
    (leave-one-workload-out). A target's prior is built only from the other workloads' grids; the
    warm start refuses any prior containing the target's task id, workload id or checksum;
    descriptors use only planned properties (lengths, arrival rate), normalised with source-only
    statistics; the target's reference table is used only to score selections afterwards.
    `splits.json` records the check for every target.
13. **How are tuning costs counted?** In attempts (one server launch and one measured cohort)
    and in active seconds. An attempt is charged when it starts, including retries and interrupted
    attempts; confirmation attempts are reserved so the search cannot starve them. In the transfer
    study every method gets the same per-target budget, warm-start attempts are charged to the
    target, and the one-off cost of measuring the source grids is reported separately
    (`prior_acquisition_cost`), never hidden.
14. **What result surprised you?** Goodput saturation: four configurations scored 1.234–1.254
    req/s, because once every request meets its SLO under a fixed arrival schedule, goodput is
    capped by the arrival rate — the objective separates "keeps up" from "does not" but cannot
    rank configurations that all keep up (§ 11). Also: TPE's re-proposals in a tiny space; how
    noisy a p95 is at n = 48 (741–1657 ms for one configuration); and, less pleasantly, that the
    build session's own background job contaminated a measurement — the reason the host lock
    exists (D11). The transfer study added two more: indiscriminate reuse of *any* measured
    workload's best configurations worked as well as nearest-workload retrieval, and the
    out-of-distribution guard, meant as a safety net, only cost attempts. And the excluded run
    showed overloaded configurations varying up to 2.7× between runs while feasibility verdicts
    held.
15. **What would you improve with another week and a second GPU?** Run the GPU lane (vLLM on one
    GPU) with `vllm bench sweep` on the same grid as the native baseline; replace the saturating
    objective with a capacity question (the highest arrival rate each configuration sustains
    within SLO) where configurations all keep up; grow the transfer study to at least eight
    workloads and confirm transfer selections with fresh measurements rather than replay; and use
    the second GPU for a held-out-device (hardware-transfer) study, with NVML energy as a
    separately labelled experiment.
