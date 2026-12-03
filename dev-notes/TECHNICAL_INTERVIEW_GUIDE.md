# Technical interview guide — titan-inference

This guide prepares you to discuss TITAN with a demanding interviewer (an inference-systems,
GPU or ML-infrastructure engineer). It complements [docs/learning_guide.md](../docs/learning_guide.md),
whose § 13 answers fourteen evidence-based questions; read that first. Every number below links to
its source so you can open the artifact during the conversation.

## 0. Ground rules

1. **Say how it was built.** TITAN was designed, implemented, measured and documented by an AI
   coding agent from your engineering brief. Interviewers will probe until they find what you do
   not understand; being candid up front turns that into a conversation about engineering
   judgement. Prepare by doing the exercises in § 6 yourself until you can explain every line of
   the code tour without notes.
2. **Never claim GPU or CUDA work.** There is no CUDA code and no GPU result. Section 4 gives you
   accurate background for GPU questions; label it as background, not as something TITAN measured.
3. **Lead with limits when you cite a number.** "On one pinned CPU core with a 135M model…" costs
   two seconds and protects every later answer.

## 1. The one-minute version

> Serving engines expose scheduler settings — concurrent sequences, batch sizes — whose best values
> depend on the traffic and the hardware, and every candidate costs minutes of exclusive hardware
> time. TITAN treats tuning as a budgeted, constrained search: maximise goodput (requests per
> second that met their latency SLOs) subject to a failure-censored tail-latency limit, charge every
> server launch to a crash-safe budget, and re-measure the winner against a declared baseline on a
> fresh workload sample before calling it an improvement. Every number traces to raw per-request
> records, and an independent script recomputes them. It is measured on CPU with llama.cpp only;
> the GPU path is implemented but has never run on a GPU. Its own evidence limits its claims: at a
> fixed load the objective can only separate configurations that keep up from those that do not,
> the headline CPU verdict held on 2 of 4 fresh samples in a pre-declared replication, and the
> transfer warm start did no better than a fixed guess that uses no history.

## 2. Numbers to know (and where they live)

| Number | Meaning | Source |
|---|---|---|
| 0.261 → 1.254 req/s | G1 search sample: single-slot baseline vs selected 8 slots × ubatch 128 | [verified results § 1](../docs/release/VERIFIED_BENCHMARK_RESULTS.md) |
| 25 % vs 100 % | requests within SLO for those two (12/48 vs 48/48) | same |
| 0.735 vs 1.086 req/s, 67/96 vs 96/96 | confirmation on a fresh sample, two runs per arm: baseline infeasible, selection feasible | same |
| 15–17 ms → 60–70 ms | median time per output token, 1 slot vs 8 slots: the price of concurrency | same |
| 7.2 × 10⁻⁵ | relative goodput difference between TITAN's and AIPerf's accounting of the same 48 requests | § 2 |
| 2.10 / 2.20 / 1.00 / 1.00 | mean attempts to reach 95 % of the best feasible goodput: random / TPE / nearest-workload warm start / random-workload warm start | § 3 |
| 79 % | share of TPE's adaptive proposals in the transfer campaigns that were the nearest-unvisited fallback | § 3 |
| 3 of 4 | transfer selections confirmed live on fresh samples; rag-long failed because its sample arrived 22 % faster | § 4 |
| 2 of 4 | fresh samples on which the G1 verdict held in the pre-declared replication (D17 required 3); realised rates 0.65–1.56 req/s for a nominal 1.0 | [verified results § 5](../docs/release/VERIFIED_BENCHMARK_RESULTS.md) |
| 1.3011 req/s | the goodput ceiling every G1 search attempt faced (48 requests offered over 36.892 s); feasible configurations scored 1.234–1.254 | § 1 |
| 1.00 | attempts-to-target of a fixed "8 slots × ubatch 512" first guess on every workload, computed post hoc: the zero-history control the transfer design lacked | § 3 |
| 2.7× vs 6 % | run-to-run spread of overloaded vs feasible configurations across two runs of the G1 protocol | [evidence § E2](../docs/evidence.md) |
| 151 tests on `main` (145 at v0.1.0), 7 crash points, 4 interrupt signals, 677 of 677 verified studies, 0.0 recomputation difference | engineering evidence | [engineering audit § 2](../docs/release/FINAL_ENGINEERING_AUDIT.md) |

## 3. Code tour (fifteen minutes, in execution order)

| Step | File and function | What to explain |
|---|---|---|
| 1 | `cli.py` → `main`, `build_parser`, `_run_study` | Commands, exit codes (`errors.py`: 0, 1–7, 130), `--set` overrides |
| 2 | `config.py` → `load_config`, `semantic_errors`, `protocol_hash` | Strict schema (unknown keys are errors), cross-field rules, authorised paths, the protocol hash that blocks resuming a changed experiment |
| 3 | `workload.py` → `build_workload` | Seeded open-loop schedules; separate search and confirmation samples; checksums |
| 4 | `study.py` → `Study.run`, `_search`, `_execute_attempt`, `_finish_trial` | Budget charged at launch; retries only for transient failures; eligibility (complete, feasible, single non-predicted origin, quality not failed) |
| 5 | `optimizers/tpe.py` → `_ask` | History replayed into a fresh Optuna study at every step → proposals are a pure function of seed and history → exact resume; duplicate handling with a recorded fallback |
| 6 | `backends/live.py` → `LlamaCppLauncher.start`, `LiveBackend.evaluate` | Fresh loopback server per attempt, readiness, settings read back from `/props` and logs, warm-up, quality check, process-group stop |
| 7 | `backends/loadgen.py` → `run_cohort`, `one_request` | Open-loop dispatch with client-lag records; streaming timestamps; timeouts end at the timeout instant; token counts from server usage when available |
| 8 | `metrics.py` → `cohort_metrics`, `aggregate_candidate` | The definitions in § 5 below; time-weighted pooling; failure-censored tails; feasibility rule |
| 9 | `storage.py` | SQLite + immutable artifacts; artifacts written and hashed before the terminal record; `flock` writer lock; heartbeats |
| 10 | `confirmation.py` → `confirmation_verdict` | A pure function the engine stores and `verify` re-derives |
| 11 | `verify.py` → `verify_study` | Eleven checks recomputed from raw records; warnings vs failures |
| 12 | `transfer_study.py` → `reference_table`, `analyse_campaign` | Grouped holdouts, hidden reference tables, attempts-to-target with capping |

## 4. Questions by area, with answers you can defend

### A. Metrics and statistics

**Why goodput instead of throughput?** Throughput rewards finishing everything eventually;
users experience latency. Goodput counts only requests that met every per-request SLO, divided by
the full cohort duration, so a configuration cannot win by queueing work.

**Why must `T` run to the last terminal event?** Truncating at the last issue or at a fixed
horizon would drop slow and timed-out requests from the denominator and flatter overloaded
configurations. TITAN's `T` starts at the first issue and ends at the last completion, failure or
timeout instant — and never before the last issue (a defect in that edge case was fixed during the
release audit).

**What is a failure-censored tail and why use it?** Each issued request contributes its latency if
it succeeded and +∞ otherwise. A p95 constraint then cannot be met with more than 5 % failures.
Averaging only successful latencies would let a configuration improve its tail by failing slow
requests.

**Why nearest-rank quantiles?** They never interpolate, exist for every n, and work with +∞ values.
The cost: with n < 20 the p95 is the maximum, and reports say so. AIPerf interpolates linearly;
on the same 48 requests the two definitions gave 1114.1 vs 1111.2 ms, and TITAN's independent
script reproduces AIPerf's figure exactly.

**What is the winner's curse here, and what does TITAN do about it?** Selecting the maximum of
noisy measurements biases the selected value upwards. TITAN re-measures the selected configuration
and the baseline on an independent workload sample, interleaved, and reports a verdict.

**Why no significance test?** Two runs per arm cannot support one; the verdict is labelled
descriptive. The transfer study's bootstrap resamples *campaigns* (optimizer seeds), never
requests, and says it covers seed variability, not measurement noise.

### B. Systems: what happened on the CPU

**Why did concurrency help so much?** With one slot, requests arriving at about 1 per second
queue behind each other: TTFT grows with queue length (p95 8.6 s). With several slots the server
batches the decode steps of several sequences into one forward pass (continuous batching), so the
queue drains and TTFT falls under the 2 s SLO.

**Why did per-token time rise from ~16 ms to ~65 ms?** Each decode step now processes several
sequences, so every sequence waits for the whole batch. A hedged interpretation you can offer:
the single-slot time per token is close to the time needed to stream the ~145 MB of Q8 weights
through one core's memory bandwidth, which suggests decode was memory-bound and batching
amortised each weight read over several sequences. No bandwidth counters were recorded, so present
this as a hypothesis.

**What are `--parallel`, `--batch-size` and `--ubatch-size` in llama.cpp?** Slots are independent
sequences decoded together; `n_batch` is the logical batch of tokens submitted per call and
`n_ubatch` the physical micro-batch actually computed at once. llama.cpp clamps `n_ubatch ≤ n_batch ≤
context`. At the pinned commit `--parallel` defaults to `-1`, which resolves to four slots with a
unified KV cache — not the single-slot baseline TITAN measured. Say this before the interviewer does.

**Why did ubatch 32 hurt long prompts?** Prefill of a 200–400-token prompt is split into more
micro-batches, adding per-call overhead while the single core is already the bottleneck
([technical report § 6](../docs/technical_report.md)).

**Why a fresh server per attempt?** Cold, comparable state: no prompt cache or warmed allocator
from the previous configuration (`cache_prompt: false` as well), at the cost of start-up time,
which is excluded from the measurement.

### C. GPU serving (background — not measured in TITAN)

**How would you run TITAN on a GPU?** Follow [docs/gpu_runbook.md](../docs/gpu_runbook.md): install
TITAN next to a CUDA build of vLLM, `titan doctor --json`, adapt `configs/gpu_smoke.example.yaml`,
run `titan benchmark` as a smoke test, then `titan optimize`. Before claiming anything, sweep the
same grid with `vllm bench sweep serve` under the same SLO definitions.

**Which vLLM settings matter for this problem?** `max_num_seqs` (sequences scheduled per step)
and `max_num_batched_tokens` (token budget per step, which bounds prefill chunks when chunked
prefill is on) trade TTFT against TPOT; `gpu_memory_utilization` sets how much memory goes to the KV
cache and therefore how many sequences fit before preemption. TITAN's vLLM launcher maps the first
two and reads them back from the server log; none of this has run on hardware.

**What changes about measurement on a GPU?** Asynchronous execution (time only at request
boundaries or after synchronisation), clock and thermal state (record clocks, warm up), memory
fragmentation and preemption under KV pressure, and exclusive device use. TITAN's host lock covers
the last on one host; NVML instrumentation for energy and memory is not implemented.

**Why might a faster kernel barely move goodput?** At the SLO boundary, goodput is often limited by
scheduling and queueing: a faster attention kernel helps only if the request mix spends its time
there. See [learning guide § 5](../docs/learning_guide.md).

### D. CUDA (background — there is no CUDA code in TITAN)

Answer CUDA questions as general engineering knowledge and say so. Typical ones: why decode is
usually memory-bandwidth-bound (one token per sequence per step means low arithmetic intensity;
batching raises it — a roofline argument); why CUDA graphs help decode (they remove per-kernel
launch overhead for small, repeated steps); what occupancy, coalesced memory access and shared-memory
tiling do for a kernel; and why you measure kernels with CUDA events or a profiler after warm-up,
not with host timers around asynchronous launches. If asked what you would build next on the GPU
side, the honest answer is a measured vLLM study with NVML instrumentation, not a custom kernel.

### E. Search and the transfer study

**Why TPE?** It handles categorical and conditional parameters and works with few observations;
Optuna provides it. TITAN wraps it so proposals are a pure function of seed and history. In
16-point spaces it kept re-proposing measured points, so the recorded fallback dominated — in a
space that small, random or exhaustive search is hard to beat, which is why both are reported.

**How is leakage prevented?** Leave-one-workload-out: the prior for a held-out workload is built
only from the others; a check refuses any prior sharing the target's task id, workload id or
checksum (`splits.json`); descriptors use planned properties only; the target's reference table
is used only for scoring.

**What did the transfer study actually show?** Warm starts reached 95 % of the best feasible
goodput in one attempt on every held-out workload (random search needed 2.10 on average, 4.05 on
rag-long). But warm starts from a *randomly chosen* workload did equally well, so workload
similarity was not the mechanism: in this family a few configurations are near-best everywhere.
A fixed "8 slots × ubatch 512" first guess, which uses no history, is in every workload's target
set, so it would also have needed one attempt — the design lacked that control, and the result is
negative for history as well as for similarity. The out-of-distribution guard cost attempts.

### F. Reliability engineering

**What happens on a crash mid-attempt?** Outcome files are written atomically and hashed before
the database records them. `resume` finds the dead session by its stale heartbeat, marks the
in-flight attempt `interrupted` (still charged), stops the server it owned if `(pid, start_ticks)`
still match, and repeats that repetition; at a clean boundary the same proposals follow. Seven
crash points are tested, plus SIGKILL and SIGINT. Not guaranteed: identical measurements after a
resume, or exactly-once side effects on a server.

**Why `(pid, start_ticks)`?** PIDs are recycled; the kernel start time from `/proc/<pid>/stat`
makes the identity unique, so recovery never signals someone else's process.

**Why charge the budget at launch?** Otherwise a crash loop could consume unbounded hardware time
while the ledger shows nothing spent.

### G. Verification and testing

**How do you know the numbers are right?** Three layers: hand-calculated oracle tests for every
metric; `titan verify`, which recomputes all metrics, aggregates, eligibility, the budget ledger
and the verdict from raw records (677 of 677 saved studies pass); and an independent
standard-library re-implementation that imports no TITAN code and reproduces every compared value
with zero difference — including the attempts-to-target of all 400 transfer campaigns and the
eight replication studies. A second cold review rebuilt the headline numbers with its own scripts
and matched them. None of this makes the *conclusions* robust: numbers can be exact and still
describe a sample that does not replicate. A mutation
of the scoring rule makes 288 campaigns disagree, which shows the check can fail.

**What is not tested?** Real GPUs and real vLLM (fake CLI only), Windows and macOS, network
filesystems, and live engines in CI (they need a model and a build).

### H. Security and provenance

Servers bind to loopback; subprocesses use argument lists; YAML is parsed safely; API keys come
from a named environment variable, are never echoed, and are never sent in clear text to a remote
endpoint; load against an endpoint TITAN does not own needs an explicit authorisation block with
rate caps; paths must resolve inside authorised roots. Every attempt records its measurement
origin, so simulated, replayed and measured values cannot be mixed in a result.

## 5. Skeptical questions — candid answers

* **"Did you write this?"** "I wrote the brief and directed the work; an AI coding agent wrote the
  code, ran the experiments and drafted the documentation. I have since worked through it" — say
  this only once it is true — "and I can walk you through any part."
* **"A 135M model on a CPU core — why should I care?"** "It proves the measurement and accounting
  path end to end on a real engine, cheaply and reproducibly. It says nothing about GPU
  performance, and the repository says so."
* **"Why not just use `vllm bench sweep`?"** "For a full grid on a GPU, you should — it is the
  baseline I would run first. TITAN adds budgeted adaptive search, failure-aware feasibility,
  crash-safe accounting and confirmation on fresh data. Whether that finds better configurations
  per GPU-hour is untested."
* **"Your TPE didn't beat random."** "Correct, and expected in a 16-point space; the fallback share
  is disclosed. It is evidence about tiny spaces, not about TPE."
* **"Isn't your transfer result negative?"** "Yes, more than the pre-declared reading suggested.
  Warm starts reached the target in one attempt, but so did warm starts from a random workload, and
  so would the largest setting chosen with no data at all — the design lacked that zero-history
  arm, and a later review found it. What the study shows is that this 16-point space has a good
  region shared by every workload. The 20 seeds are not 20 replications either: the warm start
  proposes the same configuration in every seed, so there are about four workload-level outcomes."
* **"How do I know you didn't cherry-pick?"** "A contaminated run is kept in `runs/excluded/` with an
  explanation; rag-long's failed confirmation and the failed G1 replication are in the README; the
  analysis rules are in DECISIONS D14, D16 and D17 (with an erratum on D14's timing); and every
  number recomputes from raw records."
* **"At a fixed offered load, isn't goodput just the arrival rate for every feasible configuration?
  What does your optimizer optimise?"** "Yes — that is the main design limitation. In G1 every
  attempt faced a ceiling of 1.301 req/s; the feasible configurations differed by one request and
  by drain time, so 8 × 128 beating 4 × 512 by 0.3 % means nothing, and 4 × 128 had 34 % lower
  per-token latency. What TITAN does reliably is find configurations that are *feasible* at a
  declared load. To rank them I would switch to a capacity objective — the highest rate a
  configuration sustains within an attainment target, DistServe's goodput, which AIPerf's
  `max-goodput-under-slo` recipe applies to client concurrency — or add a declared tie-break such
  as lowest TPOT within a tolerance."
* **"Your baseline is a single slot, not llama.cpp's default, and the load was set where it fails.
  Isn't the verdict true by construction?"** "Largely, yes. The default (four slots, unified KV
  cache) was never measured, 4 × 512 was feasible, and how 1.0 req/s was chosen is not recorded —
  the old runbook even advised picking a rate where only the many-slot configuration passes; it no
  longer does. I then ran a pre-declared replication on four fresh samples and the verdict held on
  only two: with 48-request Poisson samples, feasibility follows the realised arrival rate. The
  next study should fix the load by a rule declared up front and use the engine default as the
  baseline."
* **"In a 16-point space, why search at all instead of running the grid?"** "Fair: the grid costs
  16 single-run attempts and G1's search used 14, with TPE mostly falling back. The search
  machinery is meant for spaces too large to enumerate; this space only exercises the accounting
  around it."

## 6. Exercises to do before an interview

1. Hand-compute goodput, issued and offered attainment for the six-request example in
   `tests/unit/test_metrics.py::brief_cohort`, then run the test.
2. Explain why `nearest_rank([...20 values...], 0.95)` returns the maximum, and what changes at
   n = 21.
3. Run `titan demo`, interrupt `titan optimize` with Ctrl-C, `titan resume`, and explain every line
   of `titan inspect` and `titan verify` output.
4. Open `runs/cpu-llamacpp-g1/report/report.html` and find, for the selected configuration, the
   effective settings read back from the server, the unverifiable ones, and the quality result.
5. Change the transfer target from 95 % to 90 % in a copy of `scripts/independent_recompute.py`
   and predict, before running it, which method's mean attempts change most.
6. Sketch the GPU study you would run first: grid, SLOs, workload, repetitions, baseline tool,
   what you would record with NVML, and the pre-declared reading rule.

## 7. What you would do next (in order)

1. A human code review of the metric, state and recovery code.
2. A capacity objective (maximum rate within an attainment target) and rate-controlled or much
   longer cohorts, so that verdicts replicate across samples.
3. One GPU study with vLLM, against `vllm bench sweep` on the same grid, with NVML energy and memory.
4. Larger and continuous search spaces, where adaptive search can matter.
5. A transfer study with more workloads, a second model and zero-history arms, keeping grouped
   holdouts and pre-declared reading rules (in an external registry).
6. An automatic contamination rule from load averages and client lag.

## 8. Phrases to avoid

"Production-ready", "state of the art", "optimised GPU inference", "beats AIPerf / vLLM",
"statistically significant", "I built the CUDA path", or any number without its setup.
