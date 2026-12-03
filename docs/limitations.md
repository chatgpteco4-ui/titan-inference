# Limitations and unsupported cases

## Evidence limits (what has *not* been shown)

* **At a fixed offered load the objective cannot rank feasible configurations.** Goodput's
  denominator is at least the offering window, so every configuration that keeps up is capped near
  the offered rate (G1: 1.301 req/s for any server; the four feasible configurations scored
  1.234–1.254). The search finds *feasible* configurations; which feasible one it reports is close
  to noise. A capacity objective (highest rate meeting an attainment target) is not implemented.
* **The G1 verdict did not replicate** under the rule pre-declared in D17 (2 of 4 fresh samples,
  evidence § E7). 8 × 128 beat 1 × 512 on every sample, but feasibility followed each sample's
  realised arrival rate (0.65–1.56 req/s for a nominal 1.0).
* **The CPU baseline is weak.** It is a single slot; llama.cpp's own default (four slots, unified
  KV cache) was not measured, and how the 1.0 req/s operating point was chosen is not recorded.

* **No GPU result exists.** The build container had no GPU device. The vLLM launcher is
  implemented and tested against a fake CLI only (`verification_level: integration_tested`,
  never `gpu_executed`). Nothing in this repository estimates GPU performance from CPU data.
* **Measured results are CPU-only and small-scale**: a 135M-parameter model (Q8_0) on one
  pinned core of a shared 2-vCPU cloud VM, with the load generator on the other core. They show
  that the measurement path works and how *this* llama.cpp build behaves *here*; they do not
  generalise to other models, engines or hardware.
* **No native-tool baseline was run** (AIPerf's own adaptive search, `vllm bench sweep`). TITAN
  therefore makes no claim of beating them.
* **Transfer evidence is a pilot, and history is not shown to help**: four CPU workloads, one
  model, one machine, replayed over measured grids with two recorded repetitions per configuration.
  The design had no zero-history arm; computed afterwards, a fixed first guess of 8 slots ×
  ubatch 512 reaches the target at attempt 1 on all four workloads, exactly like the warm start
  (E4). Warm starts from a *randomly chosen* workload did as well as nearest-workload retrieval, so
  neither history nor similarity is supported as the mechanism. The 20 seeds per arm overstate the
  evidence: the warm start's first proposal is identical across seeds, and two workloads have
  identical target sets. Replay reproduces recorded noise, not fresh variation; the selections were
  re-measured live once and confirmed on 3 of 4 workloads (E6). The out-of-distribution guard cost
  attempts; most "TPE" proposals were the nearest-unvisited fallback; the bootstrap intervals cover
  optimizer seeds over one measured grid, not measurement noise.
* **Workload samples are small** (18–48 requests). The realised arrival rate of a Poisson sample
  varies enough between samples to flip feasibility verdicts (E6: rag-long; E7: the G1 replication).
  Results are verdicts about the measured samples; longer cohorts or rate-controlled arrivals would
  tighten them. Tail estimates are correspondingly coarse: in a 48-request attempt the
  failure-censored p95 TTFT is the 46th of 48 order statistics (nearest rank), and even the sample
  maximum exceeds the true p95 only with probability 1 − 0.95⁴⁸ ≈ 0.915, so no distribution-free
  95 % upper confidence bound on p95 exists inside such a sample. At least 59 requests are needed
  before the maximum is such a bound for p95, and 299 for p99. If a configuration's true p95 sits
  exactly at the limit, its 48-request estimate falls below the limit with probability ≈ 0.57, so
  verdicts near the limit are close to a coin flip — consistent with the failed G1 replication (E7).
* **Run-to-run variance is large for overloaded configurations**: up to 2.7× between two runs of
  the same protocol, while feasible configurations reproduced within 6 % and feasibility verdicts
  reproduced (evidence.md § E2). Single-run comparisons between infeasible configurations are
  not meaningful.
* **Confirmation is descriptive** (two repetitions per arm by default); no significance test is
  claimed for single-study comparisons. The default 2 % parity tolerance is far below the measured
  run-to-run variation of a single configuration (5–15 %), so `confirmed_improvement` and
  `confirmed_regression` should be read as "observed"; arms are interleaved ABAB, so a monotonic
  drift during confirmation favours the same arm every time.
* **Quality checks are smoke tests** (greedy exact-match against a single-slot reference on a
  few prompts). They detect gross serving corruption; they are not task-quality evaluations.
* **Energy, memory and custom kernels: not measured** (no NVML/GPU). The corresponding
  acceptance items are `blocked_by_environment`.
* **Shared-VM noise**: the cloud container may have noisy neighbours. TITAN records load
  averages and pins processes, but cannot remove hypervisor-level interference. One live study
  was contaminated by the build session's own concurrent work, quarantined in
  `runs/excluded/`, and re-run cleanly.

## Software limits

* Study directories must be on a local POSIX filesystem (flock/fsync/rename). Synced folders
  such as OneDrive are unsupported for writers.
* Linux is the tested platform; Windows code paths exist but are untested (use WSL2 for
  llama.cpp/vLLM anyway).
* The synthetic backend simulates open-loop arrivals only; closed-loop workloads run on live
  backends with the native load generator. The AIPerf adapter replays open-loop schedules only.
* llama.cpp's `--batch-size` and `--ubatch-size` are applied on the command line but reported by
  the server only at debug verbosity (`-lv 4`), which TITAN does not enable during measurements
  (logging overhead), so they are recorded as *unverifiable* settings; slots, per-slot context and
  threads are verified. llama.cpp clamps `n_batch` to the context size and `n_ubatch` to `n_batch`;
  the shipped search spaces never trigger the clamp, but a custom space could, undetected.
* The vLLM effective-configuration parser looks for `max_num_seqs=`/`max_num_batched_tokens=` in
  the server log; other versions may print them differently (then they are listed as
  unverifiable rather than assumed).
* Replay supports exact configurations only; prediction/interpolation mode is not implemented
  and is never substituted.
* Conditional search-space parameters support one level of dependence on a finite parent.
* Multi-objective (Pareto) optimisation, BoTorch/GP surrogates and cross-hardware transfer are
  not implemented in v0.1.
* Contamination is detected by humans, not by rules: load averages are recorded around every live
  cohort and client lag is checked against a threshold, but no automatic rule marks an attempt as
  suspect (the 50 ms lag check stayed silent on the attempts the project itself excluded).
* On SIGINT, SIGTERM or SIGHUP, TITAN cancels the running attempt, stops the server it owns and
  waits up to 20 s for the backend thread; a supervisor should allow at least 30 s before escalating
  to SIGKILL. After SIGKILL (or an out-of-memory kill) the server outlives TITAN until `titan
  resume` reconciles it by `(pid, start_ticks)`; servers started during preparation (the quality
  reference) are recorded in the same process table. A server killed in the moment between its
  spawn and its registration is not recorded and is never reconciled.
* Servers are started with a `preexec_fn` (CPU pinning) from a worker thread; CPython documents
  that this can deadlock the child in multi-threaded programs. It has not been observed here.
* Study directories record the host name and absolute paths (sessions table, logs, commands);
  review them before publishing a study directory.

## Known methodological choices a reviewer may contest

* Request-origin event = issue time (not scheduled time). Client lag is reported separately and
  flagged above a threshold; a scheduled-origin variant would charge client lag to latency.
* Failure-censored tails make constraints strict: a configuration with more than 5 % failures
  cannot meet a p95 constraint at all, by design.
* The transfer study's empirical reference is the best feasible value *in the grid*; regret is
  relative to it, not to a global optimum.

## Added after the principal-engineer review of v0.1.0 (2026-12-03)

A separate AI agent reviewed v0.1.0 from a GPU-inference engineer's perspective
([review and dispositions](release/PRINCIPAL_ENGINEER_REVIEW.md)). Limitations it found that are
not fixed in code yet:

* **Cohorts never reach steady state.** For overloaded configurations TTFT rises through the whole
  cohort (G1 1 × 512: Spearman ρ = +0.88 between TTFT and issue order; median 1.95 s for the first
  16 requests, 6.35 s for the last 16), so their p95 depends on cohort length rather than on the
  configuration. Warm-up is three sequential requests at concurrency 1 for every configuration, so
  batched code paths are not warmed. Feasible configurations show no trend (ρ ≈ +0.05).
* **TPOT is conditional on success**, while the TTFT and end-to-end constraints are failure-censored:
  failed or timed-out multi-token requests do not enter the TPOT tail.
* **Pre-declaration times cannot be checked publicly**: decisions D14–D17 were written before
  measuring, but the public history starts at the squashed release commit.
* **The quality gate** (greedy exact match on 4 × 16 tokens against a single-slot reference) is
  adequate for llama.cpp on CPU; on GPUs batch-variant kernels legitimately change greedy
  continuations, so it would be flaky or too loose there.
* **No GPU telemetry**: only the GPU name, memory size and driver are recorded; no clocks, power,
  throttling, memory samples or engine `/metrics`, and no idle-GPU check before an attempt.
* **vLLM read-back is weaker than llama.cpp's**: current vLLM logs `max_num_seqs` only in its
  "non-default args" line, i.e. as parsed, not as applied; TITAN records which source each value
  came from (`observed_from`). Checked against vLLM's source, not against a GPU run.
* **Minor engineering gaps**: the loopback port is chosen by binding port 0 and released before the
  server binds it (a narrow race); one SQLite connection is shared across threads with locked
  writes but unlocked reads; `mypy --strict` reports 8 errors.

Fixed after the review (CHANGELOG, *Unreleased*): servers that outlived an interrupted session when
requests were in flight; worker processes that outlived their server's process group leader; the
GPU-check bypass that could label an unverified run `measured_local_gpu`; affinity set in a
`preexec_fn` while threads run; a version bump making `verify` fail on older studies' reports.
