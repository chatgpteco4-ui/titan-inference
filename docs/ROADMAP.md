# TITAN roadmap toward v0.2.0

*Draft of 2026-12-03. TITAN v0.1.0 is an **early-stage research prototype**; this page is a plan,
not a result. Nothing below has been measured unless it says so, and no item is promised by a
date.*

TITAN is an independent project. It is not affiliated with, sponsored or endorsed by NVIDIA, the
vLLM project or the llama.cpp project; product names are used only to identify the software TITAN
works with.

## Where v0.1.0 stands

* **Evidence is CPU-only**: llama.cpp serving SmolLM2-135M on a 2-vCPU VM ([§ E2](evidence.md)).
  The vLLM (GPU) path is implemented but has never run on a GPU.
* **The objective cannot rank feasible configurations**: at a fixed offered load, every
  configuration that keeps up is capped near the offered rate, so the search is in practice a
  feasibility search ([related work](related_work.md#the-objective-fixed-load-goodput-versus-capacity-goodput-added-in-the-publication-round)).
* **Feasibility verdicts rest on small samples**: one attempt offers 48 requests, and its p95 TTFT
  is the 46th of 48 order statistics (nearest rank). Even the sample maximum exceeds the true p95
  only with probability 1 − 0.95⁴⁸ = 0.915, so no distribution-free 95 % upper confidence bound on
  p95 exists inside such a sample; a sample needs at least 59 requests before its maximum is such a
  bound for p95, and 299 for p99. The CPU study's verdict did not replicate
  under its pre-declared rule (2 of 4 fresh samples, [§ E7](evidence.md)) — consistent with this
  noise near the limit.
* **The transfer warm start shows no advantage** over a fixed zero-history first guess
  ([§ E4](evidence.md)).
* **CI is blocked**: GitHub has not started any workflow job, because of an account-level
  restriction on the hosting GitHub account. Every check has been run locally
  ([audit § 10.3](release/FINAL_ENGINEERING_AUDIT.md)).
* **An independent review agrees**: a cold review by a separate AI agent instance, written from a
  GPU-inference engineer's perspective, scored methodology, statistics, search design and novelty
  2 / 5 and systems engineering and code quality 4 / 5
  ([review and dispositions](release/PRINCIPAL_ENGINEER_REVIEW.md)). Its process-cleanup findings are
  fixed on `main`; its methodological findings define this roadmap.

v0.2.0 is about turning a CPU feasibility search into a **GPU capacity search whose decisions
carry stated uncertainty**, compared against the strongest native baselines.

## Principles

1. **Pre-declare how every experiment will be read** (decisions D14/D16 in
   `project_state/DECISIONS.md`) and publish the result whichever way it falls.
2. **Equal budgets, strongest baselines**: every comparison is at the same measured GPU-hours,
   against vLLM's own grid sweep and AIPerf's adaptive search, not against a strawman.
3. **Uncertainty with every number**: sample size, interval and estimator are reported beside each
   percentile, rate and ratio.
4. **Provenance stays intact**: simulated, replayed, predicted and measured values keep separate
   `measurement_origin` labels, and `titan verify` plus the stdlib recomputation must reproduce
   every published value.

## Workstreams, in priority order

### P0 — Release engineering (unblocks everything else)

| Item | Acceptance criterion |
|---|---|
| CI on GitHub's runners once the hosting account's billing hold is lifted | all jobs green on CPython 3.10–3.13 for the v0.2.0 commit; only then a CI badge |
| CodeQL default setup and Dependabot alerts (enabling the latter was refused while the account is locked) | both enabled; no open high-severity alert at release |
| Signed provenance for release assets (GitHub artifact attestations) and an SBOM | `gh attestation verify` passes for every asset; SBOM attached |
| PyPI publication through trusted publishing | `pip install titan-inference==0.2.0` works in a clean environment |

### P1 — Capacity objective (methodology)

*Question:* can TITAN rank configurations by the highest arrival rate at which they still meet the
SLOs, at an affordable measurement cost?

* For a candidate configuration, estimate its **SLO capacity** λ\*: the largest offered rate at
  which the attainment target (e.g. 95 % of requests within TTFT and end-to-end limits) and the
  failure-censored p95 TTFT limit both hold — DistServe's notion of goodput
  ([arXiv:2401.09670](https://arxiv.org/abs/2401.09670)), applied to server settings.
* Bracket λ\* with geometrically spaced rates, then bisect; decide each probe with a **sequential
  test** on the attainment proportion (Wilson or Clopper–Pearson intervals; stop as soon as the
  interval clears the target), so clearly infeasible probes stop early and are charged to the
  budget like any other attempt.
* Search over configurations to maximise the **lower confidence bound** of λ\*, with each capacity
  estimate as one budgeted, resumable, multi-attempt evaluation; AIPerf's `smooth_isotonic` or
  `monotonic_sla` planner is a candidate inner loop.
* Verdicts become three-valued — feasible, infeasible, **inconclusive** — from exact binomial bounds,
  with the operating characteristic of each rule published
  ([methodology § 5](methodology.md#operating-characteristic-of-the-feasibility-rules-added-after-publication)).
* *Acceptance:* on the discrete-event simulator, where λ\* is known, the estimate lands within a
  declared tolerance in a declared fraction of seeds; cost per configuration is reported; tests
  cover the interval arithmetic, the stopping rule and resume in the middle of a bisection.

### P2 — First GPU study (evidence)

*Question:* on one NVIDIA GPU, does TITAN find a vLLM configuration with higher SLO capacity than
vLLM's defaults, and does it reach it with fewer GPU-hours than a grid sweep or AIPerf's adaptive
search?

* **Setup (to be fixed before any run):** one GPU recorded through NVML (model, driver, clocks,
  power limit); a pinned vLLM release; an open-weights 7–8B instruct model in BF16; workloads of
  at least three shapes (short chat, long-prompt/short-answer, short-prompt/long-answer) from
  TITAN's generator plus one licence-checked public trace.
* **Search space:** `max_num_seqs`, `max_num_batched_tokens`, chunked prefill on/off, prefix
  caching on/off, `gpu_memory_utilization`; out-of-memory and start-up failures are recorded as
  censored outcomes, never dropped.
* **Baselines at equal GPU-hours:** vLLM defaults; vLLM's own `benchmarks/auto_tune/auto_tune.sh`
  and `vllm bench sweep` over the same grid; an exhaustive grid scored with the capacity objective
  (the ground truth); the configuration AISimulate (formerly AIConfigurator) recommends, where the
  model, GPU and backend are in its support matrix; AIPerf's `max-goodput-under-slo` recipe for
  client load at the default server settings; TITAN random and TPE over at least 10 search seeds.
  The headline number is GPU-hours to reach a configuration within 5 % of the grid-best capacity.
* **Measurement protocol:** time-based warm-up at the target load; a steady-state window of
  minutes per probe that excludes ramp-up and drain, with a trend test; fixed-span (or shared)
  arrival schedules across arms; latency also from the scheduled send time, with a run invalidated
  when the client falls behind; at least three independent runs per point, runs (not requests)
  treated as replicates; run lengths sized to the percentile claimed, as MLPerf Inference's rules do
  for tail-latency claims.
* **Metrics:** SLO capacity with interval; TTFT / inter-token / end-to-end p50, p95, p99 with n and
  distribution-free order-statistic intervals (p99 only where n ≥ 299); output tokens/s;
  **energy per output token** from NVML power samples; KV-cache usage and preemptions from vLLM's
  `/metrics`.
* **Protocol:** written as a new decision record before the first GPU minute; at least three
  replicates per final comparison; confirmation on fresh workload samples; every raw request
  record published.
* *Acceptance:* the study runs end to end, `titan verify` and the stdlib recomputation reproduce
  every reported value, and the result is published whichever way it falls.

### P3 — Statistics and measurement fidelity

* Report n and an order-statistic interval beside every percentile; flag or refuse a tail estimate
  that the sample cannot support.
* Confirmation with at least five counterbalanced (ABBA) replicates over at least two fresh samples
  and an interval-based rule; rename the `confirmed_*` labels to say what two runs can support.
* Censor TPOT for requests that did not succeed, like TTFT and end-to-end latency.
* Replace the greedy exact-match quality gate with token- or log-probability agreement under a
  tolerance (GPU kernels are batch-variant), and record the engine's determinism settings.
* Idle-GPU precheck; invalidate an attempt on clock or throttle changes; wait until a stopped
  engine's GPU memory is released before the next attempt.
* Close the minor gaps: a per-attempt model alias checked through `/v1/models` instead of a released
  port; locked (or separate) SQLite reads; `mypy --strict`.
* Detect warm-up and steady state from the data (for example MSER-5) instead of a fixed warm-up.
* Record server-side telemetry (vLLM and llama.cpp `/metrics`) and GPU telemetry (NVML; DCGM where
  present) as separately labelled evidence.
* Model unequal noise across configurations when comparing them, and report paired, interleaved
  differences with intervals.

### P4 — Research directions (each needs its own pre-declared test)

| ID | Question | Why it could matter | What would count as success |
|---|---|---|---|
| R1 | Does a simulator prior cut GPU-hours? Use predicted performance (AISimulate, formerly AIConfigurator) as a warm start, then measure | NVIDIA's simulators predict without GPUs; TITAN measures with budgets and provenance — combined, prediction error becomes measurable per configuration | fewer GPU-hours to a configuration within a declared margin of the best capacity, over grouped held-out workloads, versus cold TPE and a zero-history fixed guess |
| R2 | Do censored, multi-fidelity evaluations help? Treat time-outs and out-of-memory as censored observations, stop hopeless configurations early by sequential tests | most budget is spent on configurations that are clearly infeasible | the same final capacity at a declared fraction of the measurement cost |
| R3 | Transfer revisited on GPU | v0.1.0's warm start tied a fixed guess | beat the zero-history fixed guess, not only random search, on held-out workload families |
| R4 | Robust configurations: maximise the worst-case capacity over a workload family | production traffic drifts | higher worst-case capacity on held-out workloads, with intervals |

### P5 — Ecosystem integration

* Export the selected configuration as ready-to-run vLLM / llama.cpp arguments and as an AIPerf
  configuration; keep importing AIPerf per-record exports as today.
* Package the measurement-integrity contract as a wrapper around AIPerf: a server-lifecycle outer
  loop (start, verify, measure, stop, ledger) around AIPerf's `max-goodput-under-slo` search.
* A TensorRT-LLM (`trtllm-serve`) or SGLang backend only after the vLLM study, and only with a
  measured run behind it.

## Out of scope for v0.2.0

Multi-node and disaggregated (prefill/decode) serving, which NVIDIA Dynamo's profiler and planner
and AISimulate address; custom kernels; claims about any GPU that has not been measured.

## Contributing upstream to NVIDIA's open-source inference tooling

Opportunities are listed only where TITAN already has code or evidence behind them. Each starts
as an issue that follows the project's contribution guide; nothing has been filed, and nothing
here implies that any proposal will be accepted.

| Project (licence) | Opportunity | TITAN evidence or code | First step |
|---|---|---|---|
| [AIPerf](https://github.com/ai-dynamo/aiperf) (Apache-2.0) | Per-record export of `--fixed-schedule` runs has no scheduled send time or schedule origin; the summary's `start_time` was a naive local-time string on 0.14.0 (the export-schema page now describes it as UTC) | [`docs/upstream_aiperf_issue_draft.md`](upstream_aiperf_issue_draft.md), fixtures in `tests/fixtures/aiperf_0.14.0` | re-run the reproduction on the latest release; file only if it still reproduces |
| AIPerf | Re-validate the point chosen by the adaptive search on fresh, independent samples; the documentation recommends repeated runs per point but describes no hold-out confirmation | TITAN's confirmation phase (interleaved arms, fresh workload sample, pre-declared verdict) | open a discussion with the protocol and its v0.1.0 outcome, including the failed replication |
| AIPerf | Resume an interrupted adaptive search: `search_history.json` is rewritten after each iteration, but resuming from it is not documented | TITAN's deterministic replay of `(seed, observation history)` into a fresh study | ask whether resume is wanted; offer a design note |
| AIPerf | Per-point uncertainty: the planner models a single homoscedastic noise term, and heteroscedastic modelling is listed as deferred | P3 above (not yet implemented in TITAN) | contribute only after TITAN has a tested implementation |
| AIPerf (documentation) | Name the percentile method: the documentation says scalar percentiles come from an exact NumPy computation (list metrics from a t-digest sketch when the optional extra is installed) but not which interpolation, which matters at small sample sizes | TITAN's AIPerf cross-check: on the same 48 requests, linear interpolation reproduces AIPerf's p50, p95 and p99 TTFT exactly, while nearest-rank values differ (p99 1,542.5 ms versus 1,381.6 ms) ([§ E3](evidence.md)) | a small documentation pull request; a suitable first contribution |
| AIPerf | Server-side settings in the adaptive search: its search dimensions are paths into the client-side benchmark configuration, and no hook to restart or reconfigure the server between trials is documented | TITAN's task-owned server lifecycle (launch, readiness, effective-configuration read-back, stop, crash reconciliation) | build the P5 wrapper first; then propose a hook, with the wrapper as the worked example |
| [AISimulate](https://pypi.org/project/aisimulate/) / [AIConfigurator](https://github.com/ai-dynamo/aiconfigurator) (Apache-2.0) | Predicted-versus-measured validation for supported model/GPU/backend combinations; AIConfigurator is in a maintenance-only transition toward AISimulate | R1 above; requires P2's GPU measurements first | none until TITAN has measured GPU data |

Outside NVIDIA's projects, the most direct opportunity is vLLM's `benchmarks/auto_tune/auto_tune.sh`
(Apache-2.0): each step of its request-rate search decides "P99 end-to-end latency within the limit"
from 100 prompts, where the 99th percentile is set by the two largest of 100 values. A proposal there would
offer failure-censored tails and sample sizes matched to the percentile, with the operating
characteristic as evidence.

Sources (retrieved 2026-12-03): AIPerf
[adaptive-search reference](https://docs.nvidia.com/aiperf/latest/sweeping-adaptive-search/bayesian-optimization),
[export schema](https://docs.nvidia.com/aiperf/latest/reference/json-export-schema)
and [list-metric aggregation](https://docs.nvidia.com/aiperf/latest/reference/list-metric-aggregation);
[AIConfigurator repository](https://github.com/ai-dynamo/aiconfigurator);
[AISimulate on PyPI](https://pypi.org/project/aisimulate/);
[Dynamo profiler overview](https://docs.nvidia.com/dynamo/latest/knowledge-base/modular-components/profiler/overview).
