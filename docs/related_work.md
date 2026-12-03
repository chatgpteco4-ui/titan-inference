# Related work and honest differentiation

All sources were retrieved on **2026-12-03** from official documentation. Where a page
documents a newer release than one installed here, that is stated. A link is not evidence that
any experiment on that page was reproduced; nothing here claims endorsement of TITAN.

## Matrix

| Tool / method | Feature relevant to TITAN | Source (retrieved 2026-12-03) | Version | What TITAN reuses | What TITAN adds (engineering) | Still a hypothesis |
|---|---|---|---|---|---|---|
| **NVIDIA AIPerf** — adaptive search | `aiperf profile --search-*`: Optuna-backed planner (`bayesian` uses BoTorch when installed, TPE otherwise); SLA filters (`--ttft-sla-ms`, `--search-sla`); goodput objective via the `max-goodput-under-slo` recipe; `search_history.json` rewritten each iteration | [Bayesian optimization](https://docs.nvidia.com/aiperf/latest/sweeping-adaptive-search/bayesian-optimization) | page labelled 0.14.0 | nothing from the planner | AIPerf's documented search space is **client-side load** (concurrency, request rate, load shape); the page does not describe searching **server** settings, warm starts, transfer across workloads, or resuming an interrupted search. TITAN searches server settings with a task-owned server per attempt, durable attempt-level state, budget accounting that survives crashes, and a workload-transfer warm start | whether TITAN's server-side search finds better configurations than a well-run AIPerf study was **not tested** |
| **NVIDIA AIPerf** — goodput | `--goodput "metric:threshold ..."`; goodput = completed requests per second meeting SLOs; `good_request_fraction` = good / (requests + errors) | [Goodput tutorial](https://docs.nvidia.com/aiperf/tutorials/metrics-analysis/benchmark-goodput-with-ai-perf) | page labelled 0.13.0 | AIPerf as an optional load generator and measurement tool (`aiperf==0.14.0` extra); its summary goodput is kept verbatim as `aiperf_original` | TITAN-derived goodput has an explicit denominator (first issue → last terminal event, including timeouts) and inclusive per-request bounds; the adapter cross-checks TITAN's qualified count against AIPerf's on real exports (tests/fixtures/aiperf_0.14.0) | — |
| **NVIDIA AIPerf** — CLI | `--custom-dataset-type mooncake_trace --fixed-schedule`, `--export-level records/raw`, `--use-server-token-count`, `--request-timeout-seconds`, `--ui-type none` | [CLI reference](https://docs.nvidia.com/aiperf/reference/command-line-options) and the installed `aiperf profile --help` | 0.14.0 (installed and run here) | fixed-schedule replay of TITAN's exact arrival times and lengths | per-request record mapping with unit checks; schema drift is an error | — |
| **vLLM** `bench sweep` | `vllm bench sweep serve` starts `vllm serve` per `--serve-params` entry (e.g. `max_num_seqs`, `max_num_batched_tokens`), runs `vllm bench serve` for each `--bench-params` entry, Cartesian product, `--num-runs` (default 3), `--resume`, `--dry-run`; `serve_workload` varies request rate/concurrency; no Bayesian or SLA-constrained search described | [Parameter sweeps](https://docs.vllm.ai/en/stable/benchmarking/sweeps/) | "stable" docs (footer 12 Nov 2026); installed version n/a (no GPU here) | the idea of restarting the server per configuration; the vLLM launcher maps the same server flags | budgeted adaptive search instead of a full grid; failure accounting and feasibility rules; confirmation of the selection on a fresh workload sample | **a vLLM grid sweep is the natural native-tool baseline for a GPU study; it was not run** (no GPU) |
| **NVIDIA Dynamo profiler** | finds prefill/decode **tensor-parallel** sizes under `sla.ttft`/`sla.itl`; online (AIPerf, ~2–4 h on GPUs) or offline (AI Configurator estimates, default); dense-model support for SGLang/TRT-LLM/vLLM | [Profiler overview](https://docs.nvidia.com/dynamo/latest/knowledge-base/modular-components/profiler/overview) | page labelled 1.6.2 | nothing | different problem: TITAN tunes scheduler settings of one fixed deployment; Dynamo chooses parallelism for disaggregated deployments | — |
| **Optuna TPESampler** | `seed`, `n_startup_trials`, `multivariate`, `group` (experimental); `constraints_func` deprecated in 5.0 in favour of per-trial constraints (feasible iff all ≤ 0); failed trials ignored by samplers | [TPESampler reference](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html) and the installed source | 5.1.0 (installed) | the TPE sampler itself | replay of the observation log into a fresh study at every step (exact resumption); explicit feedback mapping for failures; duplicate handling with a recorded fallback | — |

## The objective: fixed-load goodput versus capacity goodput (added in the publication round)

The serving literature that coined "goodput" for configuration selection means a **capacity**:
[DistServe](https://arxiv.org/abs/2401.09670) (retrieved 2026-12-03) defines it as the maximum
request rate that can be served while meeting the SLO-attainment goal, and AIPerf's
`max-goodput-under-slo` recipe searches the concurrency that maximises goodput at a required
attainment fraction. TITAN's objective is different: qualified requests per second **at one
declared offered load**. At a fixed load every configuration that keeps up is capped near the
offered rate, so TITAN's objective separates configurations that keep up from those that do not,
but cannot rank those that do (evidence § E2: the four feasible G1 configurations lie within 1.6 %
under a 1.301 req/s ceiling). A capacity objective would rank them and is the most important
methodological extension; it is not implemented in v0.1.0. In a 16-configuration space an
exhaustive grid also costs about as much as TITAN's search (16 single-run attempts against G1's
14), so the search machinery is aimed at spaces too large to enumerate, which have not been tested.

## What TITAN is — and is not

* **Is:** a thin, auditable orchestrator for *budgeted server-configuration search*: it owns
  the server lifecycle, records every attempt with provenance, accounts for budgets across
  crashes, separates simulated/measured/replayed/predicted values, confirms the selection on a
  fresh workload sample, and evaluates a transparent *workload-transfer warm start* under a
  grouped-holdout protocol.
* **Is not:** a new load generator (it reuses AIPerf, or a small stdlib client), a new
  optimiser (it reuses Optuna TPE), a serving engine (it drives llama.cpp / vLLM), or a
  parallelism planner (Dynamo's profiler does that).

## Reuse vs. extension decision (D02)

AIPerf's planner could not express the experiment: its search variables are paths into the
*benchmark* configuration, and it leaves server management to the user. Extending it would have
meant adding server lifecycle, state recovery and transfer inside another project's plugin
surface. A thin independent orchestrator that **calls AIPerf as its measurement tool** keeps
TITAN's own contribution (state, accounting, transfer, evidence) clearly separated from reused
tools, and the AIPerf adapter keeps the door open to contributing a focused improvement upstream
(see docs/portfolio.md § Upstream opportunity).

## Not consulted

The Claude Cowork help pages (S01–S02) were not needed: the execution environment was observed
directly (`titan doctor`, PROGRESS.md §1). BoTorch (S09), NVML (S10) and the PyTorch benchmarking
guide (S11) inform the GPU runbook but were not exercised here (no GPU).
