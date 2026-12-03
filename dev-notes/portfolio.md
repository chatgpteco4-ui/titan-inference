# Portfolio drafts (local drafts — nothing has been posted or sent)

Use only what the evidence supports. Every number below links to docs/evidence.md.

## GitHub repository description (≤ 350 characters)

> Auditable, budget-aware search over LLM inference-server settings: crash-safe study state,
> failure-censored goodput metrics, independent confirmation, and a leakage-checked
> workload-transfer study. Measured on CPU with llama.cpp; GPU (vLLM) path implemented,
> not yet validated.

## Suggested topics

`llm-inference` `inference-optimization` `goodput` `benchmarking` `bayesian-optimization`
`optuna` `llama-cpp` `vllm` `aiperf` `reproducibility` `transfer-learning` `mlops`

## Two-minute demonstration script

1. *(15 s)* "Serving settings like slot count and batch size trade latency for throughput. Tuning
   them costs real hardware time. TITAN — which I specified and had built by an AI coding agent —
   tunes under an explicit budget and shows exactly where every number came from."
2. *(25 s)* `titan doctor` then `titan demo --output runs/demo`: point at the SIMULATED banner,
   the failures (a deterministic start-up failure region, transient faults that are retried),
   and the confirmation verdict.
3. *(25 s)* Kill a run mid-attempt (Ctrl-C), `titan resume --run ...`, then `titan verify`:
   budgets were not reset, the interrupted attempt is labelled interrupted, and verify recomputes
   every metric from raw records.
4. *(35 s)* Open the measured llama.cpp CPU report: baseline infeasible, the selected
   configuration, its confirmation on a fresh workload sample, the effective settings read back
   from the server, and the quality check — then the pre-declared replication (evidence § E7):
   the verdict held on only 2 of 4 fresh samples, because feasibility followed each sample's
   realised arrival rate.
5. *(20 s)* The transfer chart: warm starts reached 95 % of the best feasible goodput in one
   attempt on every held-out workload (random search ≈ 2, ≈ 4 on rag-long) — and the honest
   twist: a warm start from a *random* other workload did just as well, and so would a fixed
   "largest setting" guess with no history at all, so the study shows a shared good region,
   not that history helped.

## Profile / CV summary (adjust to what you personally did)

State AI assistance plainly; claim review or authorship of parts only once you have actually
reviewed or written them yourself.

> **TITAN — budget-constrained inference configuration search (Python).** Directed an AI coding
> agent, from my engineering brief, to build a workbench that tunes LLM server settings
> under explicit attempt/time budgets, with failure-censored goodput metrics, crash-safe SQLite
> state and deterministic resume, independent confirmation of selections, and llama.cpp, vLLM
> and AIPerf integrations (151 tests on the main branch, including process-kill and signal recovery). Its evidence
> discipline reported its own negative results: on a 2-vCPU CPU setup the selected configuration
> met latency SLOs where a single-slot baseline did not, but a pre-declared replication on fresh
> samples held on only 2 of 4; a leave-one-workload-out transfer study (128 measured attempts)
> matched warm starts with a zero-history guess, so history was not shown to help. GPU path
> implemented but not yet validated on hardware.

## The most important engineering trade-off (short explanation)

**Accounting honesty vs. convenience.** The easy design measures a few configurations, keeps
the best number, and restarts from scratch after a crash. TITAN instead charges an attempt the
moment it is committed to launch, records interrupted attempts as interrupted, makes failed
requests count as infinitely slow in tail constraints, and re-measures the winner on fresh data.
This makes results look worse in the short term — and makes them believable.

## Realistic next steps

1. Run the GPU runbook on one authorised GPU with vLLM; compare against `vllm bench sweep` on the
   same grid before claiming anything relative to it.
2. Repeat the transfer study with more workloads (≥ 8) and a second model at fixed hardware.
3. Add a second device only with a held-out-device protocol (cross-hardware transfer).
4. Instrument energy with NVML on that GPU (separate experiment, labelled as such).

## Upstream opportunity (draft, not submitted)

AIPerf's adaptive search documents client-side search variables only and no resume of an
interrupted search. A focused, evidence-backed proposal would be a small issue describing
(a) how TITAN reconstructs AIPerf's fixed-schedule origin from `credit_issued_ns` because the
per-request export does not include the schedule start, and (b) a request to export that origin
explicitly. Reproduction: the fixtures in `tests/fixtures/aiperf_0.14.0` and
`ap.parse_records`. Check AIPerf's contribution guidelines and existing issues first; do not
open it unless the problem still reproduces on the latest release.
