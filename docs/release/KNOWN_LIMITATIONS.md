# Known limitations — release register for titan-inference v0.1.0

This register lists what a user, reviewer or interviewer must know before relying on TITAN. It
complements the narrative [docs/limitations.md](../limitations.md) and the open issues in the
[engineering audit](FINAL_ENGINEERING_AUDIT.md) § 6. Severity describes the effect on a reader who
ignores the limitation: **High** — a wrong conclusion is likely; **Medium** — a wrong conclusion
is possible in some uses; **Low** — inconvenience or an edge case.

> **After the release (2026-12-03).** A cold review of v0.1.0 from a GPU-inference engineer's
> perspective ([review and dispositions](PRINCIPAL_ENGINEER_REVIEW.md)) added limitations that are
> listed at the end of [docs/limitations.md](../limitations.md); two process-cleanup defects it
> demonstrated are fixed on `main` (CHANGELOG, *Unreleased*), not in the v0.1.0 assets. Three rows
> below describe v0.1.0 and differ on `main`: **S-4** — the vLLM read-back also parses the
> `non-default args` line that current vLLM writes and records each value's source; **S-6** — an
> interrupt abandons in-flight requests and stops the server first, and the main thread waits up to
> 40 s for a full stop (a server killed between spawn and registration is still never recorded);
> **S-13** — CPU affinity is applied to the started server's threads, not in a `preexec_fn`.

## A. Evidence and claims

| ID | Limitation | Consequence | Severity | What to do |
|---|---|---|---|---|
| E-1 | **No GPU result exists.** No GPU was available; the repository contains no CUDA code; the vLLM launcher ran only against a fake CLI. | Nothing here says how TITAN or any configuration behaves on a GPU. | High | Run [docs/gpu_runbook.md](../gpu_runbook.md) before any GPU statement. |
| E-2 | All live measurements come from **one 2-vCPU cloud VM, one 135M model (Q8_0), one llama.cpp build**. | Selected configurations and effect sizes do not transfer to other hardware, models or engines. | High | Treat the numbers as a demonstration of the method on this setup. |
| E-3 | **No native-tool baseline** (AIPerf adaptive search, `vllm bench sweep`). | No claim that TITAN finds better configurations than existing tools can be made. | High | Run the baseline on the same grid and metric definitions first. |
| E-4 | **Transfer study is a pilot with no zero-history control**: four synthetic-prompt workloads, replayed over one measured sample each; random-source warm starts matched nearest-workload ones, and a fixed first guess (8 × 512, no history) also reaches the target at attempt 1 everywhere (computed post hoc). The 20 seeds repeat one deterministic warm-start proposal per target; gen-long and mixed have identical target sets. | Neither "history helps" nor "similar workloads help" is supported; the result shows a workload-invariant good region in this space. | High | Cite it as preliminary and negative on its research question, as the README does. |
| E-5 | **Small cohorts** (18–48 requests). A fresh sample of rag-long arrived 22 % faster and flipped every tested configuration to infeasible; G1's four replication samples arrived at 0.65–1.56 req/s for a nominal 1.0. | Feasibility verdicts are sample-dependent near the SLO boundary. | High | Use longer cohorts or rate-controlled arrivals for decisions. |
| E-6 | **Overloaded configurations vary up to 2.7× between runs** (feasible ones within 6 %). | Single-run comparisons between infeasible configurations are noise. | Medium | Compare feasibility verdicts and repeated measurements only. |
| E-7 | **Confirmation is descriptive** (two runs per arm); no significance test; the 2 % default parity tolerance is below the measured run-to-run variation (5–15 %); arms run ABAB, not counterbalanced. | `confirmed_improvement` / `confirmed_regression` are observations, not statistical claims. | Medium | Increase `confirmation_attempts_reserved` and the tolerance; read the labels as "observed". |
| E-8 | **TPE was mostly a fallback** in the 16-configuration spaces (5 of 6 adaptive G1 proposals; 79 % in the transfer campaigns). | The results say nothing about TPE's value in larger spaces. | Medium | Use larger or continuous spaces before judging TPE. |
| E-9 | **Quality check is a smoke test** (4 greedy prompts, exact prefix agreement with a single-slot reference). | Subtle output degradation would not be detected. | Medium | Add a task-level evaluation for any setting that could change outputs. |
| E-10 | **No energy, memory or kernel measurements.** | No efficiency claims of any kind. | Medium | Requires NVML on a GPU host. |
| E-11 | The transfer reference is the **best feasible value in the measured grid**, not a global optimum. | "95 % of the reference" is relative to 16 measured configurations. | Low | Stated in every transfer table. |
| E-12 | **The objective cannot rank feasible configurations at a fixed offered load**: goodput is capped near the offered rate (G1: 1.301 req/s for any server; feasible configurations within 1.6 % of each other). | The "selected" configuration among feasible ones is close to arbitrary; the transfer target "95 % of best" is nearly "feasible". | High | Read results as feasibility findings; a capacity objective is future work. |
| E-13 | **The G1 verdict did not replicate** under the pre-declared D17 rule (2 of 4 fresh samples). | "The single-slot baseline cannot meet the SLOs at this load" is true of G1's samples only. | High | Cite D17's table with the G1 result, as the README does. |
| E-14 | **Weak baseline and unrecorded operating point**: a single-slot baseline, not llama.cpp's default (four slots, unified KV cache); how 1.0 req/s was chosen is not recorded. | A baseline-infeasible verdict says little about tuning versus the engine's default. | Medium | Use the engine default as baseline and fix the load by a declared rule (runbook § 1). |

## B. Software

| ID | Limitation | Consequence | Severity | What to do |
|---|---|---|---|---|
| S-1 | **Linux only** is tested (CPython 3.10–3.13). Windows code paths exist but are untested; macOS untested. | Failures possible elsewhere. | Medium | Use Linux or WSL2. |
| S-2 | Study directories need a **local POSIX filesystem** (`flock`, `fsync`, atomic rename). | Synced folders (OneDrive, Dropbox) or network filesystems can corrupt the single-writer guarantees. | Medium | Keep `runs/` on a local disk. |
| S-3 | llama.cpp **batch sizes are applied but not read back** (logged only at `-lv 4`); llama.cpp clamps `n_ubatch` to `n_batch` and `n_batch` to the context. The shipped spaces never trigger the clamp; a custom space could, undetected. | A custom space could measure a different configuration from the one recorded. | Medium | Keep `ubatch ≤ batch ≤ context` in custom spaces. |
| S-4 | The vLLM read-back parses `max_num_seqs=` / `max_num_batched_tokens=` from logs; other vLLM versions may print differently (then listed as unverifiable, never assumed). | Weaker verification on unknown versions. | Low | Check the attempt evidence table in the report. |
| S-5 | **Single host, single writer, CLI only**; no service mode, no multi-tenant scheduling. | Not suitable as shared infrastructure. | Medium | Run one study per host; the host lock enforces this for live attempts. |
| S-6 | On SIGINT, SIGTERM or SIGHUP TITAN stops its server and waits up to 20 s for the backend thread; after SIGKILL or an OOM kill the server keeps running until `titan resume` reconciles it by `(pid, start_ticks)` (preparation servers included since the release audit). A server killed between spawn and registration is never recorded. | A hard kill leaves one task-owned server running until the next resume. | Low | Give supervisors ≥ 30 s grace; run `titan resume` after a hard kill. |
| S-7 | Replay supports **exact configurations only**; no prediction or interpolation. | Replayed campaigns cannot explore configurations outside the measured grid. | Low | By design: unmeasured configurations fail explicitly. |
| S-8 | Conditional search-space parameters support **one level** of dependence; no multi-objective (Pareto) search; no BoTorch/GP surrogate; no cross-hardware transfer. | Feature scope of v0.1. | Low | Planned extensions, not promises. |
| S-9 | **No automatic contamination rule**; load averages and client lag are recorded, judged by people. | A noisy neighbour can affect a measurement unnoticed. | Medium | Inspect the attempt evidence; keep the host otherwise idle. |
| S-10 | **Type checking is default-mode only** (mypy 2.4.1 in CI, clean); not `--strict`. mypy 2.3.x stops on NumPy's stubs (reached through Optuna) before checking TITAN. | Strict downstream checkers may still report issues. | Low | Use the CI pin. |
| S-11 | **Hashed locks only for CPython 3.13 / x86_64 Linux**; CI installs version ranges. | A future dependency release could change behaviour on other versions. | Low | Pin with the provided locks where possible. |
| S-12 | Run directories record the **host name and absolute paths** (sessions table, logs, commands), and the measured-run configs contain the build container's absolute paths (`/home/claude/titan-external/...`). | Publishing your own run directories can reveal machine details; the shipped configs need path edits before use. | Low | Review run directories before sharing; override `backend.server_binary` and `backend.model_path`. |
| S-13 | Servers are spawned with a **`preexec_fn`** (CPU pinning) from a worker thread, which CPython documents as deadlock-prone in multi-threaded programs. Not observed. | A rare hang at server start. | Low | Planned: pin after spawn or through `taskset`. |
| S-14 | **Unverified concerns** from the release-candidate cold review: one SQLite connection shared across threads with reads outside the transaction lock; two concurrent `create`s into one empty directory; a race on the free loopback port; a late worker thread holding the host lock after a trial timeout; issued requests whose thread outlives its timeout recorded as `not_issued`; no boot identity in `(pid, start_ticks)`. | None observed; each is a code-reading suspicion. | Low | See [COLD_REVIEW.md](COLD_REVIEW.md); fixes welcome. |

## C. Process and provenance

| ID | Limitation | Consequence | Severity | What to do |
|---|---|---|---|---|
| P-1 | **No human code review**; the code, measurements and documents were produced by an AI coding agent, with two cold reviews by separate AI agent instances (the second found High-severity methodological issues the first and the self-audit had missed). | Defects a human expert would catch may remain. | Medium | Review before depending on it; see the audit's open issues. |
| P-2 | **CI has not run on GitHub's runners.** At publication GitHub did not start any job of the workflow (a platform-side restriction on the hosting account, not a test failure: no step executed), so the repository's first runs show as failed. Every CI step was run locally on the published code (engineering audit § 10.3). | Runner-specific differences are untested; the red status on the first runs says nothing about the code. | Low | Re-run the workflow once GitHub starts jobs for the repository; add no CI badge before a green run. |
| P-3 | The analysis rules were pre-declared in the repository (DECISIONS D14, D16, D17), not in an external registry; D14 was written after the first of four grids had finished (erratum in D14). | The public history is one squashed commit, so the order of pre-declaration and measurement rests on the timestamps written in DECISIONS and recorded in the study databases. | Medium | Use an external, timestamped registry for future experiments. |
