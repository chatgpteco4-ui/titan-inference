# Changelog

## Unreleased (main, version 0.2.0.dev0)

After the v0.1.0 release, a cold technical review by a separate AI agent instance, written from a
GPU-inference engineer's perspective ([review and dispositions](docs/release/PRINCIPAL_ENGINEER_REVIEW.md)).
The `v0.1.0` tag, its commit and its release assets are unchanged.

- **Fixed — an interrupted session could leave its server running.** Cancellation joined in-flight
  request threads (up to the request timeout + 30 s) before stopping the server, while the
  interrupted main thread waited only 20 s; with slow requests one SIGTERM left the server running
  until the next `resume`. Cancellation now abandons in-flight requests, stops the server first,
  and the main thread waits long enough to cover a full stop. Regression test with requests that
  stay in flight for minutes.
- **Fixed — worker processes could outlive their server.** Stopping a server waited only for the
  process-group leader; a worker that ignored SIGTERM (as a multi-process engine's worker can)
  survived. The whole group is now stopped (SIGKILL for survivors, recorded as
  `group_members_killed`), the leader is not reaped until the group is gone, worker processes are
  registered by `(pid, start_ticks)` at readiness so that `resume` can stop them after a crash, and
  a recorded worker is signalled directly, including the final SIGKILL.
- **Fixed — vLLM read-back against current vLLM logs.** vLLM now logs `max_num_seqs` only in its
  `non-default args: {...}` line; TITAN parses it (checked against vLLM's source, not a GPU run),
  records where each value came from (`observed_from`), and the test double prints the current
  format instead of an invented one.
- **Fixed — provenance:** `TITAN_SKIP_GPU_CHECK` (which let a run without a verified GPU be labelled
  `measured_local_gpu`) is refused outside the test suite, and the GPU check performed is recorded.
- **Fixed — CPU affinity** is applied to the started server's threads instead of in a `preexec_fn`,
  which can deadlock while TITAN runs threads.
- **Fixed — `verify` across versions:** the report-consistency check compared the version of TITAN
  that wrote a report, so any version bump would have failed every older study; that field is now
  treated as metadata. `main` is versioned `0.2.0.dev0` (single source: `titan_inference.__version__`)
  and verifies all 677 published v0.1.0 studies with 0 failures.
- **Tests:** signal tests wait for a running attempt instead of a fixed sleep; CI asserts the
  session's `end_reason` after an interrupt, and pushes run CI only on `main`. Four integration
  tests that poll the study database while TITAN is still creating it now treat `no such table` and
  `database is locked` as "not yet" (a poll in that window failed once on CPython 3.10 during the
  final verification).
- **Docs:** status stated as an early-stage research prototype with a non-affiliation note; CI marked
  blocked, not passed; operating characteristics of the feasibility rules; realised-rate quantiles
  for the replication samples; prior art that the first version omitted (vLLM `auto_tune.sh`, Triton
  Model Analyzer, SCOOT, AIPerf's SLA planners) and an honest novelty statement; limitations found
  by the review; a roadmap toward v0.2.0 with an upstream-contribution plan; private vulnerability
  reporting enabled; portfolio and interview notes moved to `dev-notes/`; packaging metadata (URLs,
  classifiers, `mypy` in `dev`).

## 0.1.0 — 2026-12-03 (first public release; alpha research software)

### Publication round (2026-12-03)

A second cold review of the release candidate and a pre-declared replication, before publishing.

- **Replication (DECISIONS D17): the G1 verdict did not replicate** — 8 × 128 feasible and 1 × 512
  infeasible on 2 of 4 fresh samples (the rule required 3); feasibility followed each 48-request
  sample's realised arrival rate (0.65–1.56 req/s for a nominal 1.0). Reported in the README and
  evidence § E7; `independent_recompute.py` reproduces all eight studies.
- **Reframed claims:** at a fixed offered load the objective cannot rank feasible configurations
  (the search is a feasibility search); the transfer study had no zero-history control, and a fixed
  8 × 512 guess ties the warm start, so history is not shown to help; its 20 seeds repeat one
  proposal per target. Erratum on D14's timing.
- **Fixed:** SIGTERM and SIGHUP now take the checkpointed Ctrl-C path, stopping the owned server
  (previously it kept running until the next `resume`); on CPython 3.10–3.12 even Ctrl-C did not
  wait for the backend to stop its server, because a `Thread.join` interrupted by a signal marks the
  still-running thread as stopped there — TITAN now waits on an event (found when the new SIGTERM
  test failed on the 3.10 and 3.11 matrix runs and passed on 3.13); the literal-credential guard rejects the
  two-token form `--api-key VALUE`; read-only study paths containing `#`, `?` or `%` are
  percent-encoded (previously `verify` could open another file); `verify` warns instead of passing
  when request records were discarded; unknown-feasibility trials are no longer replayed to TPE as
  feasible; `resume` locks before writing and reports are written under the lock; the recompute
  script reads SLOs from the recorded studies.
- **Tests (145):** signal handling (synthetic and live-mock), the credential forms, URI characters,
  discarded-record warnings, the lock order, TPE's feasibility mapping, and a hand-oracle test of
  the transfer campaign scorer.
- **CI:** a mypy 2.4.1 type-check job (the package is clean in default mode); actions pinned by
  commit SHA. GitHub did not start the workflow's jobs at publication (a platform-side restriction
  on the hosting account), so CI has not yet run on GitHub; every step passed locally.
- **Documentation:** quickstart writes to `runs/my-demo`; CPU-lane prerequisites; the runbook no
  longer advises calibrating the load until the baseline fails; corrected "fixed afterwards", the
  AIPerf agreement wording, "six points" and "1 request/s"; the cold review is kept in
  `docs/release/COLD_REVIEW.md`.

### Release audit (2026-12-03)

Final engineering, security and documentation audit; reports in `docs/release/`.

- **Renamed** the distribution to `titan-inference` (import package `titan_inference`); the
  command is available as `titan` and as the unambiguous alias `titan-inference`.
- **Fixed:** a cohort's measurement window could end before its last issue when that request was
  cancelled without a terminal time (regression test added; all saved studies still verify).
- **Fixed:** `titan demo` failed outside a source checkout (demo configuration now packaged).
- **Security:** runtime invariants raise explicit errors instead of `assert`; the API key is
  excluded from `repr`; an API key can no longer be sent in clear text to a non-loopback
  `http://` endpoint; the model download is hash-checked before it takes its final name.
- **Tests (128):** host-lock semantics, the PID-reuse guard and the clear-text-credential rule are
  now tested; each test gets its own host lock and the SIGKILL test always cleans up, after an
  intermittent double failure seen once during the audit.
- **Verification:** `scripts/independent_recompute.py` (standard library only) reproduces the
  headline values and re-scores all 400 replayed transfer campaigns from raw request records.
- **CI:** lint pinned to ruff 0.17.6; Node-24 action majors; out-of-checkout quickstart with
  interrupt/resume; build, `twine check` and wheel-content checks; Dependabot configuration.
  (GitHub did not start the CI jobs at publication; see known limitations P-2.)
- **Documentation:** corrected one overstated and one understated claim, completed the list of
  confirmation verdicts, updated stale test counts, made authorship statements truthful, added
  SECURITY.md, a Code of Conduct and issue/PR templates.

### Initial build

First working release prepared in one unattended build session.

- Typed, versioned study configuration with semantic validation, overrides and protocol hashing.
- Metric contract: finite-cohort full-drain goodput, inclusive SLOs, nearest-rank quantiles,
  failure-censored pooled tails, time-weighted candidate aggregation.
- Durable study engine: SQLite + immutable artifacts, single-writer lock, heartbeat sessions,
  consumed-at-launch budgets, deterministic resume, retries for transient failures only,
  independent confirmation with interleaved arms, fault injection for crash tests.
- Backends: synthetic discrete-event simulator, historical replay, task-owned llama.cpp
  (executed on CPU), task-owned vLLM (fake-CLI tested only), attached endpoint (observation only).
- Load generators: native stdlib streaming client; AIPerf 0.14.0 adapter (real-run fixtures).
- Optimisers: seeded random, grid, Optuna TPE (history replay), nearest-workload warm start.
- Grouped-holdout transfer harness over replayed grids with censored tuning-cost metrics.
- Reports (Markdown, self-contained HTML/SVG), `verify`, `doctor`, CI workflow (not yet run on
  GitHub).
- Host-wide measurement lock and load-average records after a self-inflicted measurement
  contamination (DECISIONS D11); TPE nearest-unvisited fallback for small discrete spaces (D12).
- Evidence: measured llama.cpp CPU study with independent confirmation, AIPerf cross-check,
  measured CPU transfer study (docs/evidence.md); learning guide with interview answers;
  AIPerf upstream issue draft (not submitted).
- Independent cold review (AI agent instance) of snapshot `5ac169e`: 2 High and 15 Medium findings.
  Fixed: unsent requests can no longer leave a candidate feasible; failed confirmation arms get
  named verdicts (`not_confirmed`, `confirmed_baseline_failed`); `verify` re-derives eligibility and
  the verdict; idempotent confirmation planning; fatal (pre-budget) quality-reference failure;
  preflight re-checked on resume; report schema 2 with per-attempt evidence; transfer reference
  tables follow the engine's repetition rule, exclude targets without a feasible configuration from
  means and report proposer shares; `optuna>=5`. Remaining items are listed in docs/limitations.md
  and project_state/REVIEW.md.
- Live confirmation of transfer selections on fresh samples (pre-declared D16; 3 of 4 workloads confirmed),
  hashed dependency locks (requirements/), Python 3.10 test run.
