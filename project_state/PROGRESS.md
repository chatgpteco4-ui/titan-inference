# Progress log

## 2026-12-03 — session 1 (cloud container, unattended)

1. **Inventory** — Ubuntu 24.04, Python 3.13.18, 2 vCPU Xeon @ 2.30 GHz, 8 GiB RAM, ~30 GiB free disk,
   no GPU nodes/`nvidia-smi`. PyPI/HF/GitHub reachable. Nothing was executed outside this container.
   Lane A + CPU measured lane chosen (D01).
2. **Related work** — fetched AIPerf 0.14 BO/goodput/CLI docs, vLLM `bench sweep` docs, Dynamo profiler
   v1.6.2 docs, Optuna 5.1 TPESampler docs (retrieved 2026-12-03). See docs/related_work.md.
3. **External tooling (outside repo)** — llama.cpp shallow clone at commit recorded in
   `/home/claude/titan-external/llama.cpp.commit`, `llama-server` built (CPU, GGML_NATIVE); SmolLM2-135M-Instruct
   Q8_0 GGUF (Apache-2.0) downloaded and sha256-verified; AIPerf 0.14.0 installed in an isolated venv (834 MB).
4. **Core package** — config schema + semantic validation, canonical hashing, workload generation, records,
   metrics, SQLite store with flock/heartbeat/sessions, budgets, process identity, synthetic DES backend,
   replay backend, random/grid/TPE optimizers, study engine (search, retries, confirmation, finalisation,
   fault injection), reporting (MD/HTML/SVG), verify, doctor, CLI.
5. **Defects found by running and fixed**
   - First demo stopped immediately: time-budget launch rule reserved `trial_seconds` per confirmation attempt
     before any observation → D05.
   - Transient synthetic faults replayed identically on retry (fault draw keyed only by repetition seed) →
     fault draw now keyed by `retry_index`.
   - `late_result_rejected` event was rolled back together with the refused commit → logged in its own
     transaction (caught by unit test).
   - TPE sampler seed exceeded numpy's 2^32 range → bounded.
   - Artifacts were written 0600 by mkstemp → 0644.
6. **Verification** — 78 tests pass (60 unit, 18 integration incl. six crash points, SIGKILL, SIGINT, lock
   contention, protocol/source-change refusal, trial timeout + late-result refusal, tamper detection).
   `ruff check` and `ruff format --check` clean. Fresh-venv install (pydantic+PyYAML only) runs the demo,
   `verify` passes, `--set optimizer.kind=tpe` without optuna exits 5 with an actionable message.
   Commit `1b8ab3a`.
7. **Live lane** — native streaming load generator (open/closed loop, CPU affinity, dispatch-lag record),
   llama.cpp launcher (preflight: version, `--help` flags, model SHA-256; effective `parallel`/context/threads
   read back from `/props` and the log), vLLM launcher (GPU check, `serve --help=all` flags), attached-endpoint
   mode (observe only), AIPerf 0.14.0 adapter (`--fixed-schedule` replay of TITAN's schedule, per-record
   export parsing with unit checks, schema-drift refusal), quality reference check. Mock-server and fake-CLI
   tests (lifecycle, SIGKILL orphan reconciliation, GPU refusal). Transfer warm start + grouped
   leave-one-workload-out harness over replayed grids. Commit `2e3fc77`.
8. **G1 (CPU scope)** — `runs/cpu-llamacpp-g1`: 14 live attempts on llama.cpp/SmolLM2-135M, TPE seed 5,
   baseline (1 slot) infeasible, incumbent (8 slots, ubatch 128) feasible; confirmation on a fresh sample:
   incumbent 1.086 req/s feasible vs baseline 0.735 req/s infeasible → `confirmed_baseline_infeasible`;
   `titan verify` 11/11. See docs/evidence.md E2.
9. **Incident (self-inflicted measurement contamination)** — a first G1 run overlapped with a synthetic
   harness run launched by this session (attempts A00006–A00008). The run was stopped, quarantined to
   `runs/excluded/cpu-llamacpp-g1-contaminated/` with `EXCLUDED.md`, and a host-wide measurement lock was
   added (D11) so live attempts can no longer overlap other TITAN work. Clean rerun = item 8.
10. **AIPerf cross-check** — `runs/cpu-aiperf-crosscheck`: AIPerf 0.14.0 replaying the same schedule against the
    selected configuration; TITAN's metrics from AIPerf records match AIPerf's own summary (48/48 good,
    duration 38.21 vs 38.207 s, goodput 1.256 vs 1.256 req/s). Evidence E3.
11. **Defect found in G1: TPE re-proposals** — 5 of 6 adaptive proposals in the 16-point space were recorded
    random fallbacks because TPE kept proposing measured configurations. Fixed by a deterministic
    nearest-unvisited fallback (D12) for later studies; G1 keeps its recorded behaviour. Commit `c8f655e`
    (92 tests pass, ruff clean), docs and CI workflow drafted.
12. **Transfer** — synthetic harness `runs/transfer-synthetic` ran with the pre-D12 TPE (to be rerun).
    Measured CPU transfer study started 09:33:35 UTC: `runs/transfer-cpu` (4 workloads × 16 configurations ×
    2 repetitions, then 5 methods × 4 holdouts × 20 seeds replayed). No other CPU-heavy work while it runs.
13. **Self-found documentation defect (High if published): "default" over-claim.** The new README and
    technical report called the G1 baseline (1 slot, ubatch 512) "the default". Checked against the built
    engine: at llama.cpp `32da68d`, `--parallel` defaults to `-1` (auto) and `tools/server/server.cpp`
    resolves it to 4 slots with a unified KV cache — a mode TITAN never measured. Fixed the wording in
    README, technical report, evidence and learning guide (commits 9205193, f51443b); the study configs had
    always labelled it `single-slot-default-ubatch`. Lesson recorded: never call a configuration "default"
    without reading the engine's own help/source.
14. **Early grid observation (not yet analysed):** chat-short saturates (12/16 configurations feasible, all
    within 1.24–1.26 req/s); rag-long is selective (only 4-slot configurations with ubatch ≥ 128 feasible so
    far; ubatch 32 clearly slows long-prompt prefill). Full analysis follows D14.
15. **Measured transfer study finished** (10:41 UTC): 128/128 grid attempts succeeded; 400 campaigns.
    Pre-declared reading (D14): warm starts 1.00 attempts vs random 2.10 / TPE 2.20; random-source warm
    starts equally good (similarity not supported); OOD guard harmful; TPE mostly fallback. Evidence E4.
16. **Independent cold review** (AI agent instance, snapshot 5ac169e): 0 Critical, 2 High, 15 Medium, 7 Low.
    All High and most Medium fixed with regression tests (commit b32d261 and follow-ups); dispositions in
    project_state/REVIEW.md. 112 tests pass (CPython 3.13 and 3.10); all evidence studies re-verified
    with the fixed code; evidence reports regenerated (report schema 2).
17. **Synthetic harness rerun** with the reviewed code (E5, SIMULATED) and **live confirmation of transfer
    selections** on fresh samples (D16 pre-declared; E6): confirmed on 3 of 4 workloads; rag-long's fresh
    sample arrived 22 % faster and no tested configuration met the SLOs.
18. **Packaging:** wheel + sdist built with uv; README quickstart re-run in a fresh venv from `git archive`
    of the final commit; hashed locks for CPython 3.13 / x86_64 Linux in requirements/.
19. **Final release audit** (2026-12-03, after the owner's request for an audit and release preparation):
    distribution renamed `titan-inference`; independent standard-library recomputation extended to
    re-score all 400 transfer campaigns (0.0 difference); `titan verify` on all 668 saved studies;
    security scans (bandit, detect-secrets, pip-audit, history scan); fifteen corrections incl. one
    metric edge case and a clear-text-credential guard; seven release documents in `docs/release/`;
    local squashed branch `release/v0.1.0` prepared. Nothing published.
20. **Publication round** (2026-12-03, after the owner's ten evidence questions and publication
    authorisation): mypy clean + CI type-check job; actions SHA-pinned; preparation server registered
    for crash recovery; a second cold review of the release candidate (docs/release/COLD_REVIEW.md:
    2 High, 4 Medium, 13 Low, no Critical); pre-declared G1 replication (D17) — **not replicated**,
    2 of 4 fresh samples; fixes for SIGTERM/SIGHUP, URI encoding, the two-token credential form,
    vacuous verify PASS, unknown feasibility in TPE, lock order on resume, the recompute script's SLO
    source, plus a hand-oracle test of the campaign scorer (145 tests); re-verification then exposed
    that on CPython 3.10–3.12 Ctrl-C never waited for the server to stop (an interrupted Thread.join
    marks the thread stopped) — fixed by waiting on an event; README and release documents
    reframed (feasibility search; no zero-history control; pseudo-replication; weak baseline); D14
    erratum. Published from a squashed history.

21. **Release** (2026-12-03, 16:24 UTC): tag `v0.1.0` on `48be9ef` and a GitHub pre-release with six
    assets, created in the owner's signed-in web session with the owner's authorisation (the build
    session's git proxy refuses tag pushes); assets re-checked from anonymous downloads
    (docs/release/GITHUB_RELEASE_CHECKLIST.md § 6); repository topics and social preview image set;
    pinned on the owner's profile. CI still has not run on GitHub.
22. **Post-release review and fixes** (2026-12-03): v0.1.0 made the full (latest) release after a
    blocker check; a cold review by a separate agent from a GPU-inference engineer's perspective
    (docs/release/PRINCIPAL_ENGINEER_REVIEW.md) demonstrated two process-cleanup defects (fixed, with
    tests) and methodological weaknesses (documented; docs/ROADMAP.md). `main` is 0.2.0.dev0 and
    verifies all 677 published studies. CI still blocked by the hosting account.
23. **Final verification** (2026-12-03, ~20:00 UTC): the full suite re-run from `git archive` of the
    pushed commit on CPython 3.10–3.13 found a test race (a poll that lands after the database file
    exists but before its schema does raised `no such table`; once, on 3.10); the four polling
    loops now go through one helper that treats that window and a held lock as "not yet". The new
    M-1 regression test was also run against the v0.1.0 code, where it fails as the defect predicts
    ("server outlived TITAN (20.1 s after SIGTERM)").
