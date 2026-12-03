# Acceptance ledger (final for v0.1.0, 2026-12-03)

Statuses: not_started · in_progress · implemented_not_executed · verified · failed_verification ·
blocked_by_environment · deferred_by_priority. Paths are relative to the repository root; `runs/…`
directories are not in git and ship in the evidence archive (docs/evidence.md lists every one).

| ID | Criterion | Status | Evidence | Note |
|---|---|---|---|---|
| A01 | Workspace and execution topology identified | verified | PROGRESS §1, `titan doctor --json` | cloud container, 2 vCPU, no GPU |
| A02 | Existing-tool overlap documented | verified | docs/related_work.md (retrieved 2026-12-03) | — |
| A03 | Core package installs in the stated environment | verified | fresh venv from `git archive` of the final commit: only pydantic + PyYAML (+ their deps); 145 tests pass on CPython 3.10–3.13 (publication round, see docs/release/FINAL_ENGINEERING_AUDIT.md § 10.3) | Linux only |
| A04 | Typed configuration rejects invalid studies | verified | tests/unit/test_config.py | — |
| A05 | Synthetic demo executes real orchestration | verified | `runs/demo` (regenerated), SIMULATED banner | — |
| A06 | Goodput and failure denominators correct | verified | tests/unit/test_metrics.py (hand oracle; unsent requests block feasibility) | review H-1 fixed |
| A07 | Search respects legal candidates and budgets | verified | optimizer tests; verify `budget_ledger` on every study | — |
| A08 | No infeasible or ineligible incumbent | verified | verify re-derives eligibility both ways + selection + confirmation verdict | review M-11 fixed |
| A09 | Interruption and resume preserve state | verified | tests/integration/test_resume.py (7 crash points, SIGKILL, SIGINT, lock); resume re-checks preflight | review M-9/M-10 fixed |
| A10 | Report reconstructs saved artifacts | verified | `titan report` + verify `report_consistency` (schema 2, per-attempt evidence) | review M-7 fixed |
| A11 | Backend adapter handles supported schemas | verified | llama.cpp live (E2, E4, E6); AIPerf 0.14.0 live (E3) + real-output fixtures; vLLM fake-CLI tests | vLLM not executed (no GPU) |
| A12 | Optional capabilities fail transparently | verified | missing Optuna → exit 5; Optuna < 5 → exit 5; GPU absent → vLLM refuses; quality reference failure → exit 5 before budget | — |
| A13 | Fresh quickstart is reproducible | verified | README quickstart run literally in a fresh venv on the final commit (demo 0.96 s, verify 11/11; interrupt → exit 130 → resume → verify 11/11) | — |
| A14 | Documentation matches implementation | verified | two independent cold reviews (code-to-doc) + post-fix documentation passes; the second found overclaims, since corrected | no human pass |
| A15 | Source package excludes private/generated clutter | verified | source archive from `git archive` (file list inspected); evidence archive inspected (no weights, no venvs, no credentials) | absolute container paths remain in the measured-run configs and run logs (documented) |
| A16 | Final state and next action are durable | verified | project_state/* final checkpoint, RESUME.md | — |
| G01 | A physical inference experiment actually ran | verified (CPU scope) | E2 (14 attempts), E4 grids (128), E6 (12); llama.cpp on CPU | no GPU experiment |
| G02 | Selected result independently confirmed | verified (CPU scope) | E2 confirmation (`confirmed_baseline_infeasible`); E6 live confirmation of transfer selections (3 of 4) | n = 2 per arm, descriptive |
| R01 | Transfer study uses valid grouped holdouts | verified | `runs/transfer-cpu/splits.json` leakage checks; review found no leakage | — |
| R02 | Baselines have fair declared budgets | verified | equal per-target budgets, seeds, initial-design size; warm starts charged; grid cost reported separately | TPE mostly fallback (disclosed) |
| R03 | Research conclusions match observed results | verified | D14 pre-declared reading; E4–E6 incl. negative results (similarity not supported, guard harmful, rag-long not confirmed) | preliminary, one machine/model |
| X01 | Any energy claim is instrumented | blocked_by_environment | no energy claim made | no GPU/NVML |
| X02 | Any custom-kernel claim is validated | blocked_by_environment | no kernel claim made | no GPU toolchain |
| X03 | Any cross-hardware claim uses actual devices | blocked_by_environment | no cross-hardware claim made | one CPU environment |

Gate summary: **G0 verified; G1 verified in CPU scope on its own samples but not replicated** (a
pre-declared replication on four fresh samples met its rule on 2 of 4, D17); **G2 reached in CPU
scope as a preliminary, negative result** (grouped holdouts, fair budgets, pre-declared reading,
live confirmation on fresh samples: 3 of 4 workloads confirmed; but a fixed zero-history guess ties
the warm start, and the 20 seeds repeat one warm-start proposal per target); G3 not attempted (no
GPU).
