# Independent review and defect correction

> A **second** cold review, of the release candidate, was made before publication; it is kept
> verbatim in [docs/release/COLD_REVIEW.md](../docs/release/COLD_REVIEW.md), with dispositions in
> [docs/release/FINAL_ENGINEERING_AUDIT.md § 10.1](../docs/release/FINAL_ENGINEERING_AUDIT.md). This
> file records the first review (snapshot `5ac169e`).

**Reviewer:** a separate AI agent instance (Claude) given only the brief's review checklist, a frozen
snapshot (commit `5ac169e`) and read-only access to the evidence. It is not a human reviewer and
not a collaborator from outside the project; treat it as an independent *cold* review, stronger
than self-review but weaker than human peer review. Its full report (findings, commands and
outputs) was saved outside the repository (`/home/claude/titan-review/REVIEW.md` in the build
container); the table below records every finding, what was done, and how it was verified.

Result of the review: **0 Critical, 2 High, 15 Medium, 7 Low.** All headline numbers it sampled
traced to the saved artifacts; the quickstart worked literally in a fresh venv; no leakage was found
in the measured transfer study.

| ID | Sev. | Finding (short) | Disposition | Verification |
|---|---|---|---|---|
| H-1 | High | Never-issued requests dropped out of every feasibility input; a half-delivered AIPerf cohort could be "feasible" | **Fixed** (`metrics.aggregate_candidate`): any unsent request makes feasibility `unknown` with a note | `test_unsent_requests_block_a_feasibility_verdict`; all evidence studies re-verified (none had unsent requests) |
| H-2 | High | Failed baseline arm reported as `confirmed_baseline_infeasible`; failed incumbent as `provisional` | **Fixed**: `confirmation.confirmation_verdict` (pure) → `confirmed_baseline_failed`, `not_confirmed` | `tests/unit/test_confirmation_verdict.py` (15 cases) |
| M-1 | Med | Transfer scoring called "independent" but pools the selecting repetition | **Fixed claim** (docstring, methodology § 10) + post-hoc held-out-repetition sensitivity analysis | `extra_comparisons.json`: same conclusions (evidence § E4) |
| M-2 | Med | Reference table marked configurations with a retried transient failure infeasible | **Fixed**: engine's repetition rule | `test_retried_transient_failure_does_not_disqualify…`; latent in the CPU study (0 failures) |
| M-3 | Med | Targets with no feasible configuration averaged in as 0 | **Fixed**: excluded from means, listed separately | synthetic rerun `runs/transfer-synthetic` (gen-long excluded) |
| M-4 | Med | "TPE" mostly the nearest-unvisited fallback, undisclosed | **Fixed**: proposer counts per method in transfer reports; disclosed in E4/README (79 %) | `transfer_study.analyse` output |
| M-5 | Med | Metric barely discriminates; seed bootstrap excludes measurement noise | **Disclosed** (E4, README, technical report, limitations); not fixable without more measurements | — |
| M-6 | Med | ubatch observable at `-lv 4`; clamping undetected | **Docs corrected**; clamp analysis shows the shipped spaces never clamp; read-back left as future work (debug logging during measurement adds overhead) | limitations.md, methodology § 9 |
| M-7 | Med | Reports omitted quality, read-back, unverifiable settings, lag warnings | **Fixed**: report schema 2 "Attempt evidence"; `verify` warns on older-schema reports | evidence reports regenerated; verify 11/11 |
| M-8 | Med | Quality check silently disabled if the reference failed | **Fixed**: preparation failure is fatal before any budget; resume retries | `test_quality_reference_failure_stops_before_any_budget_is_spent` |
| M-9 | Med | Resume skipped preflight | **Fixed**: preflight re-run and compared; model identity by size+mtime when no sha256 | same test (changed model → exit 6) |
| M-10 | Med | Crash between confirmation-arm allocation and plan save → orphan arm, verify fails forever | **Fixed**: idempotent arm allocation; new fault point | `test_crash_and_resume…[after_confirmation_arms_allocated:1]` |
| M-11 | Med | `verify` did not re-derive verdict or quality-based eligibility | **Fixed**: both re-derived (eligibility in both directions) | tamper tests `eligibility`, `verdict` |
| M-12 | Med | Run-to-run variance (up to 2.7×) undisclosed; no automatic contamination rule | **Disclosed** (E2, technical report § 6, limitations); automatic rule left as future work | — |
| M-13 | Med | Docs claimed E4/E5 that the snapshot did not contain; D14 script missing | **Resolved**: E4/E5 written from finished runs; script committed | evidence.md |
| M-14 | Med | `optuna>=4.0` admitted a version that crashes TPE | **Fixed**: `optuna>=5.0,<6` + explicit version check (exit 5) | `_import_optuna` |
| M-15 | Med | Transfer harness did not pin the base config or record code provenance; manifest rewritten on resume | **Fixed**: base hash + provenance in manifest, refuse change, original kept; completed studies read, not resumed | `tests/integration/test_transfer.py` |
| L-1 | Low | Host lock did not cover preparation; prep server not registered | **Fixed**: preparation runs under the host lock (review round); the preparation server is registered and reconciled like attempt servers (release audit, tested by killing TITAN during preparation) | — |
| L-2 | Low | On SIGINT a live server may outlive TITAN until resume | **Documented** (limitations) | — |
| L-3 | Low | Censored median optimistic | **Fixed**: strict majority, upper middle | `test_censored_median_needs_a_strict_majority…` |
| L-4 | Low | TPE docstring wrong about infeasible trials | **Fixed** | — |
| L-5 | Low | Small doc mismatches (test path, probe commands, load-average range, missing failures figure) | **Fixed** (first three); the absent failures figure link is cosmetic | — |
| L-6 | Low | Demo baseline labelled `engine-default` | **Fixed** (`admit-every-iteration`) | — |
| L-7 | Low | Internal session state, absolute paths, placeholder URL | **Partly fixed**: placeholder URL removed, personal references neutralised; `project_state/` kept because the brief requires it; absolute container paths in configs are documented | — |

After the fixes: 112 tests pass, `ruff` clean, and every evidence study (G1, AIPerf cross-check,
4 measured grids, 400 + 255 transfer studies, the excluded run, the regenerated demo) passes
`titan verify` with the fixed code. No second full review cycle was run; the fixes were checked by
the regression tests named above.
