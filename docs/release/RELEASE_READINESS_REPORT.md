# Release readiness report — titan-inference v0.1.0

**Date:** 2026-12-03 · **Prepared by:** Claude (Anthropic), the AI agent that built and audited the
project (see the independence disclosure in the [engineering audit](FINAL_ENGINEERING_AUDIT.md)).

## Decision

**Published as a public alpha (research software). Not ready for production use. No GPU or CUDA
claim of any kind is supported. The software is sound within its tested scope; its experimental
conclusions are weaker than the release candidate stated, and the README says so.**

No open Critical or High engineering defect remains. Every published number is reproduced from raw
request records by an independent implementation with zero difference. The publication round
(engineering audit § 10) added a second cold review, a pre-declared replication that did **not**
replicate the headline CPU verdict, fourteen fixes with tests, and corrected documentation. None
of its findings is a release-blocking security, licensing or correctness defect: the two High
findings are methodological and are disclosed. The owner actions that gated publication:

| # | Blocker | Status |
|---|---|---|
| R-1 | Explicit authorisation to publish | **Done** — the owner authorised creating the public repository, giving the Claude GitHub App access to that repository only, pushing the single-commit release branch after re-verification, and publishing v0.1.0 with the evidence archive |
| R-2 | Personal details in git history | **Done** — the published history is one squashed commit; the development history stays private |
| R-3 | Authorship record | Commits are authored by the AI agent identity (truthful; the README explains how the project was built); `pyproject.toml` names the owner as package author |
| R-4 | Name | The owner created the repository as `titan-inference`; the naming overlap with other "Titan" products remains (engineering audit § 4.16) |
| R-5 | CI never ran on GitHub | **Not met on GitHub**: GitHub did not start the workflow's jobs at publication (a platform-side restriction on the hosting account; no step ran). Every CI step passed locally on the published code (engineering audit § 10.3). The owner can re-run the workflow once jobs can start. |

## Release criteria

| Criterion | Evidence required | Status | Evidence |
|---|---|---|---|
| Tests pass on every supported Python | full suite on 3.10–3.13 in fresh environments | **met** | 145/145 on CPython 3.10.20, 3.11.15, 3.12.13 and 3.13.18 (fresh environments from `git archive`, declared dependency ranges; engineering audit § 10.3) |
| Lint and format clean | ruff (locked version) | **met** | ruff 0.17.6 and 0.16.9 clean on `src tests scripts` |
| Installs from a clean environment; quickstart works outside the checkout | fresh venv from the built wheel; demo, verify, interrupt/resume | **met** | core-only wheel install (7 packages) in CPython 3.12; demo, verify 11/11, SIGINT → 130, resume, verify 11/11, TPE without Optuna → exit 5 |
| Package builds with valid metadata | wheel + sdist; `twine check` | **met** | wheel and sdist from a `git archive` export; `twine check` passed; packaged demo configuration and both commands present |
| No secrets in tree or history | detect-secrets; history regex scan | **met** | [security audit](SECURITY_AUDIT.md) § 3 |
| No known vulnerable dependency | pip-audit on hashed locks | **met** (2026-12-03) | `runs/audit/pip-audit.json` |
| Licences compatible | dependency licence inventory | **met** | `runs/audit/licenses.md`; nothing third-party redistributed |
| Published numbers reproducible | independent recomputation + `titan verify` on every study | **met** | [verified results](VERIFIED_BENCHMARK_RESULTS.md); 677 of 677 studies verify |
| Experimental conclusions robust | pre-declared replication; controls | **not met — disclosed** | G1 verdict not replicated (2 of 4, D17); objective cannot rank feasible configurations at fixed load; transfer benefit tied by a zero-history guess. A labelled alpha can ship with these disclosed; a stronger claim cannot. |
| Synthetic, replayed and measured values separated | origin labels everywhere; simulated runs excluded from results | **met** | engineering audit § 4.9 |
| Documentation accurate | numbers and paths traced; link test | **met after fixes** | six statements corrected in the RC audit; the second cold review found four overclaims and five missing disclosures, all corrected |
| Limitations disclosed | register | **met** | [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) |
| Community files | README, CONTRIBUTING, SECURITY, Code of Conduct, templates, changelog, licence | **met** | repository root and `.github/` |
| Automated testing workflow | CI on GitHub's runners | **met locally; not run on GitHub** (jobs not started by GitHub) | R-5 |
| Human review | — | **not met** | open item O-1; not a blocker for an alpha labelled as such |
| GPU validation | — | **not met** | open item O-2; no GPU claim is made |
| No personal data in what is published | squashed branch | **met** — only the squashed commit is published | R-2 |

## What was implemented, executed, verified, corrected — and what remains unverified

### Implemented (in the repository today)

* A Python package (`titan_inference`, 34 modules, ~10 k lines) and the `titan` / `titan-inference`
  command: typed configuration, workload generation, metric contract, SQLite state with immutable
  artifacts, budgets, retries, interrupt/resume, confirmation, Markdown/HTML/SVG reports,
  `verify`, `doctor`.
* Backends: synthetic simulator, historical replay, task-owned llama.cpp, task-owned vLLM,
  attached endpoint (observation only); load generators: native streaming client and an AIPerf
  0.14.0 adapter.
* Optimisers: seeded random, grid, Optuna TPE with exact history replay, transfer warm start;
  a grouped-holdout transfer-study harness.
* Scripts: asset fetch with pinned commit and model hash, demo reproduction, transfer comparisons,
  live confirmation of transfer selections, the G1 replication, and the independent recomputation.
* 145 tests; CI workflow (lint, type check, Python 3.10–3.13 tests, quickstart, build); community
  and release documents.

### Executed (things that actually ran)

* Live CPU measurements on llama.cpp (one 2-vCPU VM, SmolLM2-135M Q8_0): the G1 study
  (14 attempts), the AIPerf 0.14.0 cross-check, 128 grid attempts for the transfer study, 12
  attempts of live transfer confirmation — all re-verified in the audit — and, in the publication
  round, 8 attempts of the pre-declared G1 replication.
* 400 replayed transfer campaigns and the synthetic demo and harness runs (labelled simulated or
  replayed).
* During this audit: the full test suite and version matrix, coverage, ruff, mypy, bandit,
  detect-secrets, pip-audit, a git-history scan, `titan verify` on every saved study, the
  independent recomputation and its mutation check, package build and `twine check`, clean
  installs, and the quickstart outside the checkout including interrupt and resume (engineering
  audit § 2).

### Verified

* Every headline measured value, the transfer reference tables and the attempts-to-target of all
  400 campaigns: reproduced from raw records by a standard-library implementation, maximum relative
  difference 0.0 ([verified results](VERIFIED_BENCHMARK_RESULTS.md)).
* Internal consistency of every saved study (677 of 677 pass `titan verify`, re-run in the
  publication round).
* Agreement with AIPerf's own accounting on the same 48 requests (goodput within 7.2 × 10⁻⁵).
* Absence of credentials in tree and history; absence of known-vulnerable dependencies.
* Installability and the documented quickstart from a clean environment on CPython 3.10–3.13.

### Corrected during this audit

In the publication round, fourteen more (engineering audit § 10.1 and D-18): SIGTERM/SIGHUP left
the owned server running, on CPython 3.10–3.12 Ctrl-C did not wait for the server to stop, the two-token literal-credential form was accepted, a study path with `#` or `?`
made `verify` open another file, `verify` passed vacuously on discarded records, unknown
feasibility reached TPE as feasible, `resume` wrote before locking, the recompute script read SLOs
from the source tree, an untested campaign scorer, the quickstart collided with the evidence
layout, undocumented prerequisites, four documentation overclaims, the runbook's calibration
advice and D14's timing. In the release-candidate audit, seventeen items, listed with their evidence in the
[engineering audit](FINAL_ENGINEERING_AUDIT.md) § 5, among them: the cohort window in an edge case (metric code), a missing packaged demo config,
assert-based invariants, an API key visible in `repr`, a fetch script that moved a download into
place before checking its hash, clear-text key transmission to remote endpoints, an overstated and
an understated claim in the documentation, stale test counts, untruthful authorship wording in
portfolio drafts, an unpinned CI linter and outdated action majors, and a personal machine detail
in the tree.

### Not verified (and not claimed)

* Anything on a GPU: performance, memory, energy, vLLM behaviour against a real server.
* Whether TITAN finds better configurations than AIPerf's adaptive search or `vllm bench sweep`.
* Generalisation to other models, engines, machines or real (non-synthetic) prompt traffic.
* Statistical significance of any comparison (confirmation is descriptive).
* The CI workflow on GitHub's runners; Windows and macOS; network filesystems.
* Long-running stability beyond the ~70-minute studies performed.
* The code by any human reviewer.

## Recommendation

Describe v0.1.0 as "an auditable harness for budgeted inference-server configuration search,
measured on CPU; GPU path untested; its own experiments show the limits of a fixed-load objective".
The next release should be gated on a human review, a capacity objective, and one GPU study with a
`vllm bench sweep` baseline.
