# Security audit — titan-inference v0.1.0

**Date:** 2026-12-03 · **Auditor:** Claude (Anthropic), an AI model; the same system that built the
project (see the independence disclosure in the [engineering audit](FINAL_ENGINEERING_AUDIT.md)) ·
**Raw tool outputs:** `runs/audit/` in the evidence archive.

## 1. Summary

No credentials, tokens or private keys exist in the tracked tree or anywhere in the git history.
Static analysis found 27 Low-severity patterns and nothing of Medium or High severity; each is
disposed below. No dependency in either hashed lock has a known vulnerability. The design keeps
the attack surface small: servers bind to loopback, subprocesses use argument lists, YAML is
parsed safely, credentials are referenced only by environment-variable name, and file access is
limited to authorised roots. **The one item that must be handled before publication is privacy,
not security: the git history contains personal details and must be squashed** (§ 6). This audit
also added one hardening rule (§ 4, H-1).

**Release-audit addendum (same day, after a cold review of the release candidate).** The review
found three further Low issues, all fixed with tests before publication: the literal-credential
guard missed the two-token form `--api-key VALUE` (H-9); a read-only study path containing `#` or
`?` made `titan verify` open a *different* file read-write — a sibling study or a new empty
database — instead of the requested study (H-10); and SIGTERM or SIGHUP left the server TITAN owns
running (H-11). The scans in § 3 were re-run on the published tree.

## 2. Threat model

TITAN is a local command-line tool run by an operator on a machine they control.

| Asset or boundary | Trust | Exposure |
|---|---|---|
| Study configuration (YAML) | trusted operator input | names binaries to execute and paths to read and write |
| Server binaries (`llama-server`, `vllm`, `aiperf`) | trusted, operator-installed | executed with argument lists; preflight checks version and flags |
| Task-owned inference servers | owned by TITAN for one attempt | bound to `127.0.0.1` on an ephemeral port; stopped by process group |
| Attached endpoint (observation mode) | external, possibly remote | receives load only with an explicit authorisation block, rate and concurrency caps |
| Server responses, AIPerf exports, replay datasets, study directories from others | semi-trusted data | parsed as JSON/JSONL; schema drift is an error; rendered HTML is escaped |
| API keys | secret | read from the environment variable named in the config; never stored, logged or echoed |
| Other processes on the host | not owned | never signalled: recovery matches `(pid, start_ticks)` recorded at launch |
| Run directories | operator data | record host name, absolute paths and commands; artifacts are mode 0644 |

Out of scope: multi-user or networked deployments (TITAN has no service mode), and the security of
the inference engines themselves.

## 3. Tools, versions and results

| Check | Tool | Result |
|---|---|---|
| Static analysis of `src/` (9,048 lines scanned on the published tree; 8,903 at the RC audit) | bandit 1.9.4 | 27 Low, 0 Medium, 0 High (`runs/audit/bandit.json`), unchanged by the publication round |
| Secrets in tracked files | detect-secrets 1.5.0 | 15 hits in 4 files on the published tree (14 at the RC audit); all false positives (§ 5) |
| Secrets in history | regex scan for AWS, GitHub, Hugging Face, OpenAI-style, Anthropic and Slack tokens, private-key headers, password/secret/token assignments, bearer headers and e-mail addresses: at the RC audit over `git log -p --all` of the private development history, and before publishing over the **published history** — the single squashed commit, its tree and its message (`runs/audit/history_scan.json`) | no credentials. The published scan flags one assignment, the test fixture `"sk-test-not-a-real-key"` in `tests/unit/test_security.py`; its only e-mail-like strings are the agent identity `noreply@anthropic.com` and the string `git@github.com` in this table |
| Unwanted files in history | path inventory and blob sizes over all commits | every path ever committed is still tracked (no deleted file hides in history); largest blob under 50 KB; no run data, archives, model files, databases, virtual environments or `.env` files ever committed |
| Known vulnerabilities | pip-audit 2.10.1 against `requirements/lock-core-py313-linux.txt` (6 packages) and `lock-tpe-dev-py313-linux.txt` (20 packages), hashes required | 0 known vulnerabilities on 2026-12-03, re-run on the published tree (`runs/audit/pip-audit.json`) |
| Licences | package metadata of every locked dependency | all permissive (`runs/audit/licenses.md`) |
| Regression guards | `tests/unit/test_security.py`, `test_config.py`, `test_procs.py`, `test_hostlock.py` | no shell execution, `eval`/`exec`, pickle or unsafe YAML in the package; subprocesses from argument lists; API key absent from `repr`; literal credentials rejected and not echoed; endpoint authorisation enforced; clear-text key transmission refused (new); the PID-reuse guard and host-lock semantics (`test_procs.py`, `test_hostlock.py`, new) |

## 4. Findings and dispositions

| ID | Finding | Severity | Disposition |
|---|---|---|---|
| B603 ×12 | `subprocess` calls without a shell (llama-server and vLLM version/help probes, `nvidia-smi -L`, AIPerf, git provenance, `doctor` probes, the process launcher) | Low | **Accepted.** Every call passes an argument list; executables come from the operator's configuration or `PATH`; no user-controlled string reaches a shell. Guarded by a test that fails if `shell=True` appears. |
| B404 ×5 | `import subprocess` | Low | **Accepted** (informational; consequence of the above). |
| B311 ×10 | `random` module | Low | **Accepted.** Used only for seeded, reproducible experiment design (workload sampling, search proposals, replay selection, confirmation order, bootstrap). Nothing security-relevant is random. |
| H-1 | An API key could be sent in clear text to a non-loopback `http://` endpoint | Low | **Fixed in this audit**: configuration validation now refuses `api_key_env` with a non-loopback `http://` URL (https or a loopback tunnel required); test `test_api_key_is_never_sent_in_clear_text_to_a_remote_endpoint`. |
| H-2 | API key visible in the load-generator config `repr` (possible log leak) | Low | **Fixed earlier in this audit** (`repr=False`, tested). |
| H-3 | Runtime invariants as `assert` (removed under `python -O`) | Low | **Fixed earlier in this audit** (explicit exceptions). |
| H-4 | Model file moved into place before its SHA-256 was checked (fetch script) | Low | **Fixed in this audit**: the download is verified before it takes its final name. |
| H-5 | CI actions referenced by tag, not commit SHA | Low | **Fixed in the release audit**: `actions/checkout` v5.1.0 (`fbc6f39…`) and `actions/setup-python` v6.3.0 (`ece7cb0…`) pinned by full commit SHA; workflow permissions are `contents: read`; Dependabot proposes updates. |
| H-6 | Tokenizer files fetched at a pinned revision but not hash-checked | Low | **Open.** Used only by the optional AIPerf lane; add checksums when that lane is next refreshed. |
| H-7 | Run directories record host name, absolute paths and command lines | Low | **Documented** (limitations S-12). The shipped evidence records the host as `vm` and container paths only. |
| H-8 | No SBOM, no signed release artifacts | Low | **Open.** Generate an SBOM and use GitHub's artifact attestations or Sigstore when releases are published. The release publishes SHA-256 checksums of its archives. |
| H-9 | Literal credentials accepted in the two-token form (`fixed_args: ["--api-key", "sk-…"]`) and then persisted to `effective_config.json`, the process table and reports (cold review F-08) | Low | **Fixed in the release audit**: any credential-named flag (`--api-key`, `--hf-token`, `--password`, …) followed by a value is rejected, like the `=` form; `--api-key-file`, `--tokenizer`, `--max-num-batched-tokens` stay legal; parametrised test `test_literal_credentials_rejected_in_both_argument_forms`. |
| H-10 | Read-only SQLite URI built from an unencoded path: `#` or `?` in a study path cut off `?mode=ro`, so `titan verify` opened another file read-write (a sibling study whose name is the prefix, or a new empty database) (cold review F-07) | Low | **Fixed in the release audit**: `Path.as_uri()` percent-encodes the path; unreadable databases raise a reported error; test `test_verify_reads_studies_whose_path_contains_uri_characters`. |
| H-11 | SIGTERM/SIGHUP (kill, `docker stop`, CI timeout, closed terminal) ended TITAN without stopping the server it owns (cold review F-06) | Low | **Fixed in the release audit**: both signals take the checkpointed Ctrl-C path; tests for the synthetic and live-mock paths. The same test exposed that on CPython 3.10–3.12 even Ctrl-C did not wait for the server to stop (an interrupted `Thread.join` marks the thread stopped); fixed by waiting on an event. Residual: a hard kill still leaves the server until `titan resume`, and the instant between spawn and registration is unprotected (limitations S-6). |

## 5. detect-secrets false positives

| File | Lines | Detector | Content |
|---|---|---|---|
| `configs/cpu_llamacpp.yaml` | 22–28 | high-entropy strings | Hugging Face repository names, pinned revision hashes and the model's SHA-256 |
| `configs/cpu_llamacpp_aiperf.yaml` | 17–23 | high-entropy strings | the same identifiers |
| `configs/transfer/cpu_base.yaml` | 11–14 | high-entropy strings | the same identifiers |
| `tests/unit/test_config.py` | 36, 191 | secret keyword | the literal `"sk-secret"` in a test proving that literal keys are rejected and never echoed; the environment-variable *name* `MY_ENDPOINT_KEY` in the clear-text-transmission test (flagged only by the re-run; the line is unchanged) |

## 6. Privacy and publication hygiene

* **Tracked tree:** no personal data except the `authors` name in `pyproject.toml`, which the owner
  should confirm. A machine detail in the progress log was neutralised in this audit.
* **History (must be fixed before publishing):** earlier commits contain the owner's first name and
  a few details about the owner's own computer. None is a credential, but publishing them is
  unnecessary. A squashed single-commit branch
  `release/v0.1.0` has been prepared locally; publish that branch, not `main` (see the
  [release checklist](GITHUB_RELEASE_CHECKLIST.md)).
* **Commit identity:** all commits are authored `Claude <noreply@anthropic.com>`; the README
  states how the repository was built. Re-authoring is an owner decision; keep it truthful.
* **Evidence archive:** contains raw request records of synthetic prompts (generated word
  sequences, no personal or proprietary text), server logs with container paths, and the host name
  `vm`. No model weights, virtual environments or credentials.

## 7. Process-safety review

* Recovery (`titan resume`) signals only processes whose PID **and** kernel start time match the
  record made at launch, so a recycled PID is never killed. Tested end to end (SIGKILL recovery
  with a live mock server) and directly: a process whose start time differs or is unknown is never
  signalled (`tests/unit/test_procs.py`, added in this audit).
* Task-owned servers are started in their own process group and stopped as a group, including
  when TITAN receives SIGINT, SIGTERM or SIGHUP (since the release audit).
* The host-wide measurement lock lives under the user's cache directory (`~/.cache/titan/`) by
  default, not in a shared `/tmp`.
* Output and input paths must resolve (after symlinks) inside the working directory or
  `TITAN_ALLOWED_ROOTS`; a symlink cannot smuggle a path outside them (tested).
* Load against an endpoint TITAN does not own requires an explicit authorisation block naming who
  authorised it, with rate and concurrency caps; non-loopback endpoints need a further explicit flag.

## 8. Recommendations before and after publication

1. Publish only the squashed branch; keep the original history private if its commit order is
   needed as evidence of pre-declared analysis (limitations P-3).
2. Enable GitHub secret scanning, push protection and Dependabot alerts on the new repository.
3. Actions are pinned by commit SHA (done); review Dependabot's update proposals.
4. Re-run `pip-audit` before each release; vulnerability databases change daily.
5. Add an SBOM and artifact attestation when publishing wheels.
