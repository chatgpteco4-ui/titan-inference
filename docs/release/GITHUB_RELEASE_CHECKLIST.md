# GitHub release checklist — titan-inference v0.1.0

This checklist records how v0.1.0 was published. On 2026-12-03 the owner explicitly authorised four
steps: create the public repository `chatgpteco4-ui/titan-inference`, give the Claude GitHub App
access to that one repository, push the single-commit release branch only after the publication
round's fixes passed re-verification, and publish release v0.1.0 with the evidence archive.

## 1. Decisions

| # | Decision | Outcome |
|---|---|---|
| 1.1 | Authorise publication | **Done** (owner, 2026-12-03; scope above). |
| 1.2 | Project name | The owner created the repository as `titan-inference`. `titan-inference` was unregistered on PyPI (checked 2026-12-03, HTTP 404). "TITAN" is also an NVIDIA GPU brand, Amazon's Titan model family and the TitanML / Doubleword "Titan Takeoff Inference Server"; this is a confusion risk, not legal advice. |
| 1.3 | Authorship | The published commit is authored `Claude <noreply@anthropic.com>` with a `Co-Authored-By` trailer; the README section "How this repository was built" says an AI coding agent built it from the owner's brief. |
| 1.4 | `authors` field | `pyproject.toml` lists the owner's first name, as before; change it in a later release if a handle is preferred. |
| 1.5 | Licence | Apache-2.0, `LICENSE` present. |

## 2. Prepared before publishing (done)

| Item | Where | Status |
|---|---|---|
| Publication-round fixes, replication and documentation on the development branch | `main` (private) | **done** — engineering audit § 10 |
| Squashed single-commit branch whose tree equals the verified development tree (no personal data in history) | `release/v0.1.0` | **done** — the only history published |
| Source archive (`git archive` of the release commit, prefix `titan-inference/`) | `dist/titan-inference-0.1.0-src.tar.gz` | **done** |
| Evidence archive (all cited study directories incl. `runs/g1-replication`, plus `runs/audit/`, prefix `titan-inference/`) | `dist/titan-inference-0.1.0-evidence.tar.gz` | **done** |
| Wheel and sdist built from the release tree; `twine check` passed | `dist/titan_inference-0.1.0*` | **done** |
| Checksums of the files above | `dist/SHA256SUMS` | **done** |
| Full test suite on CPython 3.10–3.13, coverage, clean install, quickstart outside the checkout, lint, type check, security scans, evidence verification, independent recomputation | engineering audit § 10.3 | **done** |

## 3. Publish (done by the build agent with the owner's authorisation)

```bash
# the repository was created empty (public) by the owner's signed-in browser session;
# the Claude GitHub App was installed with "Only select repositories" = titan-inference
git diff --stat main release/v0.1.0            # no output: identical trees
git log --oneline release/v0.1.0                # exactly one commit
git -C <clone-of-the-public-repo> push -u origin <release-commit>:refs/heads/main
```

The full development history is kept privately (it contains personal details and the commit order
that documents pre-declarations D14, D16 and D17).

## 4. Configure the GitHub repository (owner)

- [ ] Description and topics (drafts in [dev-notes/portfolio.md](../../dev-notes/portfolio.md)).
- [ ] Settings → Code security: enable **secret scanning**, **push protection**, **Dependabot
      alerts**; `.github/dependabot.yml` is already in the tree.
- [ ] Branch protection on `main`: require the `ci` workflow; no force pushes.
- [ ] Private vulnerability reporting on (referenced by [SECURITY.md](../../SECURITY.md)).

## 5. CI on GitHub

- [x] The publication push created the first run of `.github/workflows/ci.yml`. **GitHub did not
      start any of its eight jobs** (a platform-side restriction on the hosting account; no step
      executed), and the same happened to the runs of the two pull requests Dependabot opened. CI has
      therefore **not run on GitHub**. Every command of the workflow passed locally on the published
      code (engineering audit § 10.3).
- [ ] Re-run the workflow once GitHub starts jobs for the repository; review Dependabot's pull
      requests only after their CI can run.
- [ ] Never add a CI badge for a run that did not happen.

## 6. Tag and release

- [x] **Done (2026-12-03, 16:24 UTC).** Tag `v0.1.0` points to `48be9ef` (the head of `main` at
      publication) and was published as a GitHub pre-release with six assets: the source and
      evidence archives, the wheel, the sdist, `SHA256SUMS` and the release notes. The build
      session's git proxy had refused the tag push (HTTP 403), so, with the owner's explicit
      authorisation, the tag and release were created in the owner's signed-in GitHub web session;
      the assets were staged on a temporary branch, which was deleted after the upload.
- [x] Checked after publication: GitHub's SHA-256 digest of every asset matches `SHA256SUMS`; the
      assets downloaded anonymously pass `sha256sum -c`; the uncompressed source archive is
      byte-identical to `git archive` of the tag; the wheel installs; `titan verify` and the
      independent recomputation (36 values, zero difference) pass on the unpacked archives. The
      release notes say that the release rests on the local verification (engineering audit
      § 10.3), not on a green CI run.
- [x] **Converted to a full release (2026-12-03, 18:23 UTC)** with the owner's authorisation, after a
      blocker check (dependency audit, secret scanning, licences, evidence contents; recorded in
      the publication report): it is now GitHub's *Latest* release, titled *titan-inference v0.1.0 —
      early-stage research prototype*. The tag, the commit and the six assets are unchanged (GitHub's
      per-asset digests were re-checked after the edit).

## 7. PyPI (separate decision; not done)

- [ ] Prefer PyPI trusted publishing from a tag-triggered workflow over a long-lived API token.
- [ ] Build from the tag (`python -m build`), `twine check dist/*`, upload to TestPyPI first, install
      from TestPyPI in a fresh virtual environment, run `titan-inference demo` and `verify`, then
      upload to PyPI.
- [ ] Update the README install section ("not on PyPI yet").

## 8. After the release

- [ ] Run `pip-audit` again before every release.
- [ ] Track the open audit items (engineering audit § 6 and § 10) as GitHub issues, starting with a
      human code review (O-1), a capacity objective, and the GPU study (O-2).
- [ ] Keep `docs/release/` as the v0.1.0 snapshot; write new reports for later releases rather than
      editing these.
