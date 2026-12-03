# Resume here

Nothing is running. All studies are complete and verified (docs/evidence.md), including the D17
replication (not replicated, § E7). v0.1.0 is published from a squashed history at
https://github.com/chatgpteco4-ui/titan-inference (see docs/release/GITHUB_RELEASE_CHECKLIST.md);
the development history stays private. GitHub did not start the CI jobs at publication (a
platform-side restriction on the hosting account): re-run the workflow once it can. The `v0.1.0`
tag (on `48be9ef`) and the GitHub release with its six assets were published on 2026-12-03, made the
full (latest) release the same day, and checked from anonymous downloads; see
docs/release/GITHUB_RELEASE_CHECKLIST.md § 6 and the roadmap in docs/ROADMAP.md. `main` (0.2.0.dev0)
carries the fixes from the post-release review (CHANGELOG, *Unreleased*); the tag is unchanged.

## Health check (≈ 3 minutes)
```bash
cd titan-inference
python3 -m venv .venv && . .venv/bin/activate && pip install -e ".[tpe,dev]"
python -m pytest -q                       # expect 151 passed on main (145 at the v0.1.0 tag)
ruff check src tests scripts && ruff format --check src tests scripts
titan demo --output runs/health && titan verify --run runs/health   # outputs must stay under the working directory
```

## Re-checking the evidence (from the evidence archive, unpacked next to the repository)
```bash
titan verify --run runs/cpu-llamacpp-g1          # G1: 11/11
titan verify --run runs/cpu-aiperf-crosscheck
python scripts/transfer_extra_comparisons.py runs/transfer-cpu   # D14 comparisons + sensitivity
cat runs/transfer-cpu-confirm/confirmation_results.json            # E6
cat runs/g1-replication/replication_results.json                    # E7 (D17)
python -I scripts/independent_recompute.py --runs runs              # exit 0 = all equal
```
Live studies reference `/home/claude/titan-external/...` (engine binary, model); recreate them with
`scripts/fetch_cpu_lane_assets.sh` and point `TITAN_ALLOWED_ROOTS` at that directory before resuming
or re-running anything live. Completed studies are read, not resumed, by the transfer harness.

## Next action (highest value)
Follow docs/ROADMAP.md: P0 (CI on GitHub once the hosting account can run jobs), P1 (capacity
objective), P2 (first pre-registered GPU study). A human code review (audit O-1) remains open.
Background from the build log: a capacity objective — the highest rate each configuration
sustains within an attainment target — with rate-controlled or longer cohorts, so that verdicts
replicate across samples (the fixed-load objective cannot rank feasible configurations, and G1 did
not replicate). Then run docs/gpu_runbook.md § 2 on one authorised GPU: `titan doctor --json` → vLLM smoke `titan benchmark`
→ `titan optimize` → the native baseline (`vllm bench sweep serve` on the same grid), compared under
TITAN's metric definitions. Then grow the transfer study (≥ 8 workloads, longer or rate-controlled
cohorts, several samples per workload) — see docs/technical_report.md § 12.

## Hazards
- Keep study directories on a local POSIX filesystem (not OneDrive/Dropbox).
- One live experiment per machine; the host lock only coordinates TITAN processes.
- `--accept-source-change` only when the change cannot alter measurement semantics.
