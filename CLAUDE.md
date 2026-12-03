# TITAN — project instructions for continuing sessions

Read first: `project_state/RESUME.md`, then `project_state/TASK_STATE.json`, `project_state/ACCEPTANCE.md`,
`project_state/DECISIONS.md`, `project_state/PROGRESS.md`, `project_state/REVIEW.md` (review findings and fixes). The original brief is the user's
`TITAN_Claude_Cowork_Master_Prompt.md` (not copied here).

Invariants (do not weaken):
- Never fabricate measurements, GPU specs, CI passes, reviews or upstream merges. Simulated, replayed,
  predicted and measured values stay separate (`measurement_origin`).
- No new spending, no publishing/pushing, no messages to people without explicit authorization.
- Unknown config keys are errors; resume never resets budgets; failed/infeasible/predicted results never
  become incumbents; reports are rebuilt from saved artifacts only.
- Run `python -m pytest -q` and `ruff check src tests` after changes; keep `titan verify` passing on demo runs.
- External tools/models live outside the repo in `/home/claude/titan-external/` (not committed).
- Pre-declare how a new experiment will be read (see DECISIONS D14/D16) before running it; report negative results.
