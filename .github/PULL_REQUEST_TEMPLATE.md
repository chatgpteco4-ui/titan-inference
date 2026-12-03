## What and why

## Checks
- [ ] `ruff check src tests scripts` and `ruff format --check src tests scripts` pass
- [ ] `python -m pytest -q` passes
- [ ] A changed metric, aggregation or feasibility rule updates `docs/methodology.md` and adds an
      independent, hand-calculated test
- [ ] No simulated, replayed or predicted value can reach an incumbent or be labelled as measured
- [ ] No run directories, model weights, credentials or private prompts are committed
