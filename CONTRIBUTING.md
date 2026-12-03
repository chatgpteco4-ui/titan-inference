# Contributing

Thank you for helping. TITAN values *defensible evidence* over features, so contributions are
reviewed against a few rules.

## Ground rules

1. **No fabricated or relabelled numbers.** Simulated, replayed, predicted and measured values
   keep their `measurement_origin`. A predicted value never enters an observation table.
2. **Definitions are a contract.** A change to a metric, denominator, quantile method,
   aggregation or feasibility rule must update docs/methodology.md, add an independent
   hand-calculated test, and (if it changes recorded numbers) bump the relevant schema version.
3. **Fail loudly.** Unknown config keys, unsupported features, missing optional dependencies and
   schema drift in tool exports are errors with actionable messages — never silent fallbacks.
4. **Never weaken a correct test to pass.** If a test is wrong, explain the independent evidence
   in the pull request and correct it transparently.

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[tpe,dev]"
ruff check src tests scripts && ruff format --check src tests scripts   # CI pins ruff 0.17.6
python -m pytest -q                      # about two minutes on 2 vCPUs; spawns processes and mock servers
titan demo --output runs/dev && titan verify --run runs/dev
```

Live tests against a real llama.cpp server are not part of the default suite; see
docs/gpu_runbook.md for running measured studies. Do not run tests or other heavy work while a
live measurement is in progress on the same machine.

## Adding a backend

Implement `Backend` (`backends/base.py`): declare tunable parameters with `ParameterRule`
(including `quality_changing`), return **raw per-request records** from `evaluate`, register every
process you start via `ctx.register_process`, verify the effective configuration where the server
exposes it, and list settings you cannot observe as unverifiable. Add mock-server protocol tests;
label them as protocol tests, not engine evidence.

## Commit hygiene

Small, reviewable commits; run the checks above first. Never commit run directories, model
weights, credentials or private prompts (see `.gitignore`).
