# Resolved dependency locks

Produced on 2026-12-03 by `uv pip compile` (uv 0.11.32) from `pyproject.toml` against the live PyPI
index, for **CPython 3.13 on x86_64 Linux** (`--python-platform x86_64-unknown-linux-gnu`), with
hashes. They are a resolution made at packaging time (the fresh-venv quickstart used it), not a
universal lock. The measured evidence was produced with the versions recorded in each study's
provenance (pydantic 2.13.5, PyYAML 6.0.3, Optuna 5.1.0 in the build container).

```bash
uv pip compile pyproject.toml --python-version 3.13 --python-platform x86_64-unknown-linux-gnu --generate-hashes -o requirements/lock-core-py313-linux.txt
uv pip compile pyproject.toml --extra tpe --extra dev --python-version 3.13 --python-platform x86_64-unknown-linux-gnu --generate-hashes -o requirements/lock-tpe-dev-py313-linux.txt
pip install --require-hashes -r requirements/lock-tpe-dev-py313-linux.txt && pip install --no-deps .
```

The test suite also passed on CPython 3.10.20 with the dependencies resolved at install time (112
tests when the locks were made; 145 at v0.1.0, which passed on CPython 3.10–3.13). AIPerf (`.[aiperf]`) is not locked here; the evidence used `aiperf==0.14.0` in its own venv.
