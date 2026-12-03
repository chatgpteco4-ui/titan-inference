from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
DEMO = REPO / "configs" / "demo.yaml"


@pytest.fixture
def demo_doc() -> dict:
    return copy.deepcopy(yaml.safe_load(DEMO.read_text()))


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An isolated working directory (the authorised root) with the demo config."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TITAN_FAULT_INJECT", raising=False)
    monkeypatch.delenv("TITAN_ALLOWED_ROOTS", raising=False)
    # Each test gets its own host-measurement lock, so a TITAN process left behind by one test (or a
    # real study running on the developer's machine) can never make another test wait for the lock.
    monkeypatch.setenv("TITAN_HOST_LOCK", str(tmp_path / "host-measurement.lock"))
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "demo.yaml").write_text(DEMO.read_text())
    return tmp_path


def write_config(path: Path, doc: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def run_cli(
    args: list[str], cwd: Path, env_extra: dict | None = None, timeout: float = 120
) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.pop("TITAN_FAULT_INJECT", None)
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, "-m", "titan_inference.cli", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
