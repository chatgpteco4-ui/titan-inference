"""CLI surface that the quickstart relies on: doctor, the packaged demo, and verify's tamper checks."""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

from conftest import run_cli
from titan_inference.verify import verify_study

REPO = Path(__file__).resolve().parents[2]


def test_doctor_json_reports_capabilities_without_claiming_a_gpu(project):
    r = run_cli(["doctor", "--json"], project)
    assert r.returncode == 0, r.stderr
    rep = json.loads(r.stdout)
    for key in ("titan_version", "host", "gpu", "lane", "optional_python_modules", "tools"):
        assert key in rep, key
    assert rep["host"]["logical_cpus"] >= 1
    # GPU evidence is graded: without nvidia-smi on PATH, doctor must not report a usable GPU or lane C
    if shutil.which("nvidia-smi") is None:
        assert rep["gpu"]["management_visibility"]["available"] is False
        assert rep["lane"]["lane"] != "C"


def test_packaged_demo_config_matches_the_documented_one():
    """`titan demo` outside a checkout uses the packaged copy; it must never drift from configs/demo.yaml."""
    assert (REPO / "src" / "titan_inference" / "data" / "demo.yaml").read_text() == (
        REPO / "configs" / "demo.yaml"
    ).read_text()


def test_demo_runs_outside_a_checkout(tmp_path):
    r = run_cli(["demo", "--output", "runs/demo", "--json"], tmp_path)  # no configs/ directory here
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["summary"]["status"] == "completed"
    assert verify_study(tmp_path / "runs" / "demo")["ok"]


def _failed(run: Path) -> set[str]:
    return {c["name"] for c in verify_study(run)["checks"] if c["status"] == "fail"}


def test_verify_detects_edited_inputs_and_ledger(project, tmp_path):
    r = run_cli(["demo", "--output", "runs/base", "--no-report"], project)
    assert r.returncode == 0, r.stderr
    base = project / "runs" / "base"

    a = tmp_path / "workload"
    shutil.copytree(base, a)
    wl = json.loads((a / "workloads" / "search.json").read_text())
    wl["requests"][0]["prompt_tokens"] += 1
    (a / "workloads" / "search.json").write_text(json.dumps(wl))
    assert "workloads" in _failed(a)

    b = tmp_path / "effective"
    shutil.copytree(base, b)
    eff = json.loads((b / "effective_config.json").read_text())
    eff["request_slos"]["ttft_ms"]["maximum"] = 9999.0  # a looser SLO would inflate goodput
    (b / "effective_config.json").write_text(json.dumps(eff))
    assert "configuration_identity" in _failed(b)

    c = tmp_path / "ledger"
    shutil.copytree(base, c)
    with sqlite3.connect(c / "study.sqlite") as con:
        con.execute("UPDATE attempts SET consumed=0 WHERE seq=(SELECT MAX(seq) FROM attempts)")
    assert "budget_ledger" in _failed(c)


def test_verify_reads_studies_whose_path_contains_uri_characters(project, tmp_path):
    """'#' and '%' in a path must not cut off the read-only URI (audit F-07: crash plus a stray file)."""
    r = run_cli(["demo", "--output", "runs/base", "--no-report"], project)
    assert r.returncode == 0, r.stderr
    parent = tmp_path / "odd"
    parent.mkdir()
    odd = parent / "demo#1%20x"
    shutil.copytree(project / "runs" / "base", odd)
    before = sorted(p.name for p in parent.iterdir())
    res = verify_study(odd)
    assert res["ok"], res
    assert sorted(p.name for p in parent.iterdir()) == before  # no stray empty database beside the study
    v = run_cli(["verify", "--run", str(odd)], project)
    assert v.returncode == 0, v.stdout + v.stderr

    broken = tmp_path / "broken"
    shutil.copytree(project / "runs" / "base", broken)
    (broken / "study.sqlite").write_bytes(b"not a database")
    res = verify_study(broken)  # an unreadable database is a reported failure, not a traceback
    assert not res["ok"] and res["checks"][0]["name"] == "state_schema"


def test_verify_warns_instead_of_passing_when_records_were_discarded(project):
    """Discarded request records make trial aggregates unverifiable here: WARN, never a vacuous PASS (F-09)."""
    r = run_cli(
        [
            "demo",
            "--output",
            "runs/lean",
            "--no-report",
            "--set",
            "artifacts.retain_request_records=false",
        ],
        project,
    )
    assert r.returncode == 0, r.stderr
    res = verify_study(project / "runs" / "lean")
    assert res["ok"], res
    checks = {c["name"]: c for c in res["checks"]}
    agg = checks["trial_aggregates"]
    assert agg["status"] == "warn", agg
    assert agg["details"][0].startswith("0 of ") and "not re-derivable here" in agg["details"][0]
    assert checks["metric_recomputation"]["status"] == "warn"
