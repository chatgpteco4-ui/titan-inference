"""End-to-end CLI behaviour in a clean working directory: run, inspect, report, verify, tamper."""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import pytest

from conftest import write_config
from titan_inference.cli import main
from titan_inference.verify import verify_study


def cli_json(capsys, args) -> tuple[int, dict]:
    code = main([*args, "--json"])
    out = capsys.readouterr().out
    return code, json.loads(out) if out.strip() else {}


@pytest.fixture
def demo_run(project, capsys) -> Path:
    code, payload = cli_json(capsys, ["demo", "--config", "configs/demo.yaml", "--output", "runs/demo"])
    assert code == 0, payload
    return project / "runs" / "demo"


def test_validate_dry_run_and_full_demo(project, capsys):
    code, plan = cli_json(capsys, ["validate-config", "configs/demo.yaml"])
    assert code == 0 and plan["valid"] and plan["plan"]["search_space"]["legal_candidates"] == 56
    code, dry = cli_json(capsys, ["demo", "--output", "runs/dry", "--dry-run"])
    assert code == 0 and dry["dry_run"] and not (project / "runs" / "dry").exists()
    code, res = cli_json(capsys, ["demo", "--output", "runs/demo"])
    s = res["summary"]
    assert code == 0 and s["status"] == "completed" and s["measurement_origin"] == "simulated"
    assert s["attempts_consumed"] <= s["attempt_budget"]
    assert s["incumbent"] is not None and s["confirmation"]["status"] == "complete"
    assert Path(res["report"]["html"]).is_file() and Path(res["report"]["md"]).is_file()
    html = Path(res["report"]["html"]).read_text()
    assert "SIMULATED" in html and "<svg" in html


def test_report_regenerates_identically_and_verify_passes(demo_run, capsys):
    data_path = demo_run / "report" / "report_data.json"
    before = json.loads(data_path.read_text())["data"]
    code, _ = cli_json(capsys, ["report", "--run", str(demo_run)])
    assert code == 0 and json.loads(data_path.read_text())["data"] == before
    code, res = cli_json(capsys, ["verify", "--run", str(demo_run)])
    assert code == 0 and res["ok"] and res["summary"]["fail"] == 0
    code, insp = cli_json(capsys, ["inspect", "--run", str(demo_run)])
    assert code == 0 and insp["trials"][0]["source"] == "baseline"


def test_a_newer_titan_still_verifies_a_report_written_by_an_older_one(demo_run, monkeypatch):
    """The writing tool's version is metadata, not evidence: bumping the version must not make every
    published study (v0.1.0's evidence included) fail ``report_consistency``."""
    import titan_inference.reporting as reporting

    monkeypatch.setattr(reporting, "__version__", "99.0.0")
    res = verify_study(demo_run)
    check = next(c for c in res["checks"] if c["name"] == "report_consistency")
    assert res["ok"] and check["status"] == "pass"
    assert "checked by TITAN 99.0.0" in check["details"][0]


def tampered(src: Path, tmp: Path, name: str) -> Path:
    dst = tmp / name
    shutil.copytree(src, dst)
    return dst


def failed_checks(run: Path) -> set[str]:
    return {c["name"] for c in verify_study(run)["checks"] if c["status"] == "fail"}


def test_verify_detects_tampering(demo_run, tmp_path):
    req = sorted(demo_run.glob("attempts/*/requests.jsonl"))[0]
    a = tampered(demo_run, tmp_path, "edited_records")
    target = a / req.relative_to(demo_run)
    target.write_text(target.read_text().replace('"succeeded"', '"failed"', 1))
    assert "artifact_integrity" in failed_checks(a)

    b = tampered(demo_run, tmp_path, "missing_outcome")
    next(iter(sorted(b.glob("attempts/*/outcome.json")))).unlink()
    assert "artifact_integrity" in failed_checks(b)

    c = tampered(demo_run, tmp_path, "edited_report")
    rp = c / "report" / "report_data.json"
    doc = json.loads(rp.read_text())
    doc["data"]["budget"]["consumed_total"] += 1
    rp.write_text(json.dumps(doc))
    assert failed_checks(c) == {"report_consistency"}

    d = tampered(demo_run, tmp_path, "reopened_attempt")
    with sqlite3.connect(d / "study.sqlite") as con:
        con.execute("UPDATE attempts SET status='running' WHERE seq=1")
    assert "terminal_outcomes" in failed_checks(d)

    e = tampered(demo_run, tmp_path, "schema")
    with sqlite3.connect(e / "study.sqlite") as con:
        con.execute("UPDATE meta SET value='99' WHERE key='state_schema_version'")
    res = verify_study(e)
    assert not res["ok"] and res["checks"][0]["name"] == "state_schema"

    f = tampered(demo_run, tmp_path, "metrics")
    with sqlite3.connect(f / "study.sqlite") as con:
        row = con.execute("SELECT attempt_id, metrics_json FROM attempts WHERE status='succeeded' LIMIT 1").fetchone()
        m = json.loads(row[1])
        m["rates"]["request_goodput"] *= 1.5
        con.execute("UPDATE attempts SET metrics_json=? WHERE attempt_id=?", (json.dumps(m), row[0]))
    assert "metric_recomputation" in failed_checks(f)

    # a feasible trial silently marked ineligible could hide a better incumbent
    g = tampered(demo_run, tmp_path, "eligibility")
    with sqlite3.connect(g / "study.sqlite") as con:
        con.execute("UPDATE trials SET eligible=0 WHERE phase='search' AND eligible=1")
    assert "provenance_and_selection" in failed_checks(g)

    # the stored confirmation verdict must follow from the arms' recorded outcomes
    h = tampered(demo_run, tmp_path, "verdict")
    with sqlite3.connect(h / "study.sqlite") as con:
        conf = json.loads(con.execute("SELECT value FROM meta WHERE key='confirmation'").fetchone()[0])
        conf["verdict"] = "confirmed_improvement"
        con.execute("UPDATE meta SET value=? WHERE key='confirmation'", (json.dumps(conf),))
    assert "provenance_and_selection" in failed_checks(h)


def test_exit_codes(project, capsys, demo_doc):
    assert main(["demo", "--output", "runs/a"]) == 0
    assert main(["demo", "--output", "runs/a"]) == 4  # never overwrite
    demo_doc["request_slos"] = {}
    write_config(project / "configs" / "bad.yaml", demo_doc)
    assert main(["optimize", "--config", "configs/bad.yaml", "--output", "runs/b"]) == 3
    with pytest.raises(SystemExit) as exc:
        main(["optimize", "--bogus-flag"])
    assert exc.value.code == 2
    assert main(["resume", "--run", "runs/does-not-exist"]) == 6
    capsys.readouterr()


def test_benchmark_mode_measures_only_the_baseline(project, capsys):
    code, res = cli_json(capsys, ["benchmark", "--config", "configs/demo.yaml", "--output", "runs/bench"])
    s = res["summary"]
    assert code == 0 and s["mode"] == "benchmark" and s["trials"]["search"] == 1
    assert s["outcome"] == "benchmark_measured" and s["trials"]["confirmation"] == 0


def test_tpe_study_end_to_end(project, capsys):
    pytest.importorskip("optuna")
    code, res = cli_json(
        capsys, ["optimize", "--config", "configs/demo.yaml", "--output", "runs/tpe", "--set", "optimizer.kind=tpe"]
    )
    assert code == 0 and res["summary"]["status"] == "completed"
    assert verify_study(project / "runs" / "tpe")["ok"]


def test_failed_trials_never_become_incumbent(project, capsys, demo_doc):
    demo_doc["baseline"]["params"] = {"batch_cap": 16, "scheduler_window": 8}  # deterministic start-up failure
    demo_doc["search_space"]["batch_cap"]["values"] = [16, 12]
    write_config(project / "configs" / "fail.yaml", demo_doc)
    code, res = cli_json(capsys, ["optimize", "--config", "configs/fail.yaml", "--output", "runs/f"])
    assert code == 0
    inc = res["summary"]["incumbent"]
    assert inc is None or inc["params"]["batch_cap"] == 12
    run = project / "runs" / "f"
    with sqlite3.connect(run / "study.sqlite") as con:
        bad = con.execute("SELECT COUNT(*) FROM trials WHERE status!='complete' AND eligible=1").fetchone()[0]
    assert bad == 0
