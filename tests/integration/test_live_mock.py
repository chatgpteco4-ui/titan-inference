"""Live-backend protocol tests against mock servers and real AIPerf fixtures.

The mock server and fake CLIs are synthetic test doubles: these tests establish process
lifecycle, readiness, effective-configuration checks, streaming accounting and recovery —
not the correctness or performance of any inference engine.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from conftest import run_cli, write_config
from titan_inference.backends import aiperf as ap
from titan_inference.backends.loadgen import EndpointTarget, run_cohort
from titan_inference.config import RequestSLOs, UpperBound
from titan_inference.errors import BackendError
from titan_inference.metrics import cohort_metrics
from titan_inference.verify import verify_study
from titan_inference.workload import PlannedRequest

FIX = Path(__file__).resolve().parents[1] / "fixtures"
pytestmark = pytest.mark.slow


@pytest.fixture
def mock_server():
    sys.path.insert(0, str(FIX))
    import mock_openai

    port = _free_port()
    th = threading.Thread(target=mock_openai.serve, args=(port, 2, 512, 1.0), daemon=True)
    th.start()
    _wait(port)
    return port


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait(port: int) -> None:
    import http.client

    for _ in range(100):
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=0.5)
            c.request("GET", "/health")
            if c.getresponse().status == 200:
                return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError


def test_native_loadgen_accounts_every_planned_request(mock_server):
    reqs = [PlannedRequest(f"r{i:05d}", "main", 0.02 * i, 8, 5) for i in range(15)]
    res = run_cohort(
        EndpointTarget("127.0.0.1", mock_server, "mock"),
        reqs,
        lambda r: "a b c d e f g h",
        arrival_process="poisson",
        concurrency=None,
        request_timeout_s=10,
        force_output_length=True,
        retain_chunks=True,
        cancel_event=threading.Event(),
    )
    assert [r.request_id for r in res.records] == [r.request_id for r in reqs]
    assert all(
        r.status == "succeeded" and r.output_tokens == 5 and r.output_tokens_source == "server_usage"
        for r in res.records
    )
    assert all(r.token_timestamps and r.content_chunks == 5 for r in res.records)  # verified one token per chunk
    m = cohort_metrics(res.records, RequestSLOs(ttft_ms=UpperBound(maximum=1000.0)))
    assert m["counts"]["qualified"] == 15 and m["latency"]["itl"]["available"] is True
    assert m["client_scheduling_lag_ms"]["max"] < 50


def test_unreachable_endpoint_and_timeouts_are_recorded_not_dropped(mock_server):
    reqs = [PlannedRequest("r00000", "main", 0.0, 4, 50)]
    slow = run_cohort(
        EndpointTarget("127.0.0.1", mock_server, "mock"),
        reqs,
        lambda r: "x",
        arrival_process="uniform",
        concurrency=None,
        request_timeout_s=0.03,
        force_output_length=True,
        retain_chunks=False,
        cancel_event=threading.Event(),
    )
    assert slow.records[0].status == "timeout"
    dead = run_cohort(
        EndpointTarget("127.0.0.1", _free_port(), "mock"),
        reqs,
        lambda r: "x",
        arrival_process="uniform",
        concurrency=None,
        request_timeout_s=2,
        force_output_length=True,
        retain_chunks=False,
        cancel_event=threading.Event(),
    )
    assert dead.records[0].status == "failed" and "Connection" in (dead.records[0].error or "")


def query_while_starting(db: Path, sql: str) -> tuple | None:
    """One row from a study database that a running TITAN may still be creating, or None.

    TITAN creates the database file before its schema, and its writes hold the lock, so a poll can land
    in a window that raises ``no such table`` or ``database is locked``. Both mean "not yet".
    """
    if not db.exists():
        return None
    try:
        con = sqlite3.connect(db, timeout=1)
    except sqlite3.OperationalError:
        return None
    try:
        return con.execute(sql).fetchone()
    except sqlite3.OperationalError:
        return None
    finally:
        con.close()


def llama_doc(demo_doc: dict, project: Path) -> dict:
    model = project / "models" / "fake.gguf"
    model.parent.mkdir(exist_ok=True)
    model.write_bytes(b"not a real model")
    binary = project / "bin" / "llama-server"
    binary.parent.mkdir(exist_ok=True)
    shutil.copy(FIX / "fake_llama_server", binary)
    shutil.copy(FIX / "mock_openai.py", binary.parent / "mock_openai.py")
    demo_doc["backend"] = {
        "kind": "llamacpp",
        "server_binary": str(binary),
        "model_path": str(model),
        "model_source": {"repository": "mock/none", "revision": "0", "license": "n/a"},
        "ctx_size_per_slot": 256,
        "quality_check": {"enabled": True, "num_prompts": 3, "max_tokens": 6},
    }
    demo_doc["search_space"] = {
        "parallel": {"type": "categorical", "values": [1, 2, 4]},
        "threads": {"type": "categorical", "values": [1, 2]},
    }
    demo_doc["baseline"] = {"label": "one-slot", "params": {"parallel": 1, "threads": 1}}
    demo_doc["workload"] = {
        "id": "mock-wl",
        "origin": "generated_prompts",
        "seed": 3,
        "num_requests": 20,
        "warmup_requests": 2,
        "arrival": {"process": "poisson", "rate_per_s": 25.0},
        "prompt_tokens": {"distribution": "fixed", "value": 16},
        "output_tokens": {"distribution": "fixed", "value": 8},
    }
    demo_doc["budget"] = {
        "max_trial_attempts": 8,
        "max_active_study_seconds": 300,
        "max_consecutive_failures": 3,
        "confirmation_attempts_reserved": 2,
    }
    demo_doc["optimizer"] = {"kind": "random", "seed": 1, "n_initial": 1, "repeats_per_candidate": 1}
    demo_doc["timeouts"] = {"startup_seconds": 20, "request_seconds": 10, "trial_seconds": 60}
    demo_doc["measurement"] = {"cache_policy": "fresh_server_per_attempt", "retain_chunk_timestamps": True}
    return demo_doc


def test_llamacpp_lifecycle_against_fake_server(project, demo_doc):
    write_config(project / "configs" / "llama.yaml", llama_doc(demo_doc, project))
    r = run_cli(["optimize", "--config", "configs/llama.yaml", "--output", "runs/mock", "--json"], project)
    assert r.returncode == 0, r.stderr
    summary = json.loads(r.stdout)["summary"]
    assert summary["measurement_origin"] == "measured_local_cpu" and summary["status"] == "completed"
    run = project / "runs" / "mock"
    assert verify_study(run)["ok"]
    assert (run / "quality_reference.json").is_file()
    with sqlite3.connect(run / "study.sqlite") as con:
        quality = {q for (q,) in con.execute("SELECT quality_status FROM attempts WHERE status='succeeded'")}
        procs = con.execute("SELECT purpose, status FROM processes").fetchall()
    assert quality == {"passed"}
    assert procs and all(s == "terminated" for _, s in procs)  # every owned server was stopped
    # the quality-reference server started during preparation is recorded like any owned server
    assert [p for p, _ in procs if p.endswith("(preparation)")] == ["llama-server (preparation)"]
    outcome = json.loads(next(iter(sorted(run.glob("attempts/*/outcome.json")))).read_text())
    eff = outcome["outcome"]["effective_config"]
    assert outcome["outcome"]["effective_config_verified"] is True and eff["parallel"] == eff["requested"]["parallel"]


def _preflight_mtime(run: Path) -> str:
    """The model mtime_ns recorded in the study's preflight notes (to restore the file's identity)."""
    with sqlite3.connect(run / "study.sqlite") as con:
        notes = json.loads(con.execute("SELECT value FROM meta WHERE key='backend_preflight'").fetchone()[0])
    note = next(n for n in notes if "mtime_ns" in n)
    return note.split("mtime_ns ")[1].rstrip(")")


def test_quality_reference_failure_stops_before_any_budget_is_spent(project, demo_doc):
    """A declared quality check that cannot run is fatal up front (exit 5), never silently skipped."""
    write_config(project / "configs" / "llama.yaml", llama_doc(demo_doc, project))
    r = run_cli(
        ["optimize", "--config", "configs/llama.yaml", "--output", "runs/noref", "--json"],
        project,
        {"FAKE_SERVER_CRASH": "1"},
    )
    assert r.returncode == 5, r.stdout + r.stderr
    assert "preparation failed" in (r.stdout + r.stderr)
    with sqlite3.connect(project / "runs" / "noref" / "study.sqlite") as con:
        assert con.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] == 0
        assert con.execute("SELECT value FROM meta WHERE key='backend_prepared'").fetchone() is None
        assert con.execute("SELECT COUNT(*) FROM events WHERE kind='backend_prepare_failed'").fetchone()[0] == 1
    # a different model file is a different experiment: resume refuses it (preflight evidence changed)
    model = project / "models" / "fake.gguf"
    original = model.read_bytes()
    model.write_bytes(original + b" changed")
    r_changed = run_cli(["resume", "--run", "runs/noref", "--json"], project)
    assert r_changed.returncode == 6, r_changed.stdout + r_changed.stderr
    assert "preflight" in (r_changed.stdout + r_changed.stderr)
    model.write_bytes(original)
    os.utime(model, ns=(0, json.loads(_preflight_mtime(project / "runs" / "noref"))))
    # once the server works again, resume retries the preparation and the study runs normally
    r2 = run_cli(["resume", "--run", "runs/noref", "--json"], project)
    assert r2.returncode == 0, r2.stderr
    assert (project / "runs" / "noref" / "quality_reference.json").is_file()


def test_server_start_failure_is_a_recorded_deterministic_failure(project, demo_doc):
    doc = llama_doc(demo_doc, project)
    doc["backend"]["quality_check"] = {"enabled": False}  # so that the failure happens in an attempt
    write_config(project / "configs" / "llama.yaml", doc)
    r = run_cli(
        ["benchmark", "--config", "configs/llama.yaml", "--output", "runs/crash", "--json"],
        project,
        {"FAKE_SERVER_CRASH": "1"},
    )
    assert r.returncode == 0, r.stderr
    with sqlite3.connect(project / "runs" / "crash" / "study.sqlite") as con:
        rows = con.execute("SELECT status, failure_class, failure_message FROM attempts").fetchall()
    assert rows and rows[0][0] == "failed" and rows[0][1] == "deterministic" and "exited with code 3" in rows[0][2]


def test_sigkill_with_live_server_reconciles_owned_process(project, demo_doc):
    doc = llama_doc(demo_doc, project)
    doc["workload"]["num_requests"] = 400
    doc["workload"]["arrival"]["rate_per_s"] = 20.0  # ~20 s per attempt: TITAN dies mid-measurement
    write_config(project / "configs" / "llama.yaml", doc)
    p = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "titan_inference.cli",
            "benchmark",
            "--config",
            "configs/llama.yaml",
            "--output",
            "runs/k",
        ],
        cwd=project,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    db = project / "runs" / "k" / "study.sqlite"
    pid = None
    try:
        deadline = time.monotonic() + 60  # preparation (quality reference) comes first; slow runners need time
        while pid is None and time.monotonic() < deadline and p.poll() is None:
            time.sleep(0.1)
            row = query_while_starting(
                db,
                "SELECT pid FROM processes WHERE purpose='llama-server' AND status='running'",
            )
            if row:
                pid = row[0]
        assert pid, f"server never registered (TITAN exit code {p.poll()})"
        time.sleep(1.0)
        p.send_signal(signal.SIGKILL)
        p.wait()
        assert os.path.exists(f"/proc/{pid}")  # the orphaned server is still alive after TITAN died
        r = run_cli(["resume", "--run", "runs/k", "--no-report"], project)
        assert r.returncode == 0, r.stderr
        with sqlite3.connect(db) as con:
            events = [
                json.loads(e) for (e,) in con.execute("SELECT payload_json FROM events WHERE kind='process_reconciled'")
            ]
        assert any(e["pid"] == pid and e["result"] in ("terminated", "killed") for e in events)
        time.sleep(0.5)
        assert not os.path.exists(f"/proc/{pid}") or "zombie" in Path(f"/proc/{pid}/status").read_text().lower()
    finally:
        # Never leave a study or an orphaned mock server behind for the next test, whatever failed above.
        if p.poll() is None:
            p.kill()
            p.wait()
        if pid and os.path.exists(f"/proc/{pid}"):
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


def test_sigterm_with_live_server_stops_it_before_exiting(project, demo_doc):
    """kill/docker stop/CI timeouts: the server TITAN owns is stopped, not orphaned (audit F-06)."""
    doc = llama_doc(demo_doc, project)
    doc["workload"]["num_requests"] = 400
    doc["workload"]["arrival"]["rate_per_s"] = 20.0  # ~20 s per attempt: the signal arrives mid-measurement
    write_config(project / "configs" / "llama.yaml", doc)
    p = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "titan_inference.cli",
            "benchmark",
            "--config",
            "configs/llama.yaml",
            "--output",
            "runs/t",
        ],
        cwd=project,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    db = project / "runs" / "t" / "study.sqlite"
    pid = None
    try:
        deadline = time.monotonic() + 60
        while pid is None and time.monotonic() < deadline and p.poll() is None:
            time.sleep(0.1)
            row = query_while_starting(
                db,
                "SELECT pid FROM processes WHERE purpose='llama-server' AND status='running'",
            )
            if row:
                pid = row[0]
        assert pid, f"server never registered (TITAN exit code {p.poll()})"
        time.sleep(1.0)
        p.send_signal(signal.SIGTERM)
        _, err = p.communicate(timeout=60)
        assert p.returncode == 130, err
        # TITAN stopped its server before exiting: nothing for a later resume to reconcile
        assert not os.path.exists(f"/proc/{pid}") or "zombie" in Path(f"/proc/{pid}/status").read_text().lower()
        with sqlite3.connect(db) as con:
            status = con.execute("SELECT status FROM processes WHERE pid=?", (pid,)).fetchone()[0]
            att = con.execute("SELECT status, failure_message FROM attempts ORDER BY seq DESC LIMIT 1").fetchone()
        assert status != "running" and att == ("interrupted", "interrupted by SIGTERM")
        r = run_cli(["resume", "--run", "runs/t", "--no-report"], project, env_extra={"FAKE_TOKEN_MS": "2.0"})
        assert r.returncode == 0, r.stderr
        assert verify_study(project / "runs" / "t")["ok"]
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
        if pid and os.path.exists(f"/proc/{pid}"):
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


def test_sigkill_during_preparation_leaves_no_orphan_server(project, demo_doc):
    """A crash while the quality-reference server runs: resume stops that server, then prepares again."""
    write_config(project / "configs" / "llama.yaml", llama_doc(demo_doc, project))
    slow = {**os.environ, "FAKE_TOKEN_MS": "1500"}  # preparation now takes tens of seconds
    p = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "titan_inference.cli",
            "benchmark",
            "--config",
            "configs/llama.yaml",
            "--output",
            "runs/p",
        ],
        cwd=project,
        env=slow,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    db = project / "runs" / "p" / "study.sqlite"
    pid = None
    try:
        deadline = time.monotonic() + 60
        while pid is None and time.monotonic() < deadline and p.poll() is None:
            time.sleep(0.1)
            row = query_while_starting(
                db,
                "SELECT pid FROM processes WHERE attempt_id IS NULL AND status='running'",
            )
            if row:
                pid = row[0]
        assert pid, f"preparation server never registered (TITAN exit code {p.poll()})"
        p.send_signal(signal.SIGKILL)
        p.wait()
        assert os.path.exists(f"/proc/{pid}")  # orphaned while TITAN is dead
        r = run_cli(["resume", "--run", "runs/p", "--no-report"], project, {"FAKE_TOKEN_MS": "2.0"})
        assert r.returncode == 0, r.stderr
        with sqlite3.connect(db) as con:
            events = [
                json.loads(e) for (e,) in con.execute("SELECT payload_json FROM events WHERE kind='process_reconciled'")
            ]
            prepared = con.execute("SELECT value FROM meta WHERE key='backend_prepared'").fetchone()
        assert any(e["pid"] == pid and e["result"] in ("terminated", "killed") for e in events)
        assert prepared is not None  # preparation was retried and completed
        time.sleep(0.5)
        assert not os.path.exists(f"/proc/{pid}") or "zombie" in Path(f"/proc/{pid}/status").read_text().lower()
        assert verify_study(project / "runs" / "p")["ok"]
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
        if pid and os.path.exists(f"/proc/{pid}"):
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


def test_vllm_launcher_against_fake_cli(project, demo_doc):
    fake = project / "bin" / "vllm"
    fake.parent.mkdir(exist_ok=True)
    shutil.copy(FIX / "fake_vllm", fake)
    shutil.copy(FIX / "mock_openai.py", fake.parent / "mock_openai.py")
    demo_doc["backend"] = {
        "kind": "vllm",
        "executable": str(fake),
        "model": "mock/model",
        "max_model_len": 512,
        "model_source": {"repository": "mock/model", "revision": "0", "license": "n/a"},
        "quality_check": {"enabled": False},
    }
    demo_doc["search_space"] = {"max_num_seqs": {"type": "categorical", "values": [4, 8]}}
    demo_doc["baseline"] = {"params": {"max_num_seqs": 4}}
    demo_doc["optimizer"]["n_initial"] = 1
    demo_doc["workload"] = {
        "id": "mock-wl",
        "origin": "generated_prompts",
        "seed": 3,
        "num_requests": 10,
        "arrival": {"process": "poisson", "rate_per_s": 20.0},
        "prompt_tokens": {"distribution": "fixed", "value": 8},
        "output_tokens": {"distribution": "fixed", "value": 4},
    }
    demo_doc["timeouts"] = {"startup_seconds": 20, "request_seconds": 10, "trial_seconds": 60}
    write_config(project / "configs" / "vllm.yaml", demo_doc)
    r = run_cli(
        ["benchmark", "--config", "configs/vllm.yaml", "--output", "runs/v", "--json"],
        project,
        {"TITAN_SKIP_GPU_CHECK": "1"},
    )
    assert r.returncode == 0, r.stderr
    out = json.loads(next(iter((project / "runs" / "v").glob("attempts/*/outcome.json"))).read_text())
    assert out["outcome"]["effective_config"]["max_num_seqs"] == 4 and out["outcome"]["effective_config_verified"]
    assert out["outcome"]["measurement_origin"] == "measured_local_gpu"  # declared by the launcher, not observed here
    r2 = run_cli(
        ["benchmark", "--config", "configs/vllm.yaml", "--output", "runs/v2", "--json"],
        project,
        {"TITAN_SKIP_GPU_CHECK": "1", "FAKE_VLLM_IGNORE_SEQS": "1"},
    )
    assert r2.returncode == 0, r2.stderr
    with sqlite3.connect(project / "runs" / "v2" / "study.sqlite") as con:
        msg = con.execute("SELECT failure_message FROM attempts").fetchone()[0]
    assert "did not apply the requested configuration" in msg  # silently ignored flags are caught
    r3 = run_cli(["benchmark", "--config", "configs/vllm.yaml", "--output", "runs/v3"], project)
    assert r3.returncode == 5 and "NVIDIA GPU" in r3.stderr  # no GPU: refuse, never pretend
    # Outside the test suite the bypass is refused: it would label an unverified run measured_local_gpu.
    env = {k: v for k, v in os.environ.items() if k not in ("PYTEST_CURRENT_TEST", "TITAN_FAULT_INJECT")}
    r4 = subprocess.run(
        [
            sys.executable,
            "-m",
            "titan_inference.cli",
            "benchmark",
            "--config",
            "configs/vllm.yaml",
            "--output",
            "runs/v4",
        ],
        cwd=project,
        env={**env, "TITAN_SKIP_GPU_CHECK": "1"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r4.returncode == 5 and "reserved for TITAN's own test suite" in r4.stderr
    assert (
        json.loads(next(iter((project / "runs" / "v").glob("attempts/*/outcome.json"))).read_text())["outcome"][
            "environment"
        ]["hardware"]["gpu_check"]
        == "skipped (test suite)"
    )


def test_vllm_non_default_args_line_is_parsed_as_current_vllm_writes_it():
    """Format from vllm/entrypoints/common/startup.py: ``logger.info("non-default args: %s", dict)``."""
    from titan_inference.backends.live import _vllm_non_default_args

    log = (
        "INFO 12-03 10:00:00 [utils.py:300] some other line max_num_seqs?\n"
        "INFO 12-03 10:00:01 [startup.py:96] non-default args: {'model_tag': 'm', 'api_key': '***', "
        "'max_num_seqs': 64, 'max_num_batched_tokens': 4096, 'enable_chunked_prefill': True}\n"
    )
    assert _vllm_non_default_args(log) == {"max_num_seqs": 64, "max_num_batched_tokens": 4096}
    assert _vllm_non_default_args("no such line") == {}


# ------------------------------------------------------------------ AIPerf parser (real 0.14.0 exports)
def planned(n: int = 12) -> list[PlannedRequest]:
    return [PlannedRequest(f"r{i:05d}", "main", 0.3 * i, 64, 16) for i in range(n)]


def test_aiperf_records_map_onto_titan_records():
    sched = [0.3 * i for i in range(12)]
    recs, stats = ap.parse_records(
        FIX / "aiperf_0.14.0" / "ok_profile_export.jsonl", planned(), sched, retain_chunks=True
    )
    assert stats["records"] == 12 and stats["missing"] == 0 and stats["latency_mismatch_ms_max"] < 1.0
    assert all(r.status == "succeeded" and r.output_tokens == 16 for r in recs)
    assert all(r.token_timestamps for r in recs)
    assert min(r.issued_offset_s - r.scheduled_offset_s for r in recs) == pytest.approx(0.0, abs=0.01)
    m = cohort_metrics(recs, RequestSLOs(ttft_ms=UpperBound(maximum=500.0)))
    assert m["counts"]["qualified"] == 12


def test_aiperf_timeouts_and_goodput_cross_check():
    sched = [0.3 * i for i in range(12)]
    recs, _ = ap.parse_records(
        FIX / "aiperf_0.14.0" / "timeouts_profile_export.jsonl", planned(), sched, retain_chunks=False
    )
    assert {r.status for r in recs} == {"timeout"}
    recs, _ = ap.parse_records(
        FIX / "aiperf_0.14.0" / "goodput_profile_export.jsonl", planned(), sched, retain_chunks=False
    )
    ours = cohort_metrics(
        recs, RequestSLOs(ttft_ms=UpperBound(maximum=120.0), end_to_end_ms=UpperBound(maximum=5000.0))
    )
    theirs = ap.original_summary(FIX / "aiperf_0.14.0" / "goodput_profile_export_aiperf.json")
    assert theirs["good_request_count"]["avg"] == ours["counts"]["qualified"] == 12
    # Same qualified count; the rates differ only through the duration definition (documented, not hidden).
    ratio = ours["rates"]["request_goodput"] / theirs["goodput"]["avg"]
    assert 0.9 < ratio < 1.1


def test_aiperf_schema_drift_is_an_error(tmp_path):
    line = json.loads((FIX / "aiperf_0.14.0" / "ok_profile_export.jsonl").read_text().splitlines()[0])
    line["metrics"]["time_to_first_token"]["unit"] = "us"
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(line) + "\n")
    with pytest.raises(BackendError, match="unit 'us'"):
        ap.parse_records(bad, planned(1), [0.0], retain_chunks=False)
    del line["metadata"]["conversation_id"]
    bad.write_text(json.dumps(line) + "\n")
    with pytest.raises(BackendError, match="conversation_id"):
        ap.parse_records(bad, planned(1), [0.0], retain_chunks=False)


def test_aiperf_command_is_an_argument_array(tmp_path):
    cmd = ap.build_command(
        "aiperf",
        model="m",
        url="http://127.0.0.1:1",
        tokenizer="tok",
        trace=tmp_path / "t",
        artifact_dir=tmp_path / "a",
        seed=2**40,
        request_timeout_s=5,
        force_output_length=True,
        goodput=ap.goodput_spec(500.0, None),
        workers_max=1,
        extra_args=[],
    )
    assert cmd[:2] == ["aiperf", "profile"] and "--fixed-schedule" in cmd
    assert cmd[cmd.index("--random-seed") + 1] == str(2**40 % 2**32)
    assert cmd[cmd.index("--goodput") + 1] == "time_to_first_token:500"


def test_sigterm_with_slow_in_flight_requests_stops_the_server_before_exit(project, demo_doc):
    """Audit M-1: TITAN used to join in-flight request threads (up to the request timeout + 30 s) before
    stopping its server, while the interrupted main thread waited only 20 s — so one SIGTERM could leave
    the server running. Cancellation now abandons in-flight requests and stops the server first."""
    from titan_inference.procs import identity_status

    doc = llama_doc(demo_doc, project)
    doc["backend"]["quality_check"] = {"enabled": False}
    doc["timeouts"] = {"startup_seconds": 30, "request_seconds": 90, "trial_seconds": 100}
    write_config(project / "configs" / "llama.yaml", doc)
    slow = {**os.environ, "FAKE_TOKEN_MS": "6000"}  # every request stays in flight for far longer than 20 s
    p = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "titan_inference.cli",
            "optimize",
            "--config",
            "configs/llama.yaml",
            "--output",
            "runs/s",
            "--no-report",
        ],
        cwd=project,
        env=slow,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    db = project / "runs" / "s" / "study.sqlite"
    pid = ticks = None
    try:
        deadline = time.monotonic() + 60
        while pid is None and time.monotonic() < deadline and p.poll() is None:
            time.sleep(0.1)
            row = query_while_starting(
                db,
                "SELECT pid, start_ticks FROM processes WHERE attempt_id IS NOT NULL AND status='running' "
                "AND purpose='llama-server'",
            )
            if row:
                pid, ticks = row
        assert pid, f"attempt server never registered (TITAN exit code {p.poll()})"
        time.sleep(3.0)  # warm-up requests are now in flight
        t0 = time.monotonic()
        p.send_signal(signal.SIGTERM)
        _, err = p.communicate(timeout=120)
        elapsed = time.monotonic() - t0
        assert p.returncode == 130, err
        assert identity_status(pid, ticks) != "alive_same", f"server outlived TITAN ({elapsed:.1f} s after SIGTERM)"
        with sqlite3.connect(db) as con:
            (status,) = con.execute(
                "SELECT status FROM processes WHERE pid=? AND start_ticks=?", (pid, ticks)
            ).fetchone()
        assert status == "terminated"
    finally:
        if p.poll() is None:
            p.kill()
        if pid and identity_status(pid, ticks) == "alive_same":
            os.kill(pid, signal.SIGKILL)
