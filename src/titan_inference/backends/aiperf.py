"""AIPerf adapter: replay TITAN's exact workload with AIPerf and ingest its per-request export.

Verified against AIPerf 0.14.0 (``aiperf profile --help`` captured 2026-12-03; fixtures in
tests/fixtures/aiperf_0.14.0 come from real runs against a task-owned llama.cpp server).

* The planned cohort is written as a ``mooncake_trace`` (integer-millisecond timestamps,
  input/output lengths, one unique ``hash_id`` per request so no prefix is shared) and replayed
  with ``--fixed-schedule``. AIPerf synthesises prompt text of the requested token length
  with the configured tokenizer, so prompt *content* differs from the native generator's.
* ``--export-level records`` yields one JSON object per request. TITAN maps it to
  :class:`RequestRecord` with explicit unit checks; an unknown schema or unit raises a
  compatibility error instead of producing zeros.
* AIPerf does not export its schedule origin. TITAN reconstructs it as
  ``min(credit_issued_ns − scheduled_ns)``, so the earliest dispatch has zero lag by
  construction (reported lags are therefore lower bounds).
* AIPerf's own summary (including its goodput, computed with its own definition) is kept as
  a raw artifact and quoted separately as ``aiperf_original``; TITAN never relabels it.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from ..canonical import write_jsonl
from ..errors import BackendError, CapabilityError
from ..records import RequestRecord
from ..workload import PlannedRequest

VERIFIED_VERSIONS = ("0.14.0",)
_SESSION = re.compile(r"^session_(\d+)$")
_TIMEOUT_TYPES = {"TimeoutError", "asyncio.TimeoutError", "ReadTimeout", "ServerTimeoutError"}


def aiperf_version(executable: str) -> str:
    try:
        p = subprocess.run([executable, "--version"], capture_output=True, text=True, timeout=120, check=False)
    except OSError as exc:
        raise CapabilityError(f"AIPerf executable {executable!r} cannot be run: {exc}") from exc
    m = re.search(r"(\d+\.\d+\.\d+)", p.stdout + p.stderr)
    if p.returncode != 0 or not m:
        raise CapabilityError(f"could not determine the AIPerf version from {executable!r}")
    return m.group(1)


def write_trace(requests: list[PlannedRequest] | tuple[PlannedRequest, ...], path: Path) -> list[float]:
    """Write a mooncake trace; returns the millisecond-rounded schedule actually given to AIPerf (seconds)."""
    rows, schedule = [], []
    for i, r in enumerate(requests):
        if r.scheduled_offset_s is None:
            raise CapabilityError("the AIPerf adapter replays open-loop schedules only (closed_loop is unsupported)")
        ms = int(round(r.scheduled_offset_s * 1000.0))
        schedule.append(ms / 1000.0)
        rows.append(
            {
                "timestamp": ms,
                "input_length": r.prompt_tokens,
                "output_length": r.max_output_tokens,
                "hash_ids": [10_000_000 + i],
            }
        )
    write_jsonl(path, rows, compress=False)
    return schedule


def build_command(
    executable: str,
    *,
    model: str,
    url: str,
    tokenizer: str,
    trace: Path,
    artifact_dir: Path,
    seed: int,
    request_timeout_s: float,
    force_output_length: bool,
    goodput: str | None,
    workers_max: int | None,
    extra_args: list[str],
) -> list[str]:
    cmd = [
        executable,
        "profile",
        "--model",
        model,
        "--url",
        url,
        "--endpoint-type",
        "completions",
        "--streaming",
        "--tokenizer",
        tokenizer,
        "--custom-dataset-type",
        "mooncake_trace",
        "--input-file",
        str(trace),
        "--fixed-schedule",
        "--extra-inputs",
        "cache_prompt:false",
        "--extra-inputs",
        "temperature:0",
        "--export-level",
        "records",
        "--artifact-dir",
        str(artifact_dir),
        "--random-seed",
        str(seed % (2**32)),
        "--request-timeout-seconds",
        f"{request_timeout_s:g}",
        "--ui-type",
        "none",
    ]
    if force_output_length:
        cmd += ["--extra-inputs", "ignore_eos:true"]
    if goodput:
        cmd += ["--goodput", goodput]
    if workers_max:
        cmd += ["--workers-max", str(workers_max)]
    return cmd + list(extra_args)


def goodput_spec(ttft_ms: float | None, e2e_ms: float | None) -> str | None:
    parts = []
    if ttft_ms is not None:
        parts.append(f"time_to_first_token:{ttft_ms:g}")
    if e2e_ms is not None:
        parts.append(f"request_latency:{e2e_ms:g}")
    return " ".join(parts) or None


def _metric(m: dict[str, Any], name: str, unit: str, *, required: bool) -> Any:
    entry = m.get(name)
    if entry is None:
        if required:
            raise BackendError(f"AIPerf record lacks metric {name!r} (schema changed?)", failure_class="deterministic")
        return None
    if entry.get("unit") != unit:
        raise BackendError(
            f"AIPerf metric {name!r} has unit {entry.get('unit')!r}, expected {unit!r}", failure_class="deterministic"
        )
    return entry.get("value")


def parse_records(
    export: Path,
    planned: list[PlannedRequest] | tuple[PlannedRequest, ...],
    schedule_s: list[float],
    *,
    retain_chunks: bool,
) -> tuple[list[RequestRecord], dict[str, Any]]:
    """Map an AIPerf 0.14 ``profile_export.jsonl`` onto TITAN request records."""
    if not export.is_file():
        raise BackendError(f"AIPerf produced no per-request export at {export}", failure_class="unknown")
    raw: dict[int, dict[str, Any]] = {}
    for lineno, line in enumerate(export.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        obj = json.loads(line)
        md = obj.get("metadata")
        if not isinstance(md, dict):
            raise BackendError(
                f"{export.name}:{lineno}: missing metadata (unsupported schema)", failure_class="deterministic"
            )
        if md.get("benchmark_phase") != "profiling":
            continue  # warm-up records are not part of the measured cohort
        m = _SESSION.match(str(md.get("conversation_id")))
        if not m:
            raise BackendError(
                f"{export.name}:{lineno}: unexpected conversation_id {md.get('conversation_id')!r}",
                failure_class="deterministic",
            )
        idx = int(m.group(1))
        if idx in raw:
            raise BackendError(
                f"{export.name}: duplicate record for {md['conversation_id']}", failure_class="deterministic"
            )
        if idx >= len(planned):
            raise BackendError(f"{export.name}: record {idx} beyond the planned cohort", failure_class="deterministic")
        raw[idx] = obj
    if not raw:
        raise BackendError("AIPerf export contains no profiling records", failure_class="unknown")
    origin_ns = min(int(o["metadata"]["credit_issued_ns"]) - int(round(schedule_s[i] * 1e9)) for i, o in raw.items())

    def off(ns: int | None) -> float | None:
        return None if ns is None else round((int(ns) - origin_ns) / 1e9, 9)

    records: list[RequestRecord] = []
    stats = {"records": len(raw), "missing": 0, "latency_mismatch_ms_max": 0.0}
    for i, req in enumerate(planned):
        obj = raw.get(i)
        if obj is None:
            stats["missing"] += 1
            records.append(
                RequestRecord(
                    request_id=req.request_id,
                    status="not_issued",
                    component=req.component,
                    scheduled_offset_s=schedule_s[i],
                    prompt_tokens_planned=req.prompt_tokens,
                    max_output_tokens=req.max_output_tokens,
                    error="no AIPerf record",
                )
            )
            continue
        md, mets = obj["metadata"], obj.get("metrics") or {}
        issued = off(md.get("request_start_ns"))
        completed = off(md.get("request_end_ns"))
        base: dict[str, Any] = dict(
            request_id=req.request_id,
            component=req.component,
            scheduled_offset_s=schedule_s[i],
            issued_offset_s=issued,
            completed_offset_s=completed,
            prompt_tokens_planned=req.prompt_tokens,
            max_output_tokens=req.max_output_tokens,
        )
        if md.get("was_cancelled"):
            records.append(RequestRecord(status="cancelled", error="cancelled by AIPerf", **base))
            continue
        if obj.get("error"):
            etype = str(obj["error"].get("type"))
            st = "timeout" if etype in _TIMEOUT_TYPES else "failed"
            records.append(RequestRecord(status=st, error=f"{etype}: {obj['error'].get('message')}"[:300], **base))
            continue
        ttft_ms = _metric(mets, "time_to_first_token", "ms", required=True)
        latency_ms = _metric(mets, "request_latency", "ms", required=True)
        osl = _metric(mets, "output_sequence_length", "tokens", required=True)
        usage_out = _metric(mets, "usage_completion_tokens", "tokens", required=False)
        usage_in = _metric(mets, "usage_prompt_tokens", "tokens", required=False)
        icl = _metric(mets, "inter_chunk_latency", "ms", required=False) or []
        first = round(issued + ttft_ms / 1000.0, 9)
        chunk_offsets = [first]
        for gap in icl:
            chunk_offsets.append(round(chunk_offsets[-1] + gap / 1000.0, 9))
        mismatch = abs((issued + latency_ms / 1000.0) - completed) * 1000.0
        stats["latency_mismatch_ms_max"] = max(stats["latency_mismatch_ms_max"], round(mismatch, 6))
        tokens = int(usage_out) if usage_out is not None else int(osl)
        records.append(
            RequestRecord(
                status="succeeded",
                first_content_offset_s=first,
                last_content_offset_s=min(chunk_offsets[-1], completed),
                prompt_tokens_observed=None if usage_in is None else int(usage_in),
                output_tokens=tokens,
                output_tokens_source="server_usage" if usage_out is not None else "tool_export",
                token_timestamps=bool(usage_out is not None and len(chunk_offsets) == int(usage_out)),
                content_chunks=len(chunk_offsets),
                chunk_offsets_s=chunk_offsets if retain_chunks else None,
                **base,
            )
        )
    return records, stats


def original_summary(summary_path: Path) -> dict[str, Any] | None:
    """Quote a few of AIPerf's own summary metrics verbatim (their definitions, their names)."""
    if not summary_path.is_file():
        return None
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    keys = (
        "aiperf_version",
        "goodput",
        "good_request_count",
        "good_request_fraction",
        "request_throughput",
        "request_count",
        "benchmark_duration",
        "request_error_rate",
        "replay_sched_lag_p50",
        "replay_sched_lag_p99",
        "replay_sched_degraded",
    )
    out: dict[str, Any] = {k: s.get(k) for k in keys if k in s}
    ttft = s.get("time_to_first_token") or {}
    out["time_to_first_token"] = {k: ttft.get(k) for k in ("unit", "avg", "p50", "p95", "p99")}
    return out
