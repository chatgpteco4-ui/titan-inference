"""TITAN's native load generator: stdlib HTTP, one thread per in-flight streaming request.

Timing contract (see docs/methodology.md):
* the cohort origin ``t0`` is a ``time.perf_counter()`` reading taken when the cohort starts;
* ``issued`` is taken just before the connection is opened, so TTFT and end-to-end latency
  include the (loopback) TCP connect; latencies are measured from ``issued``, not from the
  scheduled time, and scheduling lag is reported separately;
* a *content chunk* is an SSE event whose first choice carries non-empty text;
  ``first``/``last`` content times are the arrival times of the first/last content chunk;
* ``completed`` is when ``[DONE]`` (or end of stream) is read;
* token counts come from the server's ``usage`` when present (``server_usage``),
  otherwise from counting content chunks (``client_token_count``);
* ``token_timestamps`` is True only when the number of content chunks equals the
  server-reported completion tokens, i.e. each chunk provably carried one token.

Open-loop arrivals are dispatched at their scheduled offsets; dispatch lag is
recorded (``issued - scheduled``) so a client that falls behind is visible.
"""

from __future__ import annotations

import http.client
import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..records import RequestRecord
from ..workload import PlannedRequest


@dataclass(frozen=True)
class EndpointTarget:
    host: str
    port: int
    model: str
    path: str = "/v1/completions"
    use_tls: bool = False
    # resolved from an environment variable by the caller; excluded from repr so it cannot leak into logs
    api_key: str | None = field(default=None, repr=False)

    def connection(self, timeout: float) -> http.client.HTTPConnection:
        cls = http.client.HTTPSConnection if self.use_tls else http.client.HTTPConnection
        return cls(self.host, self.port, timeout=max(0.05, timeout))


@dataclass
class CohortResult:
    records: list[RequestRecord]
    origin_wall_ns: int
    duration_s: float
    client: dict[str, Any] = field(default_factory=dict)


def _body(target: EndpointTarget, req: PlannedRequest, prompt: str, force: bool) -> bytes:
    body: dict[str, Any] = {
        "model": target.model,
        "prompt": prompt,
        "max_tokens": req.max_output_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,  # llama.cpp: no prompt cache reuse between requests (ignored elsewhere)
    }
    if force:
        body["ignore_eos"] = True
        body["min_tokens"] = req.max_output_tokens
    return json.dumps(body).encode("utf-8")


def one_request(
    target: EndpointTarget,
    req: PlannedRequest,
    prompt: str,
    *,
    t0: float,
    scheduled: float | None,
    timeout_s: float,
    force_output_length: bool,
    retain_chunks: bool,
) -> RequestRecord:
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if target.api_key:
        headers["Authorization"] = f"Bearer {target.api_key}"
    payload = _body(target, req, prompt, force_output_length)
    chunk_times: list[float] = []
    usage: dict[str, Any] | None = None
    done = False
    error: str | None = None
    status = "succeeded"
    issued = time.perf_counter()
    deadline = issued + timeout_s
    conn = target.connection(timeout_s)
    completed: float | None = None
    try:
        conn.request("POST", target.path, body=payload, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            body = resp.read(400).decode("utf-8", "replace")
            status, error = "failed", f"HTTP {resp.status}: {body}"
        else:
            while True:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise TimeoutError
                if conn.sock is not None:
                    conn.sock.settimeout(remaining)
                line = resp.readline()
                if not line:
                    break
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                now = time.perf_counter()
                obj = json.loads(data)
                if "error" in obj:
                    status, error = "failed", f"server error event: {str(obj['error'])[:300]}"
                    break
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    c0 = choices[0]
                    text = c0.get("text")
                    if text is None:
                        text = (c0.get("delta") or {}).get("content")
                    if text:
                        chunk_times.append(now)
            if status == "succeeded" and not done:
                status, error = "failed", "stream ended without [DONE]"
        completed = time.perf_counter()
    except TimeoutError:
        status, error = "timeout", f"request exceeded {timeout_s} s"
        completed = issued + timeout_s
        chunk_times = [t for t in chunk_times if t <= completed]
    except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
        status, error = "failed", f"{type(exc).__name__}: {exc}"[:300]
        completed = time.perf_counter()
    finally:
        conn.close()

    completion_tokens = usage.get("completion_tokens") if usage else None
    source: str | None
    if status == "succeeded":
        out_tokens = completion_tokens if completion_tokens is not None else len(chunk_times)
        source = "server_usage" if completion_tokens is not None else "client_token_count"
    else:
        out_tokens = len(chunk_times) or None
        source = "client_token_count" if chunk_times else None
    return RequestRecord(
        request_id=req.request_id,
        status=status,
        component=req.component,
        scheduled_offset_s=None if scheduled is None else round(scheduled, 9),
        issued_offset_s=round(issued - t0, 9),
        first_content_offset_s=round(chunk_times[0] - t0, 9) if chunk_times else None,
        last_content_offset_s=round(chunk_times[-1] - t0, 9) if chunk_times else None,
        completed_offset_s=round(completed - t0, 9) if completed is not None else None,
        prompt_tokens_planned=req.prompt_tokens,
        prompt_tokens_observed=(usage or {}).get("prompt_tokens"),
        max_output_tokens=req.max_output_tokens,
        output_tokens=out_tokens,
        output_tokens_source=source,
        error=error,
        token_timestamps=bool(completion_tokens is not None and len(chunk_times) == completion_tokens),
        content_chunks=len(chunk_times),
        chunk_offsets_s=[round(t - t0, 9) for t in chunk_times] if retain_chunks else None,
    )


def run_cohort(
    target: EndpointTarget,
    requests: list[PlannedRequest] | tuple[PlannedRequest, ...],
    prompt_for: Callable[[PlannedRequest], str],
    *,
    arrival_process: str,
    concurrency: int | None,
    request_timeout_s: float,
    force_output_length: bool,
    retain_chunks: bool,
    cancel_event: threading.Event,
    cpu_affinity: list[int] | None = None,
) -> CohortResult:
    """Execute one cohort and return a record for every planned request (never silently dropped)."""
    if cpu_affinity and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(cpu_affinity))  # inherited by the request threads started below
    results: dict[str, RequestRecord] = {}
    lock = threading.Lock()
    threads: list[threading.Thread] = []
    origin_wall_ns = time.time_ns()
    t0 = time.perf_counter()

    def worker(req: PlannedRequest, scheduled: float | None) -> None:
        rec = one_request(
            target,
            req,
            prompt_for(req),
            t0=t0,
            scheduled=scheduled,
            timeout_s=request_timeout_s,
            force_output_length=force_output_length,
            retain_chunks=retain_chunks,
        )
        with lock:
            results[req.request_id] = rec

    if arrival_process == "closed_loop":
        idx = {"next": 0}

        def lane() -> None:
            while not cancel_event.is_set():
                with lock:
                    i = idx["next"]
                    idx["next"] += 1
                if i >= len(requests):
                    return
                worker(requests[i], None)

        for _ in range(int(concurrency or 1)):
            th = threading.Thread(target=lane, daemon=True)
            th.start()
            threads.append(th)
    else:
        for req in requests:
            due = t0 + float(req.scheduled_offset_s or 0.0)
            while True:
                if cancel_event.is_set():
                    break
                delay = due - time.perf_counter()
                if delay <= 0:
                    break
                cancel_event.wait(min(delay, 0.05))
            if cancel_event.is_set():
                break
            th = threading.Thread(target=worker, args=(req, req.scheduled_offset_s), daemon=True)
            th.start()
            threads.append(th)
    for th in threads:
        # Interruptible: on cancellation stop waiting for in-flight requests at once, so that the
        # caller can stop the server (which ends those requests) instead of draining them first.
        deadline = time.perf_counter() + request_timeout_s + 30
        while th.is_alive() and not cancel_event.is_set():
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            th.join(timeout=min(0.1, remaining))
        if cancel_event.is_set():
            break
    duration = time.perf_counter() - t0
    records = []
    for req in requests:
        rec = results.get(req.request_id)
        if rec is None:
            # Planned but never sent (cancellation or a dispatcher stop): reported, not dropped.
            rec = RequestRecord(
                request_id=req.request_id,
                status="not_issued",
                component=req.component,
                scheduled_offset_s=req.scheduled_offset_s,
                prompt_tokens_planned=req.prompt_tokens,
                max_output_tokens=req.max_output_tokens,
                error="cancelled before issue" if cancel_event.is_set() else "never issued",
            )
        records.append(rec)
    return CohortResult(
        records=records,
        origin_wall_ns=origin_wall_ns,
        duration_s=duration,
        client={"kind": "native", "threads_started": len(threads), "cpu_affinity": cpu_affinity},
    )
