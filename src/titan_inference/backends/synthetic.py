"""Synthetic backend: a seeded discrete-event simulation of a continuous-batching server.

Purpose: exercise the *real* study engine — orchestration, budgets, failure
handling, metrics, feasibility, recovery and reporting — without hardware.
Every observation it produces carries ``measurement_origin = "simulated"``.
It is not evidence about any inference engine, and a method "winning" on this
surface is not evidence that the method works on real systems.

Model (scenario ``constrained-serving-surface-v1``)
---------------------------------------------------
* Requests arrive at their scheduled offsets (the simulated client never lags).
* At most ``batch_cap`` sequences are active. New sequences are admitted only
  on iterations where ``iteration % scheduler_window == 0`` (or immediately
  when the engine is idle), which amortises prefill overhead at the price of
  admission delay — a genuine throughput/TTFT trade-off.
* Iteration time = step overhead + decode cost ``c·n^α`` for ``n`` decoding
  sequences + (prefill overhead + per-token prefill cost if anything was
  admitted), multiplied by log-normal jitter (``noise_sigma``).
* Admission requires KV room for prompt + maximum output; the engine refuses
  to start when ``batch_cap`` maximum-length sequences cannot fit
  (a *deterministic* failure, never retried).
* Requests that exceed ``timeouts.request_seconds`` end as ``timeout`` at their
  deadline; a small seeded fraction end as server ``failed`` errors.
"""

from __future__ import annotations

import math
import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from ..canonical import derive_seed
from ..config import SyntheticBackendConfig
from ..records import AttemptOutcome, RequestRecord
from ..workload import PlannedRequest
from . import SYNTHETIC_RULES
from .base import AttemptContext, Backend, BackendCapabilities


@dataclass(frozen=True)
class Scenario:
    name: str = "constrained-serving-surface-v1"
    step_overhead_s: float = 0.004
    decode_coeff_s: float = 0.0016
    decode_alpha: float = 0.8
    prefill_overhead_s: float = 0.08
    prefill_coeff_s: float = 0.00002
    startup_seconds: float = 4.0  # simulated engine start-up (reported, not slept)


SCENARIOS = {"constrained-serving-surface-v1": Scenario()}
_MAX_ITERATIONS = 5_000_000


def simulate(
    requests: tuple[PlannedRequest, ...] | list[PlannedRequest],
    *,
    batch_cap: int,
    scheduler_window: int,
    kv_capacity_tokens: int,
    request_timeout_s: float,
    rng: random.Random,
    noise_sigma: float,
    request_error_rate: float,
    scenario: Scenario,
) -> list[RequestRecord]:
    n = len(requests)
    if n == 0:
        return []
    arrival = [float(r.scheduled_offset_s or 0.0) for r in requests]
    order = sorted(range(n), key=lambda i: (arrival[i], i))
    need = [r.prompt_tokens + r.max_output_tokens for r in requests]
    target = [r.max_output_tokens for r in requests]
    errors = [rng.random() < request_error_rate for _ in range(n)]

    status: list[str | None] = [None] * n
    first: list[float | None] = [None] * n
    last: list[float | None] = [None] * n
    completed: list[float | None] = [None] * n
    generated = [0] * n
    err_msg: list[str | None] = [None] * n

    waiting: deque[int] = deque()
    active: list[int] = []
    kv_used = 0
    t = 0.0
    ai = 0
    it = 0
    done = 0

    def finish(i: int, st: str, at: float, msg: str | None = None) -> None:
        nonlocal done
        status[i] = st
        completed[i] = round(at, 9)
        err_msg[i] = msg
        done += 1

    while done < n:
        if it > _MAX_ITERATIONS:
            raise RuntimeError("simulation exceeded the iteration guard")
        if not active and not waiting:
            if ai >= n:
                break
            t = max(t, arrival[order[ai]])
        while ai < n and arrival[order[ai]] <= t + 1e-12:
            waiting.append(order[ai])
            ai += 1
        # FIFO queue: the head is always the oldest waiting request.
        while waiting and t - arrival[waiting[0]] >= request_timeout_s:
            i = waiting.popleft()
            finish(i, "timeout", arrival[i] + request_timeout_s, "request timeout while queued")
        admitted: list[int] = []
        if not active or it % scheduler_window == 0:
            while waiting and len(active) + len(admitted) < batch_cap:
                i = waiting[0]
                if kv_used + need[i] > kv_capacity_tokens:
                    break
                waiting.popleft()
                kv_used += need[i]
                admitted.append(i)
        decoding = len(active)
        if not admitted and not decoding:
            if ai < n:
                t = max(t, arrival[order[ai]])
                continue
            # Only queued requests that can never fit remain (guarded at start-up); time them out.
            while waiting:
                i = waiting.popleft()
                finish(i, "timeout", max(t, arrival[i] + request_timeout_s), "request could not be admitted")
            break
        dur = scenario.step_overhead_s
        if decoding:
            dur += scenario.decode_coeff_s * decoding**scenario.decode_alpha
        if admitted:
            dur += scenario.prefill_overhead_s + scenario.prefill_coeff_s * sum(
                requests[i].prompt_tokens for i in admitted
            )
        if noise_sigma > 0:
            dur *= math.exp(rng.gauss(0.0, noise_sigma))
        t = t + dur
        it += 1
        for i in active:
            generated[i] += 1
            last[i] = t
        for i in admitted:
            generated[i] = 1
            first[i] = t
            last[i] = t
        active.extend(admitted)
        still: list[int] = []
        for i in active:
            deadline = arrival[i] + request_timeout_s
            if t > deadline:
                if first[i] is not None and first[i] > deadline:  # type: ignore[operator]
                    first[i] = None
                    last[i] = None
                finish(i, "timeout", deadline, "request timeout during generation")
                kv_used -= need[i]
            elif generated[i] >= target[i]:
                if errors[i]:
                    finish(i, "failed", t, "simulated server error (HTTP 500)")
                else:
                    finish(i, "succeeded", t)
                kv_used -= need[i]
            else:
                still.append(i)
        active = still

    out: list[RequestRecord] = []
    for i, r in enumerate(requests):
        st = status[i] or "timeout"
        out.append(
            RequestRecord(
                request_id=r.request_id,
                status=st,
                component=r.component,
                scheduled_offset_s=arrival[i],
                issued_offset_s=arrival[i],
                first_content_offset_s=None if first[i] is None else round(first[i], 9),  # type: ignore[arg-type]
                last_content_offset_s=None if last[i] is None else round(last[i], 9),  # type: ignore[arg-type]
                completed_offset_s=completed[i]
                if completed[i] is not None
                else round(arrival[i] + request_timeout_s, 9),
                prompt_tokens_planned=r.prompt_tokens,
                prompt_tokens_observed=r.prompt_tokens,
                max_output_tokens=r.max_output_tokens,
                output_tokens=generated[i] if st == "succeeded" else (generated[i] or None),
                output_tokens_source="simulator",
                error=err_msg[i],
                token_timestamps=False,
            )
        )
    return out


class SyntheticBackend(Backend):
    kind = "synthetic"

    def __init__(self, cfg: SyntheticBackendConfig):
        self.cfg = cfg
        self.scenario = SCENARIOS[cfg.scenario]

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            kind="synthetic",
            measurement_origin="simulated",
            verification_level="integration_tested",
            controls_server=True,
            parameters=SYNTHETIC_RULES,
            max_context_tokens=self.cfg.max_context_tokens,
            notes=["simulated discrete-event surface; not a physical inference measurement"],
        )

    def preflight(self) -> list[str]:
        return [f"synthetic scenario {self.cfg.scenario} (no external dependencies)"]

    def evaluate(self, ctx: AttemptContext) -> AttemptOutcome:
        rng = random.Random(ctx.seed)
        cfg = self.cfg
        b = int(ctx.params["batch_cap"])
        w = int(ctx.params["scheduler_window"])
        effective = {
            "batch_cap": b,
            "scheduler_window": w,
            "kv_capacity_tokens": cfg.kv_capacity_tokens,
            "scenario": cfg.scenario,
        }
        env: dict[str, Any] = {
            "backend": "synthetic",
            "scenario": cfg.scenario,
            "hardware": None,
            "hardware_reason": "simulation: no physical hardware involved",
        }
        quality = {"status": "not_applicable", "reason": "the simulator produces timings, not generated content"}
        warnings = []
        if ctx.workload.warmup:
            warnings.append("synthetic backend has no warm-up effects; warmup requests were not simulated")

        if cfg.simulated_wall_seconds_per_attempt > 0:
            # Real wall-clock delay so interruption and timeout handling can be exercised end to end.
            if ctx.cancel_event.wait(cfg.simulated_wall_seconds_per_attempt):
                return AttemptOutcome(
                    execution_status="cancelled",
                    measurement_origin="simulated",
                    failure_class="unknown",
                    failure_message="cancelled during simulated execution",
                    environment=env,
                    quality=quality,
                )
        start = time.perf_counter()
        # Transient faults are drawn per launch (retry_index), so a retry can succeed; measurement noise is keyed
        # by the repetition seed so a successful retry reproduces the same simulated cohort.
        fault_rng = random.Random(derive_seed("transient", ctx.seed, ctx.retry_index))
        if fault_rng.random() < cfg.transient_startup_failure_rate:
            return AttemptOutcome(
                execution_status="failed",
                measurement_origin="simulated",
                failure_class="transient",
                failure_message="simulated transient readiness timeout during engine start-up",
                startup_seconds=self.scenario.startup_seconds,
                environment=env,
                quality=quality,
                effective_config=effective,
                effective_config_verified=False,
            )
        max_seq = max(r.prompt_tokens + r.max_output_tokens for r in ctx.workload.requests)
        if b * max_seq > cfg.kv_capacity_tokens:
            return AttemptOutcome(
                execution_status="failed",
                measurement_origin="simulated",
                failure_class="deterministic",
                failure_message=(
                    f"simulated start-up failure: KV capacity {cfg.kv_capacity_tokens} tokens cannot "
                    f"reserve batch_cap={b} sequences of up to {max_seq} tokens"
                ),
                startup_seconds=self.scenario.startup_seconds,
                environment=env,
                quality=quality,
                effective_config=effective,
                effective_config_verified=False,
            )
        records = simulate(
            ctx.workload.requests,
            batch_cap=b,
            scheduler_window=w,
            kv_capacity_tokens=cfg.kv_capacity_tokens,
            request_timeout_s=ctx.timeouts.request_seconds,
            rng=rng,
            noise_sigma=cfg.noise_sigma,
            request_error_rate=cfg.request_error_rate,
            scenario=self.scenario,
        )
        sim_wall = time.perf_counter() - start
        horizon = max((r.completed_offset_s or 0.0) for r in records) if records else 0.0
        env["simulator_wall_seconds"] = round(sim_wall, 6)
        return AttemptOutcome(
            execution_status="succeeded",
            measurement_origin="simulated",
            requests=records,
            startup_seconds=self.scenario.startup_seconds,
            warmup_seconds=0.0,
            measurement_seconds=round(horizon, 6),
            teardown_seconds=0.0,
            effective_config=effective,
            effective_config_verified=True,
            environment=env,
            quality=quality,
            warnings=warnings,
        )
