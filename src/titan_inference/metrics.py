"""Metric definitions. Units and denominators are part of the public contract.

Definitions (see docs/methodology.md for the full rationale)
------------------------------------------------------------
For one measurement cohort:

* ``N_scheduled`` – requests planned by the load generator (all records).
* ``N_issued``    – requests actually sent. Scheduled-but-unsent requests are
  reported separately and are *not* silently dropped.
* ``q_i``         – 1 when issued request *i* succeeded **and** satisfied every
  configured per-request SLO (inclusive bounds), else 0.
* ``T``           – finite-cohort full-drain duration: from the first issue to
  the last terminal event (completion, failure or timeout) of any issued
  request (and never before the last issue). Slow or timed-out requests extend
  ``T``; they are never truncated to improve the denominator.

    request_goodput            = sum(q_i) / T                       [requests/s]
    issued_request_attainment  = sum(q_i) / N_issued                [fraction]
    offered_request_attainment = sum(q_i) / N_scheduled             [fraction]
    request_throughput         = N_succeeded / T                    [requests/s]
    output_token_throughput    = sum(tokens_i, succeeded) / T       [tokens/s]
    qualified_token_goodput    = sum(q_i * tokens_i) / T            [tokens/s]

Latencies are measured from the issue time (the declared request-origin event):

* TTFT = first content − issue; E2E = completion − issue (succeeded only).
* TPOT = (last content − first content) / (output_tokens − 1), only when a
  request produced at least two tokens.
* ITL is reported only when every chunk is known to carry exactly one token;
  chunk gaps are otherwise a *chunk-level proxy* and are labelled as such.

Quantiles use the nearest-rank method (Hyndman–Fan type 1): the ⌈p·n⌉-th
smallest value. It never interpolates, is defined for every n ≥ 1, and handles
censored (+∞) observations. With n < 20 the p95 *is* the maximum; reports say so.

Tail constraints use the *failure-censored* distribution: every issued request
contributes its latency if it succeeded and +∞ otherwise, so failures cannot
make a tail look better by disappearing.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .config import OBJECTIVES, Constraints, RequestSLOs
from .errors import MetricError
from .records import RequestRecord, validate_request_records

QUANTILES = (0.5, 0.9, 0.95, 0.99)
# Latency comparisons happen at nanosecond resolution so binary floating point
# cannot move a value across an inclusive SLO boundary.
_ROUND = 9
# Cap used when an infinite (censored) violation must be fed to an optimiser.
VIOLATION_CAP = 1e6


def nearest_rank(sorted_values: Sequence[float], p: float) -> float:
    """Return the ⌈p·n⌉-th smallest value (1-indexed) of an ascending sequence."""
    n = len(sorted_values)
    if n == 0:
        raise MetricError("quantile of an empty sample is undefined")
    if not (0.0 < p <= 1.0):
        raise ValueError(f"quantile level must be in (0, 1], got {p}")
    k = math.ceil(Fraction(repr(p)) * n)  # exact rational arithmetic: 0.95*20 is exactly 19
    k = min(max(k, 1), n)
    return sorted_values[k - 1]


def _round(x: float) -> float:
    return round(x, _ROUND)


@dataclass(frozen=True)
class RequestLatency:
    ttft_s: float | None
    e2e_s: float | None
    tpot_s: float | None


def request_latency(r: RequestRecord) -> RequestLatency:
    ttft = None
    if r.issued_offset_s is not None and r.first_content_offset_s is not None:
        ttft = _round(r.first_content_offset_s - r.issued_offset_s)
    e2e = None
    if r.status == "succeeded" and r.issued_offset_s is not None and r.completed_offset_s is not None:
        e2e = _round(r.completed_offset_s - r.issued_offset_s)
    tpot = None
    if (
        r.status == "succeeded"
        and r.output_tokens is not None
        and r.output_tokens >= 2
        and r.first_content_offset_s is not None
    ):
        last = r.last_content_offset_s if r.last_content_offset_s is not None else r.completed_offset_s
        if last is not None:
            tpot = round((last - r.first_content_offset_s) / (r.output_tokens - 1), 12)
    return RequestLatency(ttft, e2e, tpot)


def qualifies(r: RequestRecord, slos: RequestSLOs) -> tuple[bool, list[str]]:
    """Per-request SLO rule: succeeded and every configured bound holds (bounds are inclusive)."""
    if r.status != "succeeded":
        return False, [f"status:{r.status}"]
    lat = request_latency(r)
    reasons: list[str] = []
    if slos.ttft_ms is not None:
        limit = _round(slos.ttft_ms.maximum / 1000.0)
        if lat.ttft_s is None:
            reasons.append("ttft:no_content")
        elif lat.ttft_s > limit:
            reasons.append("ttft")
    if slos.end_to_end_ms is not None:
        limit = _round(slos.end_to_end_ms.maximum / 1000.0)
        if lat.e2e_s is None or lat.e2e_s > limit:
            reasons.append("end_to_end")
    if slos.tpot_ms is not None and lat.tpot_s is not None:
        # TPOT applies only to requests with >= 2 output tokens (otherwise it is undefined).
        if lat.tpot_s > _round(slos.tpot_ms.maximum / 1000.0):
            reasons.append("tpot")
    return (not reasons), reasons


def summarize_latency(values_s: Iterable[float], censored: int = 0) -> dict[str, Any]:
    """Quantile summary in milliseconds. ``censored`` observations are treated as +∞."""
    finite = sorted(v for v in values_s)
    n = len(finite) + censored
    out: dict[str, Any] = {"n": n, "censored": censored, "method": "nearest_rank"}
    if n == 0:
        out["available"] = False
        return out
    full = finite + [math.inf] * censored
    out["available"] = True
    for p in QUANTILES:
        v = nearest_rank(full, p)
        key = f"p{int(round(p * 100))}_ms"
        out[key] = None if math.isinf(v) else round(v * 1000.0, 6)
        out[f"{key}_censored"] = math.isinf(v)
    out["max_ms"] = None if censored else (round(finite[-1] * 1000.0, 6) if finite else None)
    out["mean_ms"] = round(sum(finite) / len(finite) * 1000.0, 6) if (finite and not censored) else None
    notes = []
    if n < 20:
        notes.append(f"n={n} < 20: nearest-rank p95 equals the largest observation")
    if n < 100:
        notes.append(f"n={n} < 100: nearest-rank p99 equals the largest observation")
    out["notes"] = notes
    return out


def _gaps(offsets: Sequence[float]) -> list[float]:
    return [_round(b - a) for a, b in zip(offsets, offsets[1:], strict=False)]


def cohort_metrics(
    records: Sequence[RequestRecord],
    slos: RequestSLOs,
    *,
    max_client_lag_ms: float | None = None,
) -> dict[str, Any]:
    """Compute every cohort metric from raw request records (the only input)."""
    problems = validate_request_records(list(records))
    if problems:
        raise MetricError("request records cannot support metrics", details=problems[:25])

    scheduled = list(records)
    issued = [r for r in scheduled if r.status != "not_issued"]
    succeeded = [r for r in issued if r.status == "succeeded"]
    qual_flags = {r.request_id: qualifies(r, slos) for r in issued}
    qualified = [r for r in succeeded if qual_flags[r.request_id][0]]
    counts = {
        "scheduled": len(scheduled),
        "issued": len(issued),
        "not_issued": len(scheduled) - len(issued),
        "succeeded": len(succeeded),
        "failed": sum(1 for r in issued if r.status == "failed"),
        "timeout": sum(1 for r in issued if r.status == "timeout"),
        "cancelled": sum(1 for r in issued if r.status == "cancelled"),
        "qualified": len(qualified),
    }
    reasons: dict[str, int] = {}
    for r in issued:
        ok, why = qual_flags[r.request_id]
        for w in why:
            reasons[w] = reasons.get(w, 0) + 1

    out: dict[str, Any] = {
        "definitions_version": 1,
        "duration_policy": "finite_cohort_full_drain",
        "latency_origin": "issued",
        "counts": counts,
        "disqualification_reasons": dict(sorted(reasons.items())),
        "warnings": [],
    }
    if not issued:
        out["timing"] = None
        out["rates"] = {
            k: None
            for k in ("request_goodput", "request_throughput", "output_token_throughput", "qualified_token_goodput")
        }
        out["fractions"] = {
            "issued_request_attainment": None,
            "offered_request_attainment": 0.0 if scheduled else None,
            "failure_rate": None,
        }
        out["unavailable_reason"] = "no requests were issued"
        out["latency"] = {}
        return out

    issue_times = [t for t in (r.issued_offset_s for r in issued) if t is not None]  # all of them (validated)
    start = min(issue_times)
    last_issue = max(issue_times)
    terminals = [t for t in (r.completed_offset_s for r in issued) if t is not None]
    if counts["cancelled"]:
        out["warnings"].append(f"{counts['cancelled']} request(s) were cancelled without a terminal time")
    # T covers every issue: a cancelled request without a terminal time cannot end the cohort before
    # it was even sent (that would make the drain negative and shrink the denominator).
    end = max([*terminals, last_issue])
    duration = _round(end - start)
    out["timing"] = {
        "cohort_start_offset_s": start,
        "last_issue_offset_s": last_issue,
        "cohort_end_offset_s": end,
        "measurement_duration_s": duration,
        "offering_duration_s": _round(last_issue - start),
        "drain_duration_s": _round(end - last_issue),
    }
    tokens = sum(int(r.output_tokens or 0) for r in succeeded)
    q_tokens = sum(int(r.output_tokens or 0) for r in qualified)
    if duration <= 0:
        out["rates"] = {
            k: None
            for k in ("request_goodput", "request_throughput", "output_token_throughput", "qualified_token_goodput")
        }
        out["unavailable_reason"] = "zero measurement duration"
    else:
        out["rates"] = {
            "request_goodput": len(qualified) / duration,
            "request_throughput": len(succeeded) / duration,
            "output_token_throughput": tokens / duration,
            "qualified_token_goodput": q_tokens / duration,
        }
    out["fractions"] = {
        "issued_request_attainment": len(qualified) / len(issued),
        "offered_request_attainment": len(qualified) / len(scheduled),
        "failure_rate": (len(issued) - len(succeeded)) / len(issued),
    }
    out["tokens"] = {
        "succeeded_output_tokens": tokens,
        "qualified_output_tokens": q_tokens,
        "sources": _count(r.output_tokens_source for r in succeeded),
    }

    lat = {r.request_id: request_latency(r) for r in issued}
    succ_lat = [lat[r.request_id] for r in succeeded]
    out["latency"] = {
        "ttft_conditional_on_success": summarize_latency(v.ttft_s for v in succ_lat if v.ttft_s is not None),
        "end_to_end_conditional_on_success": summarize_latency(v.e2e_s for v in succ_lat if v.e2e_s is not None),
        "tpot_conditional_on_success": summarize_latency(v.tpot_s for v in succ_lat if v.tpot_s is not None),
        "ttft_failure_censored": _censored(issued, lat, "ttft_s"),
        "end_to_end_failure_censored": _censored(issued, lat, "e2e_s"),
    }
    out["latency"]["itl"], out["latency"]["inter_chunk_gap_proxy"] = _itl(succeeded)

    lags = [
        _round(i - s) * 1000.0
        for i, s in ((r.issued_offset_s, r.scheduled_offset_s) for r in issued)
        if i is not None and s is not None
    ]
    if lags:
        slag = sorted(lags)
        out["client_scheduling_lag_ms"] = {
            "n": len(slag),
            "p95": round(nearest_rank(slag, 0.95), 6),
            "max": round(slag[-1], 6),
        }
        if max_client_lag_ms is not None and slag[-1] > max_client_lag_ms:
            out["warnings"].append(
                f"load generator fell behind schedule by up to {slag[-1]:.1f} ms (> {max_client_lag_ms} ms): "
                "the offered load was not maintained; do not attribute this to the server"
            )
    return out


def _count(values: Iterable[Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        key = str(v)
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def _censored(issued: Sequence[RequestRecord], lat: dict[str, RequestLatency], attr: str) -> dict[str, Any]:
    finite = []
    censored = 0
    for r in issued:
        v = getattr(lat[r.request_id], attr)
        if r.status == "succeeded" and v is not None:
            finite.append(v)
        else:
            censored += 1
    return summarize_latency(finite, censored=censored)


def _itl(succeeded: Sequence[RequestRecord]) -> tuple[dict[str, Any], dict[str, Any]]:
    multi = [r for r in succeeded if (r.output_tokens or 0) >= 2]
    if not multi:
        return (
            {"available": False, "reason": "no request produced two or more tokens"},
            {"available": False, "reason": "no multi-token requests"},
        )
    have_chunks = all(r.chunk_offsets_s is not None for r in multi)
    if not have_chunks:
        reason = "chunk timestamps were not retained (measurement.retain_chunk_timestamps: false)"
        return {"available": False, "reason": reason}, {"available": False, "reason": reason}
    gaps = [g for r in multi for g in _gaps(r.chunk_offsets_s or [])]
    proxy = summarize_latency(gaps)
    proxy["label"] = "inter-chunk gap (chunk-level proxy; a chunk may carry zero, one or several tokens)"
    if all(r.token_timestamps for r in multi):
        itl = summarize_latency(gaps)
        itl["label"] = "inter-token latency (every chunk verified to carry exactly one token)"
        return itl, proxy
    return (
        {"available": False, "reason": "chunks are not verified to carry exactly one token; ITL would be invented"},
        proxy,
    )


# --------------------------------------------------------------------------- candidate level
def objective_value(aggregate: dict[str, Any], objective: str) -> float | None:
    return (aggregate.get("pooled") or {}).get(objective)


def _constraint(value: float | None, censored: bool, limit: float, kind: str) -> dict[str, Any]:
    if value is None:
        return {
            "value": None,
            "censored": censored,
            "limit": limit,
            "satisfied": False,
            "normalized_violation": VIOLATION_CAP if censored else None,
        }
    if kind == "upper":
        viol = (value - limit) / limit
        sat = round(value, _ROUND) <= round(limit, _ROUND)
    else:
        viol = (limit - value) / limit
        sat = round(value, _ROUND) >= round(limit, _ROUND)
    return {
        "value": value,
        "censored": False,
        "limit": limit,
        "satisfied": sat,
        "normalized_violation": min(viol, VIOLATION_CAP),
    }


def aggregate_candidate(
    repetitions: Sequence[Sequence[RequestRecord]],
    slos: RequestSLOs,
    constraints: Constraints,
    *,
    executed_all: bool,
    required_repetitions: int,
) -> dict[str, Any]:
    """Pool repetitions into one candidate observation (time-weighted, pooled tails).

    Feasibility rule ``all_repetitions_executed_and_pooled_constraints``: every
    required repetition must have executed, and the pooled metrics must satisfy
    every constraint. Failed repetitions are never dropped to keep a lucky one.
    """
    per_rep = [cohort_metrics(recs, slos) for recs in repetitions]
    sums = {"qualified": 0, "succeeded": 0, "issued": 0, "scheduled": 0, "tokens": 0, "q_tokens": 0}
    duration = 0.0
    duration_ok = True
    for m in per_rep:
        c = m["counts"]
        sums["qualified"] += c["qualified"]
        sums["succeeded"] += c["succeeded"]
        sums["issued"] += c["issued"]
        sums["scheduled"] += c["scheduled"]
        tok = m.get("tokens") or {}
        sums["tokens"] += tok.get("succeeded_output_tokens", 0)
        sums["q_tokens"] += tok.get("qualified_output_tokens", 0)
        if m.get("timing") is None or (m["timing"]["measurement_duration_s"] or 0) <= 0:
            duration_ok = False
        else:
            duration += m["timing"]["measurement_duration_s"]

    pooled: dict[str, Any] = {}
    if duration_ok and repetitions and duration > 0:
        pooled.update(
            {
                "request_goodput": sums["qualified"] / duration,
                "request_throughput": sums["succeeded"] / duration,
                "output_token_throughput": sums["tokens"] / duration,
                "qualified_token_goodput": sums["q_tokens"] / duration,
            }
        )
    else:
        pooled.update({k: None for k in OBJECTIVES})
    pooled["issued_request_attainment"] = sums["qualified"] / sums["issued"] if sums["issued"] else None
    pooled["failure_rate"] = (sums["issued"] - sums["succeeded"]) / sums["issued"] if sums["issued"] else None
    pooled["measurement_duration_s"] = duration if duration_ok else None
    pooled["counts"] = sums

    all_issued = [r for recs in repetitions for r in recs if r.status != "not_issued"]
    all_succ = [r for r in all_issued if r.status == "succeeded"]
    lat = {(i, r.request_id): request_latency(r) for i, recs in enumerate(repetitions) for r in recs}
    ttft_f, e2e_f, tpot_f = [], [], []
    cens = 0
    for i, recs in enumerate(repetitions):
        for r in recs:
            if r.status == "not_issued":
                continue
            lv = lat[(i, r.request_id)]
            if r.status == "succeeded":
                if lv.ttft_s is not None:
                    ttft_f.append(lv.ttft_s)
                if lv.e2e_s is not None:
                    e2e_f.append(lv.e2e_s)
                if lv.tpot_s is not None:
                    tpot_f.append(lv.tpot_s)
            else:
                cens += 1
    no_content_succ = sum(
        1
        for i, recs in enumerate(repetitions)
        for r in recs
        if r.status == "succeeded" and lat[(i, r.request_id)].ttft_s is None
    )
    pooled_lat = {
        "ttft_failure_censored": summarize_latency(ttft_f, censored=cens + no_content_succ),
        "end_to_end_failure_censored": summarize_latency(e2e_f, censored=cens),
        "tpot_conditional_on_success": summarize_latency(tpot_f),
    }
    pooled["latency"] = pooled_lat

    evals: dict[str, Any] = {}
    if constraints.p95_ttft_ms is not None:
        s = pooled_lat["ttft_failure_censored"]
        evals["p95_ttft_ms"] = _constraint(
            s.get("p95_ms"), bool(s.get("p95_ms_censored")), constraints.p95_ttft_ms.maximum, "upper"
        )
    if constraints.p95_end_to_end_ms is not None:
        s = pooled_lat["end_to_end_failure_censored"]
        evals["p95_end_to_end_ms"] = _constraint(
            s.get("p95_ms"), bool(s.get("p95_ms_censored")), constraints.p95_end_to_end_ms.maximum, "upper"
        )
    if constraints.p95_tpot_ms is not None:
        s = pooled_lat["tpot_conditional_on_success"]
        evals["p95_tpot_ms"] = _constraint(s.get("p95_ms"), False, constraints.p95_tpot_ms.maximum, "upper")
    if constraints.issued_request_attainment is not None:
        evals["issued_request_attainment"] = _constraint(
            pooled["issued_request_attainment"], False, constraints.issued_request_attainment.minimum, "lower"
        )
    if constraints.max_failure_rate is not None:
        v = pooled["failure_rate"]
        lim = constraints.max_failure_rate.maximum
        evals["max_failure_rate"] = (
            {
                "value": v,
                "censored": False,
                "limit": lim,
                "satisfied": v <= lim,
                "normalized_violation": min(v - lim, VIOLATION_CAP),
            }
            if v is not None
            else _constraint(None, False, lim, "upper")
        )

    executed = executed_all and len(repetitions) >= required_repetitions
    # A scheduled request that was never issued means the declared load was not delivered: the
    # repetition does not measure the protocol, so it can support neither feasibility nor infeasibility.
    # (Issued attainment and tails exclude unsent requests by definition; this gate stops them from
    # quietly improving a verdict.)
    unsent = sum(1 for recs in repetitions for r in recs if r.status == "not_issued")
    notes: list[str] = []
    if unsent:
        notes.append(f"{unsent} scheduled request(s) were never issued: the declared load was not delivered")
    if not executed or unsent or any(pooled.get(k) is None for k in OBJECTIVES):
        feasibility = "unknown"
    elif all(e["satisfied"] for e in evals.values()):
        feasibility = "feasible"
    else:
        feasibility = "infeasible"
    return {
        "aggregation": "time_weighted_pooled",
        "tail_pooling": "pooled_failure_censored",
        "feasibility_rule": "all_repetitions_executed_and_pooled_constraints",
        "repetitions_executed": len(repetitions),
        "repetitions_required": required_repetitions,
        "executed_all": executed,
        "pooled": pooled,
        "constraints": evals,
        "feasibility": feasibility,
        "feasibility_notes": notes,
        "per_repetition": [
            {
                **{k: (m.get("rates") or {}).get(k) for k in OBJECTIVES},
                "issued_request_attainment": (m.get("fractions") or {}).get("issued_request_attainment"),
                "p95_ttft_ms_censored": ((m.get("latency") or {}).get("ttft_failure_censored") or {}).get("p95_ms"),
                "measurement_duration_s": (m.get("timing") or {}).get("measurement_duration_s"),
                "counts": m["counts"],
            }
            for m in per_rep
        ],
        "all_issued": len(all_issued),
        "all_succeeded": len(all_succ),
    }


def constraint_vector(aggregate: dict[str, Any]) -> list[float]:
    """Normalised violations for optimisers (<= 0 feasible). Censored/unknown map to the cap."""
    vec = []
    for name in sorted(aggregate.get("constraints") or {}):
        e = aggregate["constraints"][name]
        v = e.get("normalized_violation")
        vec.append(VIOLATION_CAP if v is None else float(v))
    return vec
