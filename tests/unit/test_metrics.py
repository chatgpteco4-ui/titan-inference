"""Metric definitions checked against hand-calculated oracles (expected values derived independently)."""

from __future__ import annotations

import math

import pytest

from titan_inference.config import AttainmentBound, Constraints, RequestSLOs, UpperBound
from titan_inference.errors import MetricError
from titan_inference.metrics import aggregate_candidate, cohort_metrics, nearest_rank, qualifies
from titan_inference.records import RequestRecord

SLOS = RequestSLOs(ttft_ms=UpperBound(maximum=500.0), end_to_end_ms=UpperBound(maximum=8000.0))


def ok(rid, issued, first, done, tokens, **kw):
    return RequestRecord(
        request_id=rid,
        status="succeeded",
        scheduled_offset_s=issued,
        issued_offset_s=issued,
        first_content_offset_s=first,
        last_content_offset_s=done,
        completed_offset_s=done,
        output_tokens=tokens,
        output_tokens_source="simulator",
        **kw,
    )


def brief_cohort():
    """The brief's worked example: 6 scheduled, 5 issued, 4 succeeded, 3 qualified, T = 10 s."""
    return [
        ok("r1", 0.0, 0.1, 2.0, 10),  # qualifies
        ok("r2", 1.0, 1.2, 4.0, 20),  # qualifies
        ok("r3", 2.0, 2.9, 6.0, 30),  # TTFT 0.9 s > 0.5 s: succeeded but violates the SLO
        ok("r4", 3.0, 3.1, 10.0, 40),  # qualifies (E2E 7 s <= 8 s); last terminal event at t = 10 s
        RequestRecord(
            request_id="r5",
            status="failed",
            scheduled_offset_s=4.0,
            issued_offset_s=4.0,
            completed_offset_s=5.0,
            error="HTTP 500",
        ),
        RequestRecord(request_id="r6", status="not_issued", scheduled_offset_s=5.0),
    ]


def test_brief_oracle_values():
    m = cohort_metrics(brief_cohort(), SLOS)
    assert m["counts"] == {
        "scheduled": 6,
        "issued": 5,
        "not_issued": 1,
        "succeeded": 4,
        "failed": 1,
        "timeout": 0,
        "cancelled": 0,
        "qualified": 3,
    }
    assert m["timing"]["measurement_duration_s"] == 10.0
    assert m["rates"]["request_goodput"] == pytest.approx(0.3)
    assert m["fractions"]["issued_request_attainment"] == pytest.approx(0.6)
    assert m["rates"]["request_throughput"] == pytest.approx(0.4)
    assert m["rates"]["output_token_throughput"] == pytest.approx(10.0)
    assert m["rates"]["qualified_token_goodput"] == pytest.approx(7.0)
    assert m["fractions"]["offered_request_attainment"] == pytest.approx(0.5)
    assert m["disqualification_reasons"] == {"status:failed": 1, "ttft": 1}


def test_inclusive_boundary_and_just_above():
    exact = ok("a", 1.0, 1.5, 2.0, 5)  # TTFT exactly 500 ms
    above = ok("b", 1.0, 1.500000002, 2.0, 5)  # 500.000002 ms
    assert qualifies(exact, SLOS)[0] is True
    assert qualifies(above, SLOS) == (False, ["ttft"])


def test_failures_and_timeouts_stay_in_denominator_and_extend_duration():
    recs = [
        ok("a", 0.0, 0.1, 1.0, 4),
        RequestRecord(
            request_id="t", status="timeout", issued_offset_s=0.5, completed_offset_s=15.5, error="request timeout"
        ),
    ]
    m = cohort_metrics(recs, SLOS)
    assert m["timing"]["measurement_duration_s"] == 15.5  # the timeout is not truncated away
    assert m["fractions"]["issued_request_attainment"] == 0.5
    assert m["rates"]["request_goodput"] == pytest.approx(1 / 15.5)
    assert m["latency"]["ttft_conditional_on_success"]["n"] == 1
    cens = m["latency"]["ttft_failure_censored"]
    assert cens["n"] == 2 and cens["censored"] == 1 and cens["p95_ms"] is None and cens["p95_ms_censored"]


def test_cancelled_last_request_cannot_end_the_cohort_before_its_issue():
    # A request cancelled without a terminal time was still sent at t = 3 s: T must cover it, so the
    # drain is never negative and the denominator is not shortened by the missing terminal event.
    recs = [
        ok("a", 0.0, 0.1, 1.0, 4),
        RequestRecord(request_id="c", status="cancelled", issued_offset_s=3.0),
    ]
    m = cohort_metrics(recs, SLOS)
    assert m["timing"]["measurement_duration_s"] == 3.0
    assert m["timing"]["drain_duration_s"] == 0.0
    assert m["rates"]["request_goodput"] == pytest.approx(1 / 3.0)
    assert m["fractions"]["issued_request_attainment"] == 0.5
    assert any("cancelled" in w for w in m["warnings"])


def test_single_token_and_empty_outputs():
    single = ok("s", 0.0, 0.2, 0.2, 1)
    empty = RequestRecord(
        request_id="e",
        status="succeeded",
        issued_offset_s=0.0,
        completed_offset_s=0.3,
        output_tokens=0,
        output_tokens_source="server_usage",
    )
    tpot_slos = RequestSLOs(ttft_ms=UpperBound(maximum=500.0), tpot_ms=UpperBound(maximum=1.0))
    assert qualifies(single, tpot_slos)[0] is True  # TPOT undefined for one token: not applicable
    assert qualifies(empty, tpot_slos) == (False, ["ttft:no_content"])
    m = cohort_metrics([single, empty], tpot_slos)
    assert m["latency"]["tpot_conditional_on_success"]["n"] == 0  # no division by zero, no invented zero


def test_itl_requires_token_level_timestamps():
    chunks = ok("c", 0.0, 0.1, 0.4, 4, chunk_offsets_s=[0.1, 0.2, 0.4], content_chunks=3, token_timestamps=False)
    m = cohort_metrics([chunks], SLOS)
    assert m["latency"]["itl"]["available"] is False
    assert "invented" in m["latency"]["itl"]["reason"]
    assert m["latency"]["inter_chunk_gap_proxy"]["available"] is True
    tokens = ok("k", 0.0, 0.1, 0.4, 3, chunk_offsets_s=[0.1, 0.2, 0.4], content_chunks=3, token_timestamps=True)
    m2 = cohort_metrics([tokens], SLOS)
    assert m2["latency"]["itl"]["available"] is True
    assert m2["latency"]["itl"]["p50_ms"] == pytest.approx(100.0)
    no_chunks = cohort_metrics([ok("n", 0.0, 0.1, 0.4, 4)], SLOS)
    assert no_chunks["latency"]["itl"]["available"] is False


def test_empty_and_zero_duration_cohorts_are_unavailable_not_zero():
    m = cohort_metrics([RequestRecord(request_id="x", status="not_issued", scheduled_offset_s=0.0)], SLOS)
    assert m["rates"]["request_goodput"] is None and m["unavailable_reason"] == "no requests were issued"
    z = cohort_metrics([ok("z", 1.0, 1.0, 1.0, 1)], SLOS)
    assert z["rates"]["request_goodput"] is None and z["unavailable_reason"] == "zero measurement duration"


@pytest.mark.parametrize(
    "bad",
    [
        {"first_content_offset_s": float("nan")},
        {"completed_offset_s": float("inf")},
        {"first_content_offset_s": -0.5},  # first content before issue
        {"completed_offset_s": -1.0},  # completes before issue
        {"output_tokens": -3},
        {"issued_offset_s": None},
    ],
)
def test_malformed_records_fail_explicitly(bad):
    base = dict(
        request_id="m",
        status="succeeded",
        issued_offset_s=0.0,
        first_content_offset_s=0.1,
        last_content_offset_s=0.2,
        completed_offset_s=0.2,
        output_tokens=2,
    )
    base.update(bad)
    with pytest.raises(MetricError):
        cohort_metrics([RequestRecord(**base)], SLOS)


def test_duplicate_request_ids_rejected():
    with pytest.raises(MetricError):
        cohort_metrics([ok("d", 0.0, 0.1, 0.2, 2), ok("d", 0.5, 0.6, 0.7, 2)], SLOS)


def test_nearest_rank_definition():
    xs = list(range(1, 21))
    assert nearest_rank(xs, 0.95) == 19  # ceil(0.95*20) = 19 exactly (no float artefact)
    assert nearest_rank(list(range(1, 101)), 0.95) == 95
    assert nearest_rank([1, 2, 3, 4], 0.5) == 2
    assert nearest_rank([3.0], 0.99) == 3.0
    assert nearest_rank([1, 2, math.inf], 0.9) == math.inf
    with pytest.raises(MetricError):
        nearest_rank([], 0.5)


def test_pooled_tail_is_not_an_average_of_tails():
    rep_a = [ok(f"a{i}", 0.0, 0.010 * (i + 1), 1.0, 2) for i in range(20)]  # TTFT 10..200 ms
    rep_b = [ok(f"b{i}", 0.0, 0.010 * (i + 1) + 0.3, 1.0, 2) for i in range(20)]  # TTFT 310..500 ms
    agg = aggregate_candidate([rep_a, rep_b], SLOS, Constraints(), executed_all=True, required_repetitions=2)
    pooled_p95 = agg["pooled"]["latency"]["ttft_failure_censored"]["p95_ms"]
    per_rep = [r["p95_ttft_ms_censored"] for r in agg["per_repetition"]]
    assert per_rep == [pytest.approx(190.0), pytest.approx(490.0)]
    assert pooled_p95 == pytest.approx(480.0)  # 38th of 40 pooled values
    assert pooled_p95 != pytest.approx(sum(per_rep) / 2)


def test_time_weighted_goodput_and_feasibility_rules():
    short = [ok("s1", 0.0, 0.1, 1.0, 2), ok("s2", 0.5, 0.6, 2.0, 2)]  # 2 qualified in 2 s
    long = [ok(f"l{i}", 2.0 * i, 2.0 * i + 0.1, 2.0 * i + 1.0, 2) for i in range(8)]  # 8 qualified in 15 s
    cons = Constraints(issued_request_attainment=AttainmentBound(minimum=1.0))
    agg = aggregate_candidate([short, long], SLOS, cons, executed_all=True, required_repetitions=2)
    assert agg["pooled"]["request_goodput"] == pytest.approx(10 / 17)  # sum(q)/sum(T) ...
    assert agg["pooled"]["request_goodput"] != pytest.approx((1.0 + 8 / 15) / 2)  # ... not the mean of rates
    assert agg["feasibility"] == "feasible"  # attainment exactly at the bound
    partial = aggregate_candidate([short], SLOS, cons, executed_all=False, required_repetitions=2)
    assert partial["feasibility"] == "unknown"  # a missing repetition is never feasible


def test_censored_tail_constraint_is_violated():
    recs = [ok(f"r{i}", 0.0, 0.05, 1.0, 2) for i in range(18)] + [
        RequestRecord(request_id=f"f{i}", status="failed", issued_offset_s=0.0, completed_offset_s=0.5)
        for i in range(2)
    ]
    cons = Constraints(p95_ttft_ms=UpperBound(maximum=500.0))
    agg = aggregate_candidate([recs], SLOS, cons, executed_all=True, required_repetitions=1)
    c = agg["constraints"]["p95_ttft_ms"]
    assert c["satisfied"] is False and c["censored"] is True and agg["feasibility"] == "infeasible"


def test_unsent_requests_block_a_feasibility_verdict():
    """Unsent requests leave issued attainment and tails untouched by definition, so the declared load
    was not delivered and the candidate must not be called feasible (nor infeasible) on that evidence."""
    sent = [ok(f"r{i}", float(i), float(i) + 0.1, float(i) + 1.0, 2) for i in range(9)]
    unsent = RequestRecord(request_id="r9", status="not_issued", scheduled_offset_s=9.0)
    cons = Constraints(issued_request_attainment=AttainmentBound(minimum=0.9), p95_ttft_ms=UpperBound(maximum=500.0))
    full = aggregate_candidate([sent], SLOS, cons, executed_all=True, required_repetitions=1)
    assert full["feasibility"] == "feasible" and full["feasibility_notes"] == []
    short = aggregate_candidate([[*sent, unsent]], SLOS, cons, executed_all=True, required_repetitions=1)
    assert short["pooled"]["issued_request_attainment"] == 1.0  # the unsent request is not in this denominator
    assert all(c["satisfied"] for c in short["constraints"].values())
    assert short["feasibility"] == "unknown"
    assert "never issued" in short["feasibility_notes"][0]
