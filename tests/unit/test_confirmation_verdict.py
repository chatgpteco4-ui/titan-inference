"""Confirmation verdicts as a pure function of the arms' recorded outcomes.

The verdict is what a reader sees first, so every branch is pinned down here, including the
two failure cases that must not be mislabelled: an incumbent that *fails to run* on the fresh
sample is ``not_confirmed`` (not "provisional"), and a baseline that fails to run is reported as
``confirmed_baseline_failed`` (not "infeasible", which would claim it ran and missed the SLOs).
"""

from __future__ import annotations

import pytest

from titan_inference.study import confirmation_verdict


def arm(status: str = "complete", feasibility: str = "feasible", objective: float | None = 1.0) -> dict:
    return {"trial_id": "T", "status": status, "feasibility": feasibility, "objective": objective}


def verdict(arms: dict, stopped: str | None = None, tol: float = 0.02) -> dict:
    return confirmation_verdict(arms, stopped=stopped, tolerance=tol, baseline_declared=True)


@pytest.mark.parametrize(
    ("inc_obj", "base_obj", "expected"),
    [
        (1.5, 1.0, "confirmed_improvement"),
        (1.021, 1.0, "confirmed_improvement"),
        (1.019, 1.0, "confirmed_parity"),
        (0.981, 1.0, "confirmed_parity"),
        (0.979, 1.0, "confirmed_regression"),
    ],
)
def test_ratio_verdicts_use_the_declared_tolerance(inc_obj, base_obj, expected):
    out = verdict({"incumbent": arm(objective=inc_obj), "baseline": arm(objective=base_obj)})
    assert out["status"] == "complete"
    assert out["verdict"] == expected
    assert out["ratio_incumbent_over_baseline"] == pytest.approx(inc_obj / base_obj)
    assert out["parity_tolerance"] == 0.02


def test_infeasible_baseline_is_reported_without_a_speedup_claim():
    out = verdict({"incumbent": arm(objective=1.0), "baseline": arm(feasibility="infeasible", objective=0.7)})
    assert out["verdict"] == "confirmed_baseline_infeasible"
    assert out["incumbent_confirmed_feasible"] is True


def test_baseline_that_failed_to_run_is_not_called_infeasible():
    out = verdict({"incumbent": arm(), "baseline": arm(status="failed", feasibility="unknown", objective=None)})
    assert out["verdict"] == "confirmed_baseline_failed"
    assert out["ratio_incumbent_over_baseline"] is None


def test_incumbent_infeasible_on_fresh_sample_is_not_confirmed():
    out = verdict({"incumbent": arm(feasibility="infeasible"), "baseline": arm()})
    assert out["verdict"] == "not_confirmed"
    assert out["incumbent_confirmed_feasible"] is False


def test_incumbent_that_failed_to_run_is_not_confirmed_rather_than_provisional():
    out = verdict({"incumbent": arm(status="failed", feasibility="unknown", objective=None), "baseline": arm()})
    assert out["status"] == "complete"
    assert out["verdict"] == "not_confirmed"
    assert out["incumbent_confirmed_feasible"] is False
    assert "failed" in out["reason"]


@pytest.mark.parametrize("inc_status", ["incomplete", "interrupted", "running"])
def test_unfinished_incumbent_is_provisional(inc_status):
    out = verdict({"incumbent": arm(status=inc_status, feasibility="unknown", objective=None), "baseline": arm()})
    assert (out["status"], out["verdict"]) == ("incomplete", "provisional")


def test_budget_stop_is_provisional_even_if_the_incumbent_finished():
    out = verdict({"incumbent": arm(), "baseline": arm(status="incomplete", feasibility="unknown")}, stopped="budget")
    assert (out["status"], out["verdict"]) == ("incomplete", "provisional")


def test_without_a_baseline_arm_the_verdict_is_about_the_incumbent_only():
    ok = confirmation_verdict({"incumbent": arm()}, stopped=None, tolerance=0.02, baseline_declared=False)
    bad = confirmation_verdict(
        {"incumbent": arm(feasibility="infeasible")}, stopped=None, tolerance=0.02, baseline_declared=True
    )
    assert ok["verdict"] == "confirmed" and ok["comparison"] == "no baseline"
    assert bad["verdict"] == "not_confirmed" and bad["comparison"] == "incumbent is the baseline configuration"


def test_zero_baseline_objective_gives_no_ratio():
    out = verdict({"incumbent": arm(), "baseline": arm(objective=0.0)})
    assert out["verdict"] == "confirmed_ratio_unavailable"
    assert out["ratio_incumbent_over_baseline"] is None
