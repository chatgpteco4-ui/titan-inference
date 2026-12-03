"""Confirmation verdicts: a pure function of the confirmation arms' recorded outcomes.

Shared by the study engine (which stores the verdict) and ``titan verify`` (which re-derives it).
"""

from __future__ import annotations

from typing import Any

from .storage import StudyStore


def confirmation_arms(store: StudyStore, plan: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The recorded outcome of every confirmation arm in ``plan`` (input to :func:`confirmation_verdict`)."""
    arms = {}
    for arm in plan.get("arms", []):
        t = store.trial(arm["trial_id"])
        arms[arm["arm"]] = {
            "trial_id": t["trial_id"],
            "status": t["status"],
            "feasibility": t["feasibility"],
            "objective": t["objective_value"],
        }
    return arms


def confirmation_verdict(
    arms: dict[str, dict[str, Any]], *, stopped: str | None, tolerance: float, baseline_declared: bool
) -> dict[str, Any]:
    """Verdict of the independent confirmation, a pure function of the arms' recorded outcomes.

    Failure cases are named for what happened: an incumbent that failed to execute on the fresh sample is
    ``not_confirmed`` (it is not merely provisional), and a baseline that failed to execute is
    ``confirmed_baseline_failed`` rather than "infeasible" (which would claim it ran and missed the SLOs).
    ``provisional`` is reserved for confirmation that could not finish (budget stop, unfinished arm).
    ``titan verify`` re-derives the stored verdict with this function.
    """
    out: dict[str, Any] = {
        "arms": arms,
        "note": "descriptive comparison of the declared repetitions; no significance test",
    }
    inc = arms.get("incumbent") or {}
    if stopped or inc.get("status") in (None, "running", "incomplete", "interrupted"):
        out["status"] = "incomplete"
        out["verdict"] = "provisional"
        out["reason"] = "confirmation stopped by the budget" if stopped else "the incumbent arm did not finish"
        return out
    out["status"] = "complete"
    if inc.get("status") != "complete":  # only "failed" remains after the branch above
        out["incumbent_confirmed_feasible"] = False
        out["verdict"] = "not_confirmed"
        out["reason"] = "the incumbent failed to execute on the confirmation sample"
        return out
    out["incumbent_confirmed_feasible"] = inc.get("feasibility") == "feasible"
    base = arms.get("baseline")
    if base is None:
        out["verdict"] = "confirmed" if out["incumbent_confirmed_feasible"] else "not_confirmed"
        out["comparison"] = "incumbent is the baseline configuration" if baseline_declared else "no baseline"
        return out
    bi, bb = inc.get("objective"), base.get("objective")
    base_ran = base.get("status") == "complete"
    ratio = (bi / bb) if (base_ran and bi is not None and bb not in (None, 0)) else None
    out["ratio_incumbent_over_baseline"] = ratio
    if not out["incumbent_confirmed_feasible"]:
        out["verdict"] = "not_confirmed"
    elif not base_ran:
        out["verdict"] = "confirmed_baseline_failed"
        out["reason"] = f"the baseline arm ended {base.get('status')} on the confirmation sample"
    elif base.get("feasibility") != "feasible":
        out["verdict"] = "confirmed_baseline_infeasible"
    elif ratio is None:
        out["verdict"] = "confirmed_ratio_unavailable"
    elif ratio > 1 + tolerance:
        out["verdict"] = "confirmed_improvement"
    elif ratio < 1 - tolerance:
        out["verdict"] = "confirmed_regression"
    else:
        out["verdict"] = "confirmed_parity"
    out["parity_tolerance"] = tolerance
    return out
