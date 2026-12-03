"""Reference tables of the transfer harness follow the study engine's repetition rule."""

from __future__ import annotations

from pathlib import Path

import yaml

from titan_inference.config import WorkloadSection
from titan_inference.records import RequestRecord
from titan_inference.searchspace import candidate_id
from titan_inference.transfer_study import TaskSpec, reference_table
from titan_inference.workload import build_workload

REPO = Path(__file__).resolve().parents[2]


def _records(n: int) -> list[dict]:
    """n requests that all meet the demo SLOs (TTFT 0.1 s, E2E 1 s), one per second."""
    return [
        RequestRecord(
            request_id=f"r{i}",
            status="succeeded",
            scheduled_offset_s=float(i),
            issued_offset_s=float(i),
            first_content_offset_s=float(i) + 0.1,
            last_content_offset_s=float(i) + 1.0,
            completed_offset_s=float(i) + 1.0,
            output_tokens=4,
            output_tokens_source="simulator",
        ).to_dict()
        for i in range(n)
    ]


def _obs(params: dict, checksum: str, attempt: str, ok: bool) -> dict:
    return {
        "source_study_id": "grid",
        "source_attempt_id": attempt,
        "phase": "search",
        "params": params,
        "workload_checksum": checksum,
        "original_origin": "simulated",
        "execution_status": "succeeded" if ok else "failed",
        "failure_class": None if ok else "transient",
        "failure_message": None if ok else "connection reset",
        "requests": _records(10) if ok else [],
    }


def test_retried_transient_failure_does_not_disqualify_but_a_missing_repetition_does():
    base = yaml.safe_load((REPO / "configs" / "demo.yaml").read_text())
    task = TaskSpec(task_id="t", workload=WorkloadSection.model_validate(base["workload"]))
    checksum = build_workload(task.workload).checksum
    retried = {"batch_cap": 8, "scheduler_window": 2}  # fail, then two successes (as the engine retries)
    short = {"batch_cap": 12, "scheduler_window": 2}  # one success, one repetition that never succeeded
    doc = {
        "observations": [
            _obs(retried, checksum, "A1", ok=False),
            _obs(retried, checksum, "A2", ok=True),
            _obs(retried, checksum, "A3", ok=True),
            _obs(short, checksum, "A4", ok=True),
            _obs(short, checksum, "A5", ok=False),
        ]
    }
    table = reference_table(doc, task, base, repeats=2)
    assert table["configs"][candidate_id(retried)]["feasible"] is True
    assert table["configs"][candidate_id(short)]["feasible"] is False
    assert table["reference"] == table["configs"][candidate_id(retried)]["objective"]


def test_censored_median_needs_a_strict_majority_of_successes():
    from titan_inference.stats import censored_summary

    assert censored_summary([1, 2, None, None], budget=6)["median_attempts"] is None  # exactly half: "> budget"
    assert censored_summary([1, 1, 2, None], budget=6)["median_attempts"] == 2  # upper middle of 1,1,2,7
    assert censored_summary([3, 1, None, 2, None], budget=6)["median_attempts"] == 3


class _CampaignStore:
    """Stand-in for a campaign's study store: only what analyse_campaign reads."""

    def __init__(self, trials: list[dict], attempts: list[dict]):
        self._trials, self._attempts = trials, attempts

    def trials(self, phase: str) -> list[dict]:
        assert phase == "search"
        return self._trials

    def attempts(self) -> list[dict]:
        return self._attempts

    def consumed_attempts(self) -> int:
        return sum(1 for a in self._attempts if a["consumed"])

    def close(self) -> None:
        pass


def _trial(tid: str, cand: str, objective: float | None, eligible: bool, source: str = "random") -> dict:
    return {
        "trial_id": tid,
        "candidate_id": cand,
        "objective_value": objective,
        "eligible": eligible,
        "feasibility": "feasible" if eligible else ("infeasible" if objective is not None else None),
        "proposal_source": source,
    }


def _attempts(tid: str, consumed: int, unconsumed: int = 0) -> list[dict]:
    return [{"trial_id": tid, "consumed": 1} for _ in range(consumed)] + [
        {"trial_id": tid, "consumed": 0} for _ in range(unconsumed)
    ]


def test_analyse_campaign_against_a_hand_computed_oracle(monkeypatch):
    """Ties, first-feasible, cumulative attempts and truth-based targets, worked out by hand (audit F-17).

    Ground truth (the reference grid): A 0.90 feasible, B 0.97 feasible, C 0.99 INfeasible, D 1.00 feasible;
    reference 1.00, target fraction 0.95 -> a configuration "reaches the target" if truly feasible and >= 0.95.
    Campaign (attempts per trial): T1 C 1.10 eligible (2) | T2 A 0.90 (1 + 1 never launched) | T3 X failed (1)
    | T4 B 1.10 eligible, ties T1 (2) | T5 D 1.20 eligible (2).
    By hand: incumbent C after T1 (first feasible observation at 2 attempts) but C is truly infeasible, so no
    target yet; T4 ties and a tie keeps the earlier incumbent (strict >), so still C; T5 makes D incumbent at
    2 + 1 + 1 + 2 + 2 = 8 attempts, and D's truth 1.00 >= 0.95 -> attempts_to_target = 8, normalised 1.0.
    """
    from titan_inference import transfer_study

    trials = [
        _trial("T1", "C", 1.10, True),
        _trial("T2", "A", 0.90, True),
        _trial("T3", "X", None, False, "tpe"),
        _trial("T4", "B", 1.10, True, "tpe"),
        _trial("T5", "D", 1.20, True, "tpe"),
    ]
    attempts = _attempts("T1", 2) + _attempts("T2", 1, 1) + _attempts("T3", 1) + _attempts("T4", 2) + _attempts("T5", 2)
    table = {
        "reference": 1.00,
        "configs": {
            "A": {"objective": 0.90, "feasible": True},
            "B": {"objective": 0.97, "feasible": True},
            "C": {"objective": 0.99, "feasible": False},
            "D": {"objective": 1.00, "feasible": True},
        },
    }
    store = _CampaignStore(trials, attempts)
    monkeypatch.setattr(transfer_study.StudyStore, "open", classmethod(lambda cls, run, readonly=False: store))
    res = transfer_study.analyse_campaign(Path("campaign"), table, 0.95, budget=12)

    assert res["attempts_used"] == 8
    assert res["selected"] == "D" and res["selected_true_feasible"] is True
    assert res["selected_true_objective"] == 1.00 and res["normalized_final"] == 1.0
    assert res["first_feasible_attempts"] == 2
    assert res["attempts_to_target"] == 8
    assert res["proposal_sources"] == {"random": 2, "tpe": 3}
    assert [t["attempts"] for t in res["trace"]] == [2, 3, 4, 6, 8]
    assert [t["incumbent_true"] for t in res["trace"]] == [None, None, None, None, 1.00]

    # without T5 the campaign never reaches the target and selects a truly infeasible configuration
    store2 = _CampaignStore(trials[:4], attempts[:-2])
    monkeypatch.setattr(transfer_study.StudyStore, "open", classmethod(lambda cls, run, readonly=False: store2))
    res2 = transfer_study.analyse_campaign(Path("campaign"), table, 0.95, budget=12)
    assert res2["selected"] == "C" and res2["selected_true_feasible"] is False
    assert res2["attempts_to_target"] is None and res2["normalized_final"] == 0.0
    assert res2["first_feasible_attempts"] == 2
