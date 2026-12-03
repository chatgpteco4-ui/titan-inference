"""Search spaces, budget accounting and optimizer contracts."""

from __future__ import annotations

import builtins
import random

import pytest

from titan_inference.budgets import BudgetSnapshot, search_stop_reason, time_allows_launch
from titan_inference.config import TPEOptions
from titan_inference.errors import CapabilityError
from titan_inference.optimizers.base import Observation, SuggestContext, shared_initial_design
from titan_inference.optimizers.random_search import GridSearch, RandomSearch
from titan_inference.searchspace import CategoricalParam, IntegerParam, SearchSpace, candidate_id


def space(conditional: bool = False) -> SearchSpace:
    params = {
        "batch_cap": CategoricalParam(type="categorical", values=[1, 2, 4, 8]),
        "window": IntegerParam(type="integer", low=1, high=4),
    }
    if conditional:
        params["policy"] = CategoricalParam(type="categorical", values=["fcfs", "windowed"])
        params["window"] = IntegerParam.model_validate(
            {"type": "integer", "low": 1, "high": 4, "condition": {"parent": "policy", "in": ["windowed"]}}
        )
    return SearchSpace(params)


# ------------------------------------------------------------------ search space
def test_enumeration_respects_conditions_and_types():
    s = space(conditional=True)
    cands = list(s.enumerate())
    assert len(cands) == 4 * (1 + 4)  # fcfs omits window; windowed has 4 windows
    assert {"batch_cap": 2, "policy": "fcfs"} in cands
    assert s.validate_candidate({"batch_cap": 2, "policy": "fcfs", "window": 3}) == [
        "parameter 'window' is inactive under this configuration and must be omitted"
    ]
    assert s.validate_candidate({"batch_cap": 2.0, "policy": "windowed", "window": 1}) == [
        "value 2.0 is outside the domain of 'batch_cap'"
    ]  # 2.0 is not 2: type-exact


def test_cyclic_conditions_rejected():
    with pytest.raises(ValueError, match="cyclic"):
        SearchSpace(
            {
                "a": CategoricalParam.model_validate(
                    {"type": "categorical", "values": [1, 2], "condition": {"parent": "b", "in": [1]}}
                ),
                "b": CategoricalParam.model_validate(
                    {"type": "categorical", "values": [1, 2], "condition": {"parent": "a", "in": [1]}}
                ),
            }
        )


def test_samples_are_always_legal():
    s = space(conditional=True)
    rng = random.Random(3)
    for _ in range(200):
        assert s.validate_candidate(s.sample(rng)) == []


# ------------------------------------------------------------------ budgets
def snap(**kw) -> BudgetSnapshot:
    base = dict(
        max_trial_attempts=24,
        confirmation_reserved=4,
        consumed_total=7,
        consumed_search=7,
        consumed_confirmation=0,
        max_active_seconds=300.0,
        active_seconds_used=0.0,
        max_consecutive_failures=4,
        consecutive_failures=0,
    )
    base.update(kw)
    return BudgetSnapshot(**base)


def test_brief_budget_case_survives_resume_arithmetic():
    s = snap()  # 7 of 24 consumed (failures and interruptions included), 4 reserved for confirmation
    assert s.search_allowance == 20
    assert s.search_remaining == 13
    assert s.total_remaining == 17


def test_time_rule_first_launch_and_later_launches():
    s = snap(active_seconds_used=250.0)
    assert (
        time_allows_launch(s, worst_attempt_seconds=None, confirmation_attempts_still_reserved=4, trial_seconds=40)
        is True
    )  # no estimate yet: only the attempt itself
    assert time_allows_launch(s, worst_attempt_seconds=10.0, confirmation_attempts_still_reserved=4) is True
    assert time_allows_launch(s, worst_attempt_seconds=11.0, confirmation_attempts_still_reserved=4) is False


def test_stop_reasons():
    assert (
        search_stop_reason(snap(consumed_search=19), attempts_needed=2, worst_attempt_seconds=1.0)
        == "attempt_budget_exhausted"
    )
    assert (
        search_stop_reason(snap(consecutive_failures=4), attempts_needed=2, worst_attempt_seconds=1.0)
        == "consecutive_failure_limit"
    )
    assert (
        search_stop_reason(snap(active_seconds_used=299.0), attempts_needed=2, worst_attempt_seconds=1.0)
        == "active_time_budget_exhausted"
    )
    assert search_stop_reason(snap(), attempts_needed=2, worst_attempt_seconds=1.0) is None


# ------------------------------------------------------------------ optimizers
def ctx(s: SearchSpace, history=(), visited=(), n=0, design=None, seed=7) -> SuggestContext:
    return SuggestContext(
        space=s,
        seed=seed,
        history=list(history),
        visited=set(visited),
        n_suggested=n,
        direction="maximize",
        initial_design=design or [],
    )


def drive(opt, s: SearchSpace, seed=7, design=None, limit=100) -> list[dict]:
    visited: set[str] = set()
    out = []
    for i in range(limit):
        p = opt.suggest(ctx(s, visited=visited, n=i, design=design, seed=seed))
        if p is None:
            break
        assert s.validate_candidate(p.params) == []
        assert p.candidate_id not in visited, "duplicates must be avoided"
        visited.add(p.candidate_id)
        out.append(p.params)
    return out


def test_random_search_is_reproducible_legal_and_exhausts():
    s = space()
    a = drive(RandomSearch(), s, seed=11)
    b = drive(RandomSearch(), s, seed=11)
    c = drive(RandomSearch(), s, seed=12)
    assert a == b and a != c
    assert len(a) == 16  # finite space fully explored, then None


def test_grid_enumerates_everything_once():
    s = space(conditional=True)
    assert len(drive(GridSearch(), s)) == s.size() == 20


def test_shared_initial_design_is_common_and_excludes_baseline():
    s = space()
    base = {"batch_cap": 1, "window": 1}
    d1 = shared_initial_design(s, 5, 6, {candidate_id(base)})
    d2 = shared_initial_design(s, 5, 6, {candidate_id(base)})
    assert d1 == d2 and base not in d1 and len(d1) == 6
    first = RandomSearch().suggest(ctx(s, design=d1))
    assert first.source == "initial_design" and first.params == d1[0]


def obs(params, objective, feasible=True, status="complete", tid="T"):
    executed = status == "complete" and objective is not None
    return Observation(
        trial_id=tid,
        params=params,
        candidate_id=candidate_id(params),
        proposal_source="x",
        status=status,
        feasibility="feasible" if feasible else "infeasible",
        objective=objective,
        violations=((-0.1 if feasible else 0.5), -1.0) if executed else (1e6,),
        eligible=feasible,
    )


def test_tpe_is_deterministic_from_history_and_handles_failures():
    pytest.importorskip("optuna")
    from titan_inference.optimizers.tpe import TPEOptimizer

    s = space(conditional=True)
    hist = [
        obs({"batch_cap": 8, "policy": "fcfs"}, 4.0),
        obs({"batch_cap": 1, "policy": "fcfs"}, 0.5, False),
        obs({"batch_cap": 4, "policy": "windowed", "window": 2}, None, status="failed"),
    ]
    visited = {o.candidate_id for o in hist}
    opt = TPEOptimizer(TPEOptions())
    p1 = opt.suggest(ctx(s, hist, visited, n=3))
    p2 = TPEOptimizer(TPEOptions()).suggest(ctx(s, hist, visited, n=3))
    assert p1.params == p2.params and p1.source in ("tpe", "tpe_nearest_unvisited")
    assert s.validate_candidate(p1.params) == [] and p1.candidate_id not in visited
    allp = drive(TPEOptimizer(TPEOptions()), s, limit=30)
    assert len(allp) == 20  # explores everything without repeating, then stops


def test_missing_optuna_is_a_capability_error(monkeypatch):
    real_import = builtins.__import__

    def fake(name, *a, **k):
        if name == "optuna":
            raise ImportError("no optuna")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    from titan_inference.optimizers.tpe import TPEOptimizer

    with pytest.raises(CapabilityError, match="never substitutes"):
        TPEOptimizer(TPEOptions())


def test_tpe_never_replays_unknown_feasibility_as_feasible():
    """A trial measured without delivering its declared load supports neither verdict (release audit F-11)."""
    from titan_inference.optimizers.tpe import _constraints

    def obs(feasibility, objective=1.0, status="complete"):
        return Observation(
            trial_id="T1",
            params={"x": 1},
            candidate_id="c",
            proposal_source="tpe",
            status=status,
            feasibility=feasibility,
            objective=objective,
            violations=(-0.2, -0.1, -1.0),
            eligible=feasibility == "feasible",
        )

    assert _constraints(obs("feasible")) == {"c0": -0.2, "c1": -0.1, "execution": -1.0}
    assert _constraints(obs("infeasible"))["execution"] == -1.0  # measured; its constraints carry the verdict
    unknown = _constraints(obs("unknown"))
    assert unknown["execution"] > 0 and unknown["c0"] == -0.2  # measured values kept, execution violated
    assert _constraints(obs("unknown", objective=None, status="failed"))["execution"] >= 1e6
