"""TPE adaptive search via Optuna's ask interface, rebuilt from the observation log at every step.

Design
------
* Each suggestion creates a *fresh* in-memory Optuna study, replays every
  search observation with ``optuna.trial.create_trial`` and asks once with a
  sampler seeded by ``derive_seed(seed, "tpe", k, retry)``. The proposal is a
  pure function of (seed, history, k), so resumption is exact.
* Constraint handling uses Optuna's per-trial constraints (Optuna >= 5 reads
  them from each trial; values > 0 mean violated). Optuna 5.1 ranks feasible
  trials by objective; infeasible ones are ordered by total violation and, when
  there are fewer feasible trials than the "below" group needs, the least-violating
  infeasible trials fill it (``_split_infeasible_trials``). Measured infeasibility
  therefore lowers a region's density ratio rather than excluding it outright.
* Optimizer feedback mapping (the study record is unchanged by it):
  an execution failure, or a completed attempt whose objective is unavailable,
  is replayed as a COMPLETE trial with value 0.0 and the constraint
  ``execution = VIOLATION_CAP``. It can therefore never rank as "good", and
  its value is never reported anywhere. An executed trial whose feasibility is
  ``unknown`` (load not delivered) keeps its measured constraint values but gets
  ``execution = 1.0``, so it is never replayed as feasible.
* TITAN supplies its own shared initial design, so Optuna's random start-up is
  disabled (``n_startup_trials=0``).
* A duplicate proposal is re-asked with a new derived seed; after
  ``max_duplicate_retries`` the step falls back to a seeded random unvisited
  candidate, recorded as ``tpe_duplicate_fallback_random`` (never hidden).
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

from ..canonical import derive_seed
from ..config import TPEOptions
from ..errors import CapabilityError
from ..metrics import VIOLATION_CAP
from ..searchspace import CategoricalParam, FloatParam, IntegerParam, SearchSpace, candidate_id
from .base import Observation, Optimizer, Proposal, SuggestContext, next_initial, random_unvisited


def _import_optuna() -> Any:
    try:
        import optuna  # noqa: PLC0415
    except ImportError as exc:
        raise CapabilityError(
            "optimizer 'tpe' requires the optional dependency optuna",
            details=[
                "install it with: pip install 'titan-inference[tpe]'",
                "TITAN never substitutes a different algorithm under the 'tpe' name",
            ],
        ) from exc
    major = int(str(getattr(optuna, "__version__", "0")).split(".")[0] or 0)
    if major < 5:
        raise CapabilityError(
            f"optimizer 'tpe' requires Optuna >= 5 (per-trial constraints); found {optuna.__version__}",
            details=["upgrade with: pip install 'titan-inference[tpe]'"],
        )
    return optuna


def _distributions(optuna: Any, space: SearchSpace, params: dict[str, Any]) -> dict[str, Any]:
    dists = {}
    for name in space.order:
        if name not in params:
            continue
        spec = space.params[name]
        if isinstance(spec, CategoricalParam):
            dists[name] = optuna.distributions.CategoricalDistribution(list(spec.values))
        elif isinstance(spec, IntegerParam):
            dists[name] = optuna.distributions.IntDistribution(spec.low, spec.high, step=spec.step, log=spec.log)
        elif isinstance(spec, FloatParam):
            dists[name] = optuna.distributions.FloatDistribution(spec.low, spec.high, log=spec.log)
    return dists


def _constraints(obs: Observation) -> dict[str, float]:
    if not obs.executed:
        return {"execution": VIOLATION_CAP}
    out = {f"c{i}": float(v) for i, v in enumerate(obs.violations[:-1])}
    # "unknown" feasibility (declared load not delivered, or not every repetition executed) supports
    # neither verdict, so it is replayed as violated even when the pooled constraints happen to pass.
    out["execution"] = 1.0 if obs.feasibility == "unknown" else -1.0
    return out


class TPEOptimizer(Optimizer):
    name = "tpe"

    def __init__(self, options: TPEOptions):
        self.options = options
        self.optuna = _import_optuna()
        self.version = f"optuna-{self.optuna.__version__}"
        self.optuna.logging.set_verbosity(self.optuna.logging.WARNING)
        logging.getLogger("optuna").setLevel(logging.WARNING)

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "sampler": "TPESampler",
            "multivariate": self.options.multivariate,
            "n_ei_candidates": self.options.n_ei_candidates,
            "n_startup_trials": 0,
            "initial_design": "TITAN shared design",
        }

    def _ask(self, ctx: SuggestContext, sampler_seed: int) -> dict[str, Any]:
        optuna = self.optuna
        space = ctx.space
        has_conditions = any(p.condition is not None for p in space.params.values())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # experimental-feature warnings for group/multivariate
            sampler = optuna.samplers.TPESampler(
                seed=sampler_seed,
                n_startup_trials=0,
                n_ei_candidates=self.options.n_ei_candidates,
                multivariate=self.options.multivariate,
                group=bool(self.options.multivariate and has_conditions),
            )
            study = optuna.create_study(direction=ctx.direction, sampler=sampler)
            for obs in ctx.history:
                if obs.status not in ("complete", "failed"):
                    continue  # interrupted/incomplete trials carry no information
                value = float(obs.objective) if (obs.executed and obs.objective is not None) else 0.0
                study.add_trial(
                    optuna.trial.create_trial(
                        state=optuna.trial.TrialState.COMPLETE,
                        value=value,
                        params=dict(obs.params),
                        distributions=_distributions(optuna, space, obs.params),
                        constraints=_constraints(obs),
                    )
                )
            trial = study.ask()
            out: dict[str, Any] = {}
            for name in space.order:
                if not space.is_active(name, out):
                    continue
                spec = space.params[name]
                if isinstance(spec, CategoricalParam):
                    out[name] = trial.suggest_categorical(name, list(spec.values))
                elif isinstance(spec, IntegerParam):
                    out[name] = trial.suggest_int(name, spec.low, spec.high, step=spec.step, log=spec.log)
                else:
                    out[name] = trial.suggest_float(name, spec.low, spec.high, log=spec.log)
        return out

    def suggest(self, ctx: SuggestContext) -> Proposal | None:
        p = next_initial(ctx)
        if p is not None:
            return p
        return self.adaptive(ctx, source="tpe")

    def adaptive(self, ctx: SuggestContext, *, source: str) -> Proposal | None:
        if ctx.space.is_finite():
            size = ctx.space.size()
            if size is not None and len(ctx.visited) >= size:
                return None
        params: dict[str, Any] = {}
        for retry in range(self.options.max_duplicate_retries + 1):
            seed = derive_seed("tpe", ctx.seed, ctx.n_suggested, retry) % (2**32)  # numpy RandomState range
            params = self._ask(ctx, seed)
            if candidate_id(params) not in ctx.visited:
                return Proposal(
                    params, source, {"sampler_seed": seed, "duplicate_retries": retry, "history_size": len(ctx.history)}
                )
        # TPE keeps preferring an already-measured configuration (typical in small discrete spaces, where the
        # incumbent dominates l(x)/g(x)). Re-measuring is not allowed outside declared repetitions, so take the
        # unvisited configuration nearest to TPE's last proposal: the exploitation intent is kept and recorded.
        near = nearest_unvisited(ctx, params)
        if near is not None:
            return Proposal(
                near,
                f"{source}_nearest_unvisited",
                {
                    "tpe_proposal": params,
                    "reason": f"TPE re-proposed measured configurations {self.options.max_duplicate_retries + 1} times",
                },
            )
        fb = random_unvisited(ctx, "tpe_fallback", f"{source}_duplicate_fallback_random")
        if fb is not None:
            fb.meta["reason"] = "no finite neighbourhood available (continuous space)"
        return fb


def _position(spec: Any, value: Any) -> float:
    """Normalised position of a value in its parameter's domain (ordered domains), for distances."""
    if isinstance(spec, CategoricalParam):
        vals = list(spec.values)
        idx = next(i for i, v in enumerate(vals) if type(v) is type(value) and v == value)
        return idx / max(1, len(vals) - 1)
    if isinstance(spec, IntegerParam):
        return (value - spec.low) / max(1, spec.high - spec.low)
    return (value - spec.low) / (spec.high - spec.low)


def nearest_unvisited(ctx: SuggestContext, params: dict[str, Any]) -> dict[str, Any] | None:
    """Closest legal unvisited candidate (normalised L1 over shared parameters; ties broken by seeded order)."""
    if not ctx.space.is_finite() or not params:
        return None
    best, best_key = None, None
    tie_rng = derive_seed("nearest_tie", ctx.seed, ctx.n_suggested)
    for cand in ctx.space.enumerate():
        if candidate_id(cand) in ctx.visited:
            continue
        d = 0.0
        for name, spec in ctx.space.params.items():
            a, b = params.get(name), cand.get(name)
            if a is None or b is None:
                d += 0.0 if a is b else 1.0
            elif isinstance(spec, CategoricalParam) and not all(isinstance(v, (int, float)) for v in spec.values):
                d += 0.0 if (type(a) is type(b) and a == b) else 1.0
            else:
                d += abs(_position(spec, a) - _position(spec, b))
        key = (round(d, 12), derive_seed(tie_rng, candidate_id(cand)))
        if best_key is None or key < best_key:
            best, best_key = cand, key
    return best
