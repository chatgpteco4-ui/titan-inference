"""Nearest-workload warm start: a deliberately transparent transfer method.

Procedure (each step recorded in the proposal metadata):

1. Read the target's *pre-measurement* workload descriptor (planned request lengths and
   offered load — never target performance).
2. Normalise descriptor features with mean/std computed over **source tasks only**.
3. Select source tasks: ``nearest`` (smallest Euclidean distance, ties by task id) or the
   ``random_sources`` ablation (seeded uniform choice: indiscriminate historical reuse).
4. Optional out-of-distribution guard: if the nearest source is farther than the
   ``ood_quantile`` of the sources' own leave-one-out nearest-neighbour distances, transfer
   is disabled and the method falls back to the cold-start path (predeclared rule).
5. From each selected source take its best *feasible* configurations by source rank,
   interleave them round-robin across sources, drop duplicates and configurations illegal in
   the target space, and propose the first ``n_warm_start``.
6. Every warm candidate is **measured on the target** and charged to the target budget; a
   source score is metadata only and never enters the target's observation log.
7. Continue with the remaining shared initial design, then the same adaptive optimizer the
   cold-start baseline uses (TPE by default).

A prior that contains the target task (same workload id or checksum) is refused: leakage.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..canonical import derive_seed, read_json, sha256_file
from ..config import StudyConfig, allowed_roots, resolve_authorized_path
from ..errors import ConfigError
from ..searchspace import candidate_id
from ..workload import build_workload
from .base import Optimizer, Proposal, SuggestContext, next_initial, random_unvisited

if TYPE_CHECKING:
    from .tpe import TPEOptimizer

PRIOR_SCHEMA = "titan-prior-v1"


def _quantile(sorted_vals: list[float], q: float) -> float:
    k = max(1, math.ceil(q * len(sorted_vals)))
    return sorted_vals[min(k, len(sorted_vals)) - 1]


class TransferWarmStart(Optimizer):
    name = "transfer"

    def __init__(self, config: StudyConfig):
        opts = config.optimizer.transfer
        if opts is None:  # explicit: asserts vanish under python -O
            raise ConfigError("optimizer.kind 'transfer' requires an optimizer.transfer section")
        self.opts = opts
        self.config = config
        path = resolve_authorized_path(opts.prior, roots=allowed_roots())
        if not path.is_file():
            raise ConfigError(f"transfer prior not found: {path}")
        self.prior_path = Path(path)
        self.prior_sha256 = sha256_file(path)
        prior = read_json(path)
        if prior.get("schema") != PRIOR_SCHEMA:
            raise ConfigError(f"{path} is not a {PRIOR_SCHEMA} document")
        if prior.get("objective") != config.study.objective:
            raise ConfigError(
                f"prior objective {prior.get('objective')!r} != study objective {config.study.objective!r}"
            )
        self.tasks = list(prior.get("tasks") or [])
        target = build_workload(config.workload)
        leaks = [
            t["task_id"]
            for t in self.tasks
            if t.get("workload_checksum") == target.checksum or t.get("workload_id") == config.workload.id
        ]
        if leaks:
            raise ConfigError("transfer prior contains the target task (label leakage)", details=leaks)
        missing = [f for f in opts.descriptor_features for t in self.tasks if f not in t.get("descriptor", {})]
        if missing:
            raise ConfigError("prior tasks lack descriptor features", details=sorted(set(missing)))
        self.then: TPEOptimizer | None = None
        if opts.then_optimizer == "tpe":
            from .tpe import TPEOptimizer

            self.then = TPEOptimizer(config.optimizer.tpe)
        self.version = f"warmstart-1+{self.then.version if self.then else 'random'}"
        self._plan_cache: dict[str, Any] | None = None

    def describe(self) -> dict[str, Any]:
        o = self.opts
        return {
            "name": self.name,
            "version": self.version,
            "selection": o.selection,
            "k_sources": o.k_sources,
            "configs_per_source": o.configs_per_source,
            "n_warm_start": o.n_warm_start,
            "features": o.descriptor_features,
            "ood_guard": o.ood_guard,
            "ood_quantile": o.ood_quantile,
            "then": o.then_optimizer,
            "prior": str(self.prior_path),
            "prior_sha256": self.prior_sha256,
            "source_tasks": [t["task_id"] for t in self.tasks],
        }

    # ------------------------------------------------------------------ retrieval
    def plan(self, target_descriptor: dict[str, float], seed: int, space: Any) -> dict[str, Any]:
        feats = self.opts.descriptor_features
        if not self.tasks:
            return {"fallback": "no_prior_tasks", "warm": []}
        stats = {}
        for f in feats:
            vals = [float(t["descriptor"][f]) for t in self.tasks]
            mu = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) or 1.0
            stats[f] = (mu, sd)

        def z(desc: dict[str, float]) -> list[float]:
            return [(float(desc[f]) - stats[f][0]) / stats[f][1] for f in feats]

        tz = z(target_descriptor)
        dists = []
        for t in self.tasks:
            d = math.sqrt(sum((a - b) ** 2 for a, b in zip(z(t["descriptor"]), tz, strict=True)))
            dists.append((round(d, 12), t["task_id"], t))
        dists.sort(key=lambda x: (x[0], x[1]))
        info: dict[str, Any] = {"distances": {tid: d for d, tid, _ in dists}, "normalisation": "source-only z-score"}
        if self.opts.ood_guard and len(self.tasks) >= 2:
            loo = []
            for t in self.tasks:
                zt = z(t["descriptor"])
                loo.append(
                    min(
                        math.sqrt(sum((a - b) ** 2 for a, b in zip(zt, z(u["descriptor"]), strict=True)))
                        for u in self.tasks
                        if u is not t
                    )
                )
            threshold = _quantile(sorted(loo), self.opts.ood_quantile)
            info["ood_threshold"] = threshold
            if dists[0][0] > threshold:
                return {**info, "fallback": "out_of_distribution", "warm": []}
        if self.opts.selection == "nearest":
            chosen = [t for _, _, t in dists[: self.opts.k_sources]]
        else:
            rng = random.Random(derive_seed("random_sources", seed))
            pool = sorted(self.tasks, key=lambda t: t["task_id"])
            chosen = rng.sample(pool, min(self.opts.k_sources, len(pool)))
        ranked = []
        for t in chosen:
            feas = [o for o in t["observations"] if o.get("feasible") and o.get("objective") is not None]
            feas.sort(key=lambda o: (-float(o["objective"]), candidate_id(o["params"])))
            ranked.append((t, feas[: self.opts.configs_per_source]))
        warm, seen = [], set()
        for rank in range(self.opts.configs_per_source):
            for t, obs in ranked:
                if rank >= len(obs):
                    continue
                params = dict(obs[rank]["params"])
                cid = candidate_id(params)
                if cid in seen or space.validate_candidate(params):
                    continue
                seen.add(cid)
                warm.append(
                    {
                        "params": params,
                        "source_task": t["task_id"],
                        "source_rank": rank + 1,
                        "source_objective": obs[rank]["objective"],
                        "distance": info["distances"][t["task_id"]],
                    }
                )
        info.update({"chosen_sources": [t["task_id"] for t in chosen], "warm": warm[: self.opts.n_warm_start]})
        if not info["warm"]:
            info["fallback"] = "no_compatible_feasible_source_configs"
        return info

    # ------------------------------------------------------------------ suggest
    def suggest(self, ctx: SuggestContext) -> Proposal | None:
        if self._plan_cache is None:
            self._plan_cache = self.plan(ctx.target_descriptor or {}, ctx.seed, ctx.space)
        plan = self._plan_cache
        for item in plan["warm"]:
            if candidate_id(item["params"]) not in ctx.visited:
                return Proposal(
                    dict(item["params"]),
                    "transfer_warm_start",
                    {k: v for k, v in item.items() if k != "params"} | {"selection": self.opts.selection},
                )
        n_warm = len(plan["warm"])
        remaining_initial = max(0, len(ctx.initial_design) - n_warm)
        p = next_initial(ctx, limit=remaining_initial)
        if p is not None:
            if plan.get("fallback"):
                p.meta["transfer_fallback"] = plan["fallback"]
            return p
        if self.then is not None:
            return self.then.adaptive(ctx, source="tpe")
        return random_unvisited(ctx, "transfer_random", "random")


def build_prior(tasks: list[dict[str, Any]], objective: str, provenance: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": PRIOR_SCHEMA,
        "objective": objective,
        "tasks": tasks,
        "provenance": provenance,
        "note": "source-task observations; scores are proposal hints and never target observations",
    }
