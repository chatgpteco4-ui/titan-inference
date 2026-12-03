"""Optimizer contract and the shared initial design.

Optimizers in TITAN are *stateless functions of the observation log*:

    proposal_k = suggest(seed, history_<k, k)

There is no hidden mutable sampler state to persist. ``save_state`` is
therefore the durable observation log itself and ``restore_state`` is a replay
of it, which is what makes an interrupted-and-resumed study propose exactly
the same candidates as an uninterrupted one (tested in
tests/integration/test_resume.py).
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ..canonical import derive_seed
from ..searchspace import SearchSpace, candidate_id


@dataclass(frozen=True)
class Observation:
    trial_id: str
    params: dict[str, Any]
    candidate_id: str
    proposal_source: str
    status: str  # complete | failed | interrupted | incomplete
    feasibility: str | None
    objective: float | None
    violations: tuple[float, ...]  # normalised constraint violations (<= 0 satisfied), execution last
    eligible: bool

    @property
    def executed(self) -> bool:
        return self.status == "complete" and self.objective is not None


@dataclass(frozen=True)
class Proposal:
    params: dict[str, Any]
    source: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def candidate_id(self) -> str:
        return candidate_id(self.params)


@dataclass
class SuggestContext:
    space: SearchSpace
    seed: int
    history: Sequence[Observation]
    visited: set[str]
    n_suggested: int  # number of optimizer proposals already allocated (baseline excluded)
    direction: str
    initial_design: list[dict[str, Any]]
    target_descriptor: dict[str, float] | None = None


class Optimizer(ABC):
    name: str = "abstract"
    version: str = "1"

    @abstractmethod
    def suggest(self, ctx: SuggestContext) -> Proposal | None:
        """Return the next legal, unvisited candidate, or None when the space is exhausted."""

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "version": self.version}


def shared_initial_design(space: SearchSpace, seed: int, n: int, exclude: set[str]) -> list[dict[str, Any]]:
    """Seeded design shared by every method that uses the same optimizer seed.

    Depends only on (space, seed, n, excluded ids), so random search, TPE and
    the transfer method start from common random numbers in a comparison.
    """
    if n <= 0:
        return []
    rng = random.Random(derive_seed("initial_design", seed))
    out: list[dict[str, Any]] = []
    if space.is_finite():
        pool = [c for c in space.enumerate() if candidate_id(c) not in exclude]
        rng.shuffle(pool)
        return pool[:n]
    seen = set(exclude)
    tries = 0
    while len(out) < n and tries < 100 * n:
        c = space.sample(rng)
        cid = candidate_id(c)
        tries += 1
        if cid in seen:
            continue
        seen.add(cid)
        out.append(c)
    return out


def next_initial(ctx: SuggestContext, limit: int | None = None) -> Proposal | None:
    design = ctx.initial_design if limit is None else ctx.initial_design[:limit]
    for i, c in enumerate(design):
        if candidate_id(c) not in ctx.visited:
            return Proposal(dict(c), "initial_design", {"design_index": i})
    return None


def random_unvisited(ctx: SuggestContext, salt: str, source: str) -> Proposal | None:
    rng = random.Random(derive_seed(salt, ctx.seed, ctx.n_suggested))
    if ctx.space.is_finite():
        pool = [c for c in ctx.space.enumerate() if candidate_id(c) not in ctx.visited]
        if not pool:
            return None
        return Proposal(pool[rng.randrange(len(pool))], source, {"rng_salt": salt, "index": ctx.n_suggested})
    for _ in range(1000):
        c = ctx.space.sample(rng)
        if candidate_id(c) not in ctx.visited:
            return Proposal(c, source, {"rng_salt": salt, "index": ctx.n_suggested})
    return None
