"""Uninformed baselines: seeded random search (without replacement) and exhaustive grid search."""

from __future__ import annotations

from ..searchspace import candidate_id
from .base import Optimizer, Proposal, SuggestContext, next_initial, random_unvisited


class RandomSearch(Optimizer):
    """Shared initial design first, then uniform sampling of unvisited legal candidates."""

    name = "random"
    version = "1"

    def suggest(self, ctx: SuggestContext) -> Proposal | None:
        p = next_initial(ctx)
        if p is not None:
            return p
        return random_unvisited(ctx, "random", "random")


class GridSearch(Optimizer):
    """Every legal candidate of a finite space in deterministic enumeration order.

    Used to build reference sweeps and source-task priors; it ignores the
    initial design because it visits everything anyway.
    """

    name = "grid"
    version = "1"

    def suggest(self, ctx: SuggestContext) -> Proposal | None:
        for i, c in enumerate(ctx.space.enumerate()):
            if candidate_id(c) not in ctx.visited:
                return Proposal(c, "grid", {"grid_index": i})
        return None
