"""Optimizer registry. Requesting an unavailable optimizer fails; nothing is substituted."""

from __future__ import annotations

from typing import Any

from .base import Observation, Optimizer, Proposal, SuggestContext, shared_initial_design


def create_optimizer(config: Any, *, run_dir: Any = None) -> Optimizer:
    opt = config.optimizer
    if opt.kind == "random":
        from .random_search import RandomSearch

        return RandomSearch()
    if opt.kind == "grid":
        from .random_search import GridSearch

        return GridSearch()
    if opt.kind == "tpe":
        from .tpe import TPEOptimizer

        return TPEOptimizer(opt.tpe)
    if opt.kind == "transfer":
        from .transfer import TransferWarmStart

        return TransferWarmStart(config)
    raise KeyError(opt.kind)


__all__ = ["Observation", "Optimizer", "Proposal", "SuggestContext", "create_optimizer", "shared_initial_design"]
