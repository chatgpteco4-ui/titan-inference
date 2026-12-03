"""Budget model: attempts, active time, failure circuit breaker and the confirmation reservation.

Accounting policy (tested in tests/unit/test_searchspace_budgets_optimizers.py)
--------------------------------------------------------
* An attempt is **consumed** at the moment it is committed to launch
  (``pending -> running``), before the backend starts. A crash after that
  point leaves an ``interrupted`` attempt that still counts. An attempt that
  was allocated but never launched is ``cancelled`` and costs nothing.
* The search phase may consume at most ``max_trial_attempts -
  confirmation_attempts_reserved``; the confirmation phase may use whatever the
  total cap still allows (at least the reservation).
* Resume never resets anything: consumption is recomputed from the attempt
  table and active time from closed sessions plus the current session.
* Active time is wall time while a TITAN process is executing the study
  (start-up, warm-up, evaluation, optimiser computation, confirmation). A
  stopped gap between sessions is not counted; a crashed session is bounded
  by its last heartbeat.
* The time budget is a *launch rule*: a new attempt starts only when the
  remaining active time covers the worst attempt duration observed so far for
  that attempt *and* for every still-reserved confirmation attempt. Before any
  attempt has been observed there is no estimate, so the first launch only
  requires ``trial_seconds`` for itself. An in-flight attempt is not killed for
  the study budget; it is bounded by ``trial_seconds``, so the largest possible
  overrun is one ``trial_seconds``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class BudgetSnapshot:
    max_trial_attempts: int
    confirmation_reserved: int
    consumed_total: int
    consumed_search: int
    consumed_confirmation: int
    max_active_seconds: float
    active_seconds_used: float
    max_consecutive_failures: int
    consecutive_failures: int

    @property
    def search_allowance(self) -> int:
        return self.max_trial_attempts - self.confirmation_reserved

    @property
    def search_remaining(self) -> int:
        return max(0, self.search_allowance - self.consumed_search)

    @property
    def total_remaining(self) -> int:
        return max(0, self.max_trial_attempts - self.consumed_total)

    @property
    def active_seconds_remaining(self) -> float:
        return max(0.0, self.max_active_seconds - self.active_seconds_used)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["search_allowance"] = self.search_allowance
        d["search_remaining"] = self.search_remaining
        d["total_remaining"] = self.total_remaining
        d["active_seconds_used"] = round(self.active_seconds_used, 6)
        d["active_seconds_remaining"] = round(self.active_seconds_remaining, 6)
        return d


def time_allows_launch(
    snapshot: BudgetSnapshot,
    *,
    worst_attempt_seconds: float | None,
    confirmation_attempts_still_reserved: int,
    trial_seconds: float | None = None,
) -> bool:
    """``worst_attempt_seconds`` is None before any attempt was observed (then only the attempt itself counts)."""
    if worst_attempt_seconds is None:
        needed = float(trial_seconds or 0.0)
    else:
        needed = worst_attempt_seconds * (1 + max(0, confirmation_attempts_still_reserved))
    return snapshot.active_seconds_remaining >= needed


def search_stop_reason(
    snapshot: BudgetSnapshot,
    *,
    attempts_needed: int,
    worst_attempt_seconds: float | None,
    trial_seconds: float | None = None,
) -> str | None:
    """Why the search phase must not launch another attempt, or None if it may."""
    if snapshot.search_remaining < attempts_needed:
        return "attempt_budget_exhausted"
    if snapshot.consecutive_failures >= snapshot.max_consecutive_failures:
        return "consecutive_failure_limit"
    if not time_allows_launch(
        snapshot,
        worst_attempt_seconds=worst_attempt_seconds,
        confirmation_attempts_still_reserved=snapshot.confirmation_reserved,
        trial_seconds=trial_seconds,
    ):
        return "active_time_budget_exhausted"
    return None
