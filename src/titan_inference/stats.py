"""Small, explicit statistics used by comparison reports (seeded, dependency-free).

The experimental unit for every interval here is a *campaign* (one search run with one
seed), never an individual request: thousands of correlated requests inside one run are not
independent optimisation experiments.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence


def mean(xs: Sequence[float]) -> float | None:
    return statistics.fmean(xs) if xs else None


def bootstrap_mean_ci(
    xs: Sequence[float], *, n_boot: int = 10_000, level: float = 0.95, seed: int = 0
) -> tuple[float | None, float | None, float | None]:
    """Percentile bootstrap CI of the mean over campaigns. Returns (mean, low, high)."""
    if not xs:
        return None, None, None
    if len(xs) == 1:
        return float(xs[0]), None, None
    rng = random.Random(seed)
    n = len(xs)
    boots = sorted(statistics.fmean(xs[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
    lo = boots[int(math.floor((1 - level) / 2 * n_boot))]
    hi = boots[min(n_boot - 1, int(math.ceil((1 + level) / 2 * n_boot)) - 1)]
    return statistics.fmean(xs), lo, hi


def censored_summary(times: Sequence[int | None], budget: int) -> dict[str, float | int | None]:
    """Attempts-to-target with right censoring at the budget.

    ``None`` means the campaign never reached the target within ``budget``. The median is
    reported only when more than half the campaigns succeeded (otherwise it is ``> budget``);
    successes are never averaged on their own as if they were unconditional.
    """
    n = len(times)
    ok = sorted(t for t in times if t is not None)
    frac = len(ok) / n if n else None
    median = None
    if n and len(ok) * 2 > n:
        # strict majority: the (upper) middle value is then a success; at exactly 50 % the median is "> budget"
        all_sorted = ok + [budget + 1] * (n - len(ok))
        median = all_sorted[n // 2]
    return {"n": n, "successes": len(ok), "success_fraction": frac, "median_attempts": median, "censored_at": budget}
