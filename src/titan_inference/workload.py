"""Deterministic workload generation, checksums and pre-measurement descriptors.

A workload is generated once per (spec, seed, purpose) and saved with the
study. Its checksum covers the full request list, so two studies that claim
the same workload can be checked byte-for-byte. Descriptors are computed only
from the planned workload — never from performance measurements — so they
are legitimately available *before* a target workload is tuned.
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import asdict, dataclass
from typing import Any

from .canonical import canonical_hash, derive_seed
from .config import LengthDist, WorkloadSection

# Very common English words; in BPE vocabularies these are almost always single
# tokens when preceded by a space, so generated prompts track their planned
# length closely. Live backends record the server-reported token counts anyway.
_WORDS = (
    "the of and to in is it that for was on are as with his they at be this from have or by one had not but "
    "what all were when we there can an your which their said if do will each about how up out them then she "
    "many some so these would other into has more her two like him see time could no make than first been its "
    "who now people my made over did down only way find use may water long little very after words called just "
    "where most know get through back much go good new write our me man too any day same right look think also "
    "around another came come work three must because does part even place well such here take why help put "
    "different away again off went old number great tell men say small every found still between name should "
    "home big give air line set own under read last never us left end along while might next sound below saw "
    "something thought both few those always show large often together asked house world going want school "
    "important until form food keep children feet land side without boy once animal life enough took four head "
    "above kind began almost live page got earth need far hand high year mother light country father let night "
    "picture being study second soon story since white ever paper hard near sentence better best across during "
    "today however sure knew try told young sun thing whole hear example heard several change answer room sea "
    "against top turned learn point city play toward five himself usually money seen car morning"
).split()


@dataclass(frozen=True)
class PlannedRequest:
    request_id: str
    component: str
    scheduled_offset_s: float | None  # None for closed-loop arrivals (issued when a slot frees)
    prompt_tokens: int
    max_output_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Workload:
    spec_id: str
    purpose: str
    seed: int
    origin: str
    arrival_process: str
    rate_per_s: float | None
    concurrency: int | None
    force_output_length: bool
    streaming: bool
    requests: tuple[PlannedRequest, ...]
    warmup: tuple[PlannedRequest, ...]

    @property
    def checksum(self) -> str:
        return canonical_hash(self.identity())

    def identity(self) -> dict[str, Any]:
        return {
            "spec_id": self.spec_id,
            "purpose": self.purpose,
            "seed": self.seed,
            "origin": self.origin,
            "arrival": {
                "process": self.arrival_process,
                "rate_per_s": self.rate_per_s,
                "concurrency": self.concurrency,
            },
            "force_output_length": self.force_output_length,
            "streaming": self.streaming,
            "requests": [r.to_dict() for r in self.requests],
            "warmup": [r.to_dict() for r in self.warmup],
        }

    def to_document(self) -> dict[str, Any]:
        doc = self.identity()
        doc["checksum"] = self.checksum
        doc["summary"] = summarize(self)
        doc["descriptor"] = descriptor(self)
        return doc


def _sample_length(dist: LengthDist, rng: random.Random) -> int:
    d = dist.distribution
    if d == "fixed":
        return int(dist.value)  # type: ignore[arg-type]
    if d == "uniform":
        return rng.randint(int(dist.low), int(dist.high))  # type: ignore[arg-type]
    if d == "choice":
        values = list(dist.values or [])
        weights = list(dist.weights) if dist.weights else [1.0] * len(values)
        return int(rng.choices(values, weights=weights, k=1)[0])
    # lognormal parameterised by its median; clipped to [low, high]
    mu = math.log(float(dist.median))  # type: ignore[arg-type]
    v = int(round(math.exp(rng.gauss(mu, float(dist.sigma)))))  # type: ignore[arg-type]
    return max(int(dist.low), min(int(dist.high), v))  # type: ignore[arg-type]


def build_workload(spec: WorkloadSection, *, purpose: str = "search", seed: int | None = None) -> Workload:
    """Generate the deterministic request list.

    ``purpose`` separates the search cohort from the independent confirmation
    cohort: confirmation uses a seed derived from the workload seed, so it is a
    fresh sample from the *same* declared distribution.
    """
    if purpose not in ("search", "confirmation"):
        raise ValueError(f"unknown workload purpose {purpose!r}")
    base_seed = spec.seed if seed is None else seed
    eff_seed = base_seed if purpose == "search" else derive_seed("confirmation", base_seed)
    rng = random.Random(eff_seed)
    comps = spec.components()
    weights = [c.weight for c in comps]

    def make(prefix: str, n: int, open_loop: bool) -> tuple[PlannedRequest, ...]:
        out = []
        t = 0.0
        for i in range(n):
            comp = comps[rng.choices(range(len(comps)), weights=weights, k=1)[0]] if len(comps) > 1 else comps[0]
            p = _sample_length(comp.prompt_tokens, rng)
            o = _sample_length(comp.output_tokens, rng)
            offset: float | None
            if not open_loop:
                offset = None
            elif spec.arrival.process == "uniform":
                offset = round(i / float(spec.arrival.rate_per_s), 9)  # type: ignore[arg-type]
            else:  # poisson: first request at t=0, exponential gaps afterwards
                if i > 0:
                    t += rng.expovariate(float(spec.arrival.rate_per_s))  # type: ignore[arg-type]
                offset = round(t, 9)
            out.append(PlannedRequest(f"{prefix}{i:05d}", comp.name, offset, p, o))
        return tuple(out)

    open_loop = spec.arrival.process != "closed_loop"
    warm = make("w", spec.warmup_requests, open_loop)
    reqs = make("r", spec.num_requests, open_loop)
    return Workload(
        spec_id=spec.id,
        purpose=purpose,
        seed=eff_seed,
        origin=spec.origin,
        arrival_process=spec.arrival.process,
        rate_per_s=spec.arrival.rate_per_s,
        concurrency=spec.arrival.concurrency,
        force_output_length=spec.force_output_length,
        streaming=spec.streaming,
        requests=reqs,
        warmup=warm,
    )


def prompt_text(request_id: str, n_tokens: int, *, salt: int = 0) -> str:
    """Deterministic pseudo-text of ``n_tokens`` common words (distinct per request id)."""
    rng = random.Random(derive_seed("prompt", request_id, n_tokens, salt))
    return " ".join(_WORDS[rng.randrange(len(_WORDS))] for _ in range(n_tokens))


def _dist(values: list[int]) -> dict[str, float]:
    if not values:
        return {"n": 0}
    s = sorted(values)
    mean = statistics.fmean(s)
    sd = statistics.pstdev(s) if len(s) > 1 else 0.0

    def q(p: float) -> int:
        k = max(1, math.ceil(p * len(s) - 1e-12))
        return s[k - 1]

    return {
        "n": len(s),
        "min": s[0],
        "p50": q(0.5),
        "p90": q(0.9),
        "max": s[-1],
        "mean": round(mean, 6),
        "std": round(sd, 6),
    }


def summarize(w: Workload) -> dict[str, Any]:
    prompts = [r.prompt_tokens for r in w.requests]
    outputs = [r.max_output_tokens for r in w.requests]
    comps: dict[str, int] = {}
    for r in w.requests:
        comps[r.component] = comps.get(r.component, 0) + 1
    out: dict[str, Any] = {
        "num_requests": len(w.requests),
        "num_warmup_requests": len(w.warmup),
        "prompt_tokens": _dist(prompts),
        "max_output_tokens": _dist(outputs),
        "component_counts": comps,
    }
    if w.arrival_process != "closed_loop" and len(w.requests) > 1:
        last = w.requests[-1].scheduled_offset_s or 0.0
        out["planned_offer_duration_s"] = round(last, 6)
        out["planned_rate_per_s"] = round((len(w.requests) - 1) / last, 6) if last > 0 else None
    return out


def descriptor(w: Workload) -> dict[str, float]:
    """Pre-measurement workload features used by transfer retrieval.

    ``log_offered_load`` uses the request rate for open-loop workloads and the
    concurrency for closed-loop ones; mixing the two kinds in one transfer
    study is rejected by the transfer module.
    """
    prompts = [r.prompt_tokens for r in w.requests]
    outputs = [r.max_output_tokens for r in w.requests]
    mp, mo = statistics.fmean(prompts), statistics.fmean(outputs)
    cvp = statistics.pstdev(prompts) / mp if len(prompts) > 1 else 0.0
    cvo = statistics.pstdev(outputs) / mo if len(outputs) > 1 else 0.0
    if w.arrival_process == "closed_loop":
        load = float(w.concurrency or 1)
    elif w.rate_per_s is None:  # pragma: no cover - rejected by configuration validation
        raise ValueError("an open-loop workload needs an arrival rate")
    else:
        load = w.rate_per_s
    return {
        "log_mean_prompt_tokens": round(math.log(mp), 9),
        "log_mean_output_tokens": round(math.log(mo), 9),
        "log_offered_load": round(math.log(load), 9),
        "cv_prompt_tokens": round(cvp, 9),
        "cv_output_tokens": round(cvo, 9),
        "log_mean_total_tokens": round(math.log(mp + mo), 9),
    }
