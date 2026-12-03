"""Backend protocol: capability discovery, validation, execution, ingestion and cleanup.

The study engine owns identity, budgets, persistence and timeouts; a backend
owns only "apply this configuration, run this workload, return raw evidence".
Every backend returns raw per-request records so that *all* metrics, for every
backend, are computed by the same code in :mod:`titan_inference.metrics`.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import MeasurementSection, TimeoutsSection
from ..records import AttemptOutcome
from ..workload import Workload
from . import ParameterRule


@dataclass
class BackendCapabilities:
    kind: str
    measurement_origin: str
    verification_level: str  # highest level this backend's path has reached in this environment
    controls_server: bool
    parameters: dict[str, ParameterRule]
    max_context_tokens: int | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "measurement_origin": self.measurement_origin,
            "verification_level": self.verification_level,
            "controls_server": self.controls_server,
            "parameters": sorted(self.parameters),
            "max_context_tokens": self.max_context_tokens,
            "notes": list(self.notes),
        }


def _no_register(info: dict[str, Any]) -> Any:
    return None


def _no_update(proc_id: Any, status: str, detail: Any = None) -> None:
    return None


def _no_log(kind: str, payload: dict[str, Any]) -> None:
    return None


@dataclass
class AttemptContext:
    study_id: str
    trial_id: str
    attempt_id: str
    phase: str  # search | confirmation
    repetition_index: int
    candidate_id: str
    params: dict[str, Any]
    workload: Workload
    seed: int
    timeouts: TimeoutsSection
    measurement: MeasurementSection
    attempt_dir: Path
    cancel_event: threading.Event
    deadline_monotonic: float
    retry_index: int = 0  # 0 for the first try of a repetition, 1.. for retries
    register_process: Callable[[dict[str, Any]], Any] = _no_register
    update_process: Callable[..., None] = _no_update  # (proc_id, status, detail=None)
    log_event: Callable[[str, dict[str, Any]], None] = _no_log


class Backend(ABC):
    kind: str = "abstract"
    # Live measurements need the host to themselves (see hostlock.py); simulated/replayed work shares it.
    exclusive_host: bool = False

    @abstractmethod
    def capabilities(self) -> BackendCapabilities: ...

    def preflight(self) -> list[str]:
        """Check the environment before a study starts. Raise CapabilityError when unusable.

        Returns informational notes (versions found, verified flags) to record in the manifest.
        """
        return []

    def prepare(
        self,
        run_dir: Path,
        log_event: Callable[[str, dict[str, Any]], None],
        *,
        register_process: Callable[[dict[str, Any]], Any] = _no_register,
        update_process: Callable[..., None] = _no_update,
    ) -> dict[str, Any] | None:
        """One-off study preparation inside the first session (e.g. quality reference outputs).

        Any process started here must be recorded with ``register_process`` (and closed with
        ``update_process``) exactly like an attempt's server, so that recovery can stop it after a crash.
        """
        return None

    def validate_candidate(self, params: dict[str, Any]) -> list[str]:
        problems = []
        rules = self.capabilities().parameters
        for k, v in params.items():
            rule = rules.get(k)
            if rule is None:
                problems.append(f"backend {self.kind!r} cannot apply parameter {k!r}")
                continue
            msg = rule.check(v)
            if msg:
                problems.append(f"{k}={v!r} {msg}")
        return problems

    @abstractmethod
    def evaluate(self, ctx: AttemptContext) -> AttemptOutcome: ...

    def close(self) -> None:  # noqa: B027 - optional hook with a no-op default
        """Release resources owned by this backend instance (owned processes are stopped per attempt)."""
        return None
