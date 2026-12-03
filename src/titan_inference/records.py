"""Record types and controlled vocabularies shared by backends, the engine, reports and verify.

Four axes are deliberately independent (see docs/methodology.md):

* ``execution_status`` — did the attempt run to completion?
* ``feasibility``      — did a completed candidate satisfy the declared constraints?
* ``quality_status``   — was output quality checked, and did it pass?
* ``verification_level`` — what kind of evidence supports a component's correctness?

``measurement_origin`` says where a number came from; a ``predicted`` value can
never enter a table of observations, and only the study's declared evaluation
origin can establish an incumbent.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

EXECUTION_STATUSES = ("pending", "running", "succeeded", "failed", "interrupted", "cancelled", "skipped")
TERMINAL_EXECUTION_STATUSES = ("succeeded", "failed", "interrupted", "cancelled", "skipped")
FEASIBILITY = ("feasible", "infeasible", "unknown")
QUALITY_STATUSES = ("passed", "failed", "not_assessed", "not_applicable")
VERIFICATION_LEVELS = (
    "configuration_only",
    "unit_tested",
    "integration_tested",
    "cpu_executed",
    "endpoint_executed",
    "gpu_executed",
)
MEASUREMENT_ORIGINS = (
    "simulated",
    "measured_local_cpu",
    "measured_local_gpu",
    "measured_remote_endpoint",
    "replayed_measured",
    "predicted",
)
WORKLOAD_ORIGINS = ("synthetic_test_fixture", "generated_prompts", "public_dataset", "authorized_user_data")
REQUEST_STATUSES = ("succeeded", "failed", "timeout", "not_issued", "cancelled")
FAILURE_CLASSES = ("transient", "deterministic", "unknown")
OUTPUT_TOKEN_SOURCES = ("server_usage", "client_token_count", "simulator", "tool_export")


@dataclass
class RequestRecord:
    """One logical request of a measurement cohort. Times are seconds relative to the cohort origin."""

    request_id: str
    status: str
    component: str | None = None
    scheduled_offset_s: float | None = None
    issued_offset_s: float | None = None
    first_content_offset_s: float | None = None
    last_content_offset_s: float | None = None
    completed_offset_s: float | None = None
    prompt_tokens_planned: int | None = None
    prompt_tokens_observed: int | None = None
    max_output_tokens: int | None = None
    output_tokens: int | None = None
    output_tokens_source: str | None = None
    error: str | None = None
    # True only when every content chunk is known to carry exactly one token.
    token_timestamps: bool = False
    content_chunks: int | None = None
    chunk_offsets_s: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d.get("chunk_offsets_s") is None:
            d.pop("chunk_offsets_s", None)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RequestRecord:
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown request-record fields: {sorted(unknown)}")
        return cls(**d)


def validate_request_records(records: list[RequestRecord]) -> list[str]:
    """Return consistency problems; an empty list means the records can support metrics."""
    problems: list[str] = []
    seen: set[str] = set()
    for r in records:
        rid = r.request_id
        if rid in seen:
            problems.append(f"duplicate request_id {rid!r}")
        seen.add(rid)
        if r.status not in REQUEST_STATUSES:
            problems.append(f"{rid}: unknown status {r.status!r}")
            continue
        for name in (
            "scheduled_offset_s",
            "issued_offset_s",
            "first_content_offset_s",
            "last_content_offset_s",
            "completed_offset_s",
        ):
            v = getattr(r, name)
            if v is not None and (not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v)):
                problems.append(f"{rid}: {name} is not a finite number ({v!r})")
        if any(p.startswith(f"{rid}:") for p in problems):
            continue
        if r.status == "not_issued":
            if r.issued_offset_s is not None:
                problems.append(f"{rid}: not_issued request has an issue time")
            continue
        if r.issued_offset_s is None:
            problems.append(f"{rid}: status {r.status} requires issued_offset_s")
            continue
        if r.completed_offset_s is None and r.status != "cancelled":
            problems.append(f"{rid}: status {r.status} requires a terminal completed_offset_s")
        if r.completed_offset_s is not None and r.completed_offset_s < r.issued_offset_s:
            problems.append(f"{rid}: completes before it was issued (negative latency)")
        if r.first_content_offset_s is not None:
            if r.first_content_offset_s < r.issued_offset_s:
                problems.append(f"{rid}: first content before issue (negative TTFT)")
            if r.last_content_offset_s is not None and r.last_content_offset_s < r.first_content_offset_s:
                problems.append(f"{rid}: last content precedes first content")
        if r.status == "succeeded":
            if r.output_tokens is None:
                problems.append(f"{rid}: succeeded without an output token count")
            elif r.output_tokens < 0:
                problems.append(f"{rid}: negative output token count")
            if r.output_tokens and r.output_tokens > 0 and r.first_content_offset_s is None:
                problems.append(f"{rid}: produced tokens but has no first-content time")
        if r.output_tokens_source is not None and r.output_tokens_source not in OUTPUT_TOKEN_SOURCES:
            problems.append(f"{rid}: unknown output_tokens_source {r.output_tokens_source!r}")
    return problems


@dataclass
class ArtifactRef:
    name: str
    path: str  # relative to the study directory
    sha256: str
    bytes: int
    description: str = ""


@dataclass
class AttemptOutcome:
    """What a backend returns for one attempt. The engine adds identity, budget and timing."""

    execution_status: str  # succeeded | failed | cancelled
    measurement_origin: str
    requests: list[RequestRecord] = field(default_factory=list)
    failure_class: str | None = None
    failure_message: str | None = None
    startup_seconds: float | None = None
    warmup_seconds: float | None = None
    measurement_seconds: float | None = None
    teardown_seconds: float | None = None
    effective_config: dict[str, Any] | None = None
    effective_config_verified: bool | None = None
    environment: dict[str, Any] = field(default_factory=dict)
    quality: dict[str, Any] = field(default_factory=lambda: {"status": "not_assessed", "reason": "not checked"})
    warnings: list[str] = field(default_factory=list)
    raw_files: dict[str, str] = field(default_factory=dict)  # artifact name -> absolute path written by backend

    def summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("requests", None)
        d.pop("raw_files", None)
        return d
