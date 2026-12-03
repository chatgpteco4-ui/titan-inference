"""Versioned study configuration: typed schema, overrides, semantic validation, identities.

Validation happens in two stages, both before any expensive work:

1. *Structural* (pydantic): types, ranges, required fields, and unknown keys —
   every section forbids extra keys, so a misspelled setting fails instead of
   silently changing an experiment.
2. *Semantic* (:func:`semantic_errors`): relationships between sections —
   objective/direction consistency, goodput needing a per-request rule,
   budgets that leave a usable search allowance, timeout ordering, baseline
   legality, path authorisation and endpoint load-test authorisation.

Units are part of field names (``_ms``, ``_seconds``, ``_per_s``, ``_tokens``).
"""

from __future__ import annotations

import copy
import ipaddress
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, Union
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .canonical import canonical_hash, sha256_file
from .errors import ConfigError
from .searchspace import CategoricalParam, FloatParam, IntegerParam, ParamSpec, Scalar, SearchSpace

SCHEMA_VERSION = 1

# Objective name -> (required direction, unit). All v1 objectives are rates to maximise.
OBJECTIVES: dict[str, tuple[str, str]] = {
    "request_goodput": ("maximize", "requests/s"),
    "request_throughput": ("maximize", "requests/s"),
    "output_token_throughput": ("maximize", "tokens/s"),
    "qualified_token_goodput": ("maximize", "tokens/s"),
}
GOODPUT_OBJECTIVES = {"request_goodput", "qualified_token_goodput"}

# Fields that identify presentation or location rather than the experimental protocol.
NON_PROTOCOL_FIELDS: tuple[tuple[str, ...], ...] = (
    ("artifacts", "output_directory"),
    ("study", "description"),
    ("workload", "description"),
)

_NAME = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
_CREDENTIAL_KEY = re.compile(r"(api[_-]?key|token|secret|password|bearer)$", re.IGNORECASE)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


# --------------------------------------------------------------------------- study
class StudySection(_Strict):
    name: Annotated[str, Field(pattern=_NAME)]
    seed: Annotated[int, Field(ge=0, lt=2**63)]
    objective: Literal["request_goodput", "request_throughput", "output_token_throughput", "qualified_token_goodput"]
    direction: Literal["maximize", "minimize"]
    kind: Literal["performance_only"] = "performance_only"
    description: str = ""


# --------------------------------------------------------------------------- backends
class SyntheticBackendConfig(_Strict):
    """Discrete-event simulation of a continuous-batching server. Output is *simulated*."""

    kind: Literal["synthetic"]
    scenario: Literal["constrained-serving-surface-v1"] = "constrained-serving-surface-v1"
    noise_sigma: Annotated[float, Field(ge=0.0, le=0.5)] = 0.05
    request_error_rate: Annotated[float, Field(ge=0.0, lt=0.5)] = 0.002
    transient_startup_failure_rate: Annotated[float, Field(ge=0.0, lt=1.0)] = 0.0
    simulated_wall_seconds_per_attempt: Annotated[float, Field(ge=0.0, le=120.0)] = 0.0
    kv_capacity_tokens: Annotated[int, Field(ge=256)] = 16384
    max_context_tokens: Annotated[int, Field(ge=16)] = 4096


class ReplayBackendConfig(_Strict):
    """Return recorded historical measurements for exact configurations only."""

    kind: Literal["replay"]
    dataset: str
    mode: Literal["exact"] = "exact"


class ModelSource(_Strict):
    repository: str
    revision: str
    file: str | None = None
    sha256: Annotated[str | None, Field(pattern=r"^[0-9a-f]{64}$")] = None
    license: str
    tokenizer_repository: str | None = None
    tokenizer_revision: str | None = None


class NativeLoadGenerator(_Strict):
    """TITAN's stdlib streaming client (one thread per in-flight request)."""

    kind: Literal["native"] = "native"
    cpu_affinity: list[Annotated[int, Field(ge=0)]] | None = None


class AIPerfLoadGenerator(_Strict):
    """Delegate load generation and measurement to the AIPerf CLI (optional extra)."""

    kind: Literal["aiperf"]
    executable: str = "aiperf"
    tokenizer: str
    workers_max: Annotated[int | None, Field(ge=1)] = None
    cpu_affinity: list[Annotated[int, Field(ge=0)]] | None = None
    extra_args: list[str] = Field(default_factory=list)


LoadGenerator = Annotated[Union[NativeLoadGenerator, AIPerfLoadGenerator], Field(discriminator="kind")]


class QualityCheck(_Strict):
    """Greedy reference-output comparison for serving-only changes (not a model-quality benchmark)."""

    enabled: bool = True
    num_prompts: Annotated[int, Field(ge=1, le=64)] = 4
    max_tokens: Annotated[int, Field(ge=1, le=256)] = 16
    min_exact_match_rate: Annotated[float, Field(ge=0.0, le=1.0)] = 0.75


class LlamaCppBackendConfig(_Strict):
    """A task-owned llama.cpp ``llama-server`` started per attempt on loopback."""

    kind: Literal["llamacpp"]
    server_binary: str
    model_path: str
    model_alias: Annotated[str, Field(pattern=_NAME)] = "titan-model"
    model_source: ModelSource
    endpoint: Literal["completions"] = "completions"
    threads: Annotated[int, Field(ge=1, le=256)] = 1
    server_cpu_affinity: list[Annotated[int, Field(ge=0)]] | None = None
    ctx_size_per_slot: Annotated[int, Field(ge=64, le=131072)] = 1024
    fixed_args: list[str] = Field(default_factory=list)
    load_generator: LoadGenerator = Field(default_factory=NativeLoadGenerator)
    quality_check: QualityCheck = Field(default_factory=QualityCheck)


class VllmBackendConfig(_Strict):
    """A task-owned ``vllm serve`` process (GPU). Templates stay incomplete until configured."""

    kind: Literal["vllm"]
    executable: str = "vllm"
    model: str
    model_source: ModelSource
    dtype: Literal["auto", "float16", "bfloat16"] = "auto"
    gpu_memory_utilization: Annotated[float, Field(gt=0.0, le=0.98)] = 0.85
    max_model_len: Annotated[int, Field(ge=128)]
    fixed_args: list[str] = Field(default_factory=list)
    load_generator: LoadGenerator = Field(default_factory=NativeLoadGenerator)
    quality_check: QualityCheck = Field(default_factory=QualityCheck)
    template_incomplete: bool = False


class EndpointAuthorization(_Strict):
    """Explicit permission to send load to a pre-existing endpoint TITAN does not own."""

    owner: Literal["self", "organisation"]
    authorized_by: Annotated[str, Field(min_length=1)]
    max_request_rate_per_s: Annotated[float, Field(gt=0)]
    max_concurrency: Annotated[int, Field(ge=1)]
    allow_non_loopback: bool = False


class OpenAIEndpointBackendConfig(_Strict):
    """Observe an existing OpenAI-compatible endpoint (characterisation only; no tuning)."""

    kind: Literal["openai_endpoint"]
    base_url: str
    model: str
    endpoint: Literal["completions"] = "completions"
    api_key_env: Annotated[str | None, Field(pattern=r"^[A-Z_][A-Z0-9_]*$")] = None
    authorization: EndpointAuthorization
    hardware_verified: bool = False
    hardware_description: str | None = None
    load_generator: LoadGenerator = Field(default_factory=NativeLoadGenerator)


BackendConfig = Annotated[
    Union[
        SyntheticBackendConfig,
        ReplayBackendConfig,
        LlamaCppBackendConfig,
        VllmBackendConfig,
        OpenAIEndpointBackendConfig,
    ],
    Field(discriminator="kind"),
]


# --------------------------------------------------------------------------- workload
class LengthDist(_Strict):
    """Token-length distribution. All variants produce integers >= 1."""

    distribution: Literal["fixed", "uniform", "lognormal", "choice"]
    value: Annotated[int | None, Field(ge=1)] = None
    low: Annotated[int | None, Field(ge=1)] = None
    high: Annotated[int | None, Field(ge=1)] = None
    median: Annotated[float | None, Field(gt=0)] = None
    sigma: Annotated[float | None, Field(ge=0, le=3)] = None
    values: list[Annotated[int, Field(ge=1)]] | None = None
    weights: list[Annotated[float, Field(gt=0)]] | None = None

    @model_validator(mode="after")
    def _check(self) -> LengthDist:
        d = self.distribution
        need = {
            "fixed": ("value",),
            "uniform": ("low", "high"),
            "lognormal": ("median", "sigma", "low", "high"),
            "choice": ("values",),
        }[d]
        allowed = set(need) | ({"weights"} if d == "choice" else set())
        for name in ("value", "low", "high", "median", "sigma", "values", "weights"):
            present = getattr(self, name) is not None
            if name in need and not present:
                raise ValueError(f"{d} distribution requires '{name}'")
            if present and name not in allowed:
                raise ValueError(f"'{name}' is not used by the {d} distribution")
        if self.low is not None and self.high is not None and self.low > self.high:
            raise ValueError(f"low={self.low} > high={self.high}")
        if d == "choice" and self.weights is not None and len(self.weights) != len(self.values or []):
            raise ValueError("weights must have the same length as values")
        return self

    def max_value(self) -> int:
        if self.distribution == "fixed":
            return int(self.value)  # type: ignore[arg-type]
        if self.distribution == "choice":
            return max(self.values or [1])
        return int(self.high)  # type: ignore[arg-type]


class MixtureComponent(_Strict):
    name: Annotated[str, Field(pattern=_NAME)]
    weight: Annotated[float, Field(gt=0)]
    prompt_tokens: LengthDist
    output_tokens: LengthDist


class Arrival(_Strict):
    process: Literal["poisson", "uniform", "closed_loop"]
    rate_per_s: Annotated[float | None, Field(gt=0)] = None
    concurrency: Annotated[int | None, Field(ge=1, le=4096)] = None

    @model_validator(mode="after")
    def _check(self) -> Arrival:
        if self.process in ("poisson", "uniform"):
            if self.rate_per_s is None:
                raise ValueError(f"{self.process} arrivals require rate_per_s")
            if self.concurrency is not None:
                raise ValueError("concurrency applies only to closed_loop arrivals")
        else:
            if self.concurrency is None:
                raise ValueError("closed_loop arrivals require concurrency")
            if self.rate_per_s is not None:
                raise ValueError("rate_per_s applies only to open-loop arrivals")
        return self


class WorkloadSection(_Strict):
    id: Annotated[str, Field(pattern=_NAME)]
    origin: Literal["synthetic_test_fixture", "generated_prompts", "public_dataset", "authorized_user_data"]
    seed: Annotated[int, Field(ge=0, lt=2**63)]
    num_requests: Annotated[int, Field(ge=1, le=100_000)]
    warmup_requests: Annotated[int, Field(ge=0, le=10_000)] = 0
    arrival: Arrival
    prompt_tokens: LengthDist | None = None
    output_tokens: LengthDist | None = None
    mixture: list[MixtureComponent] | None = None
    force_output_length: bool = True
    streaming: bool = True
    prefix_reuse: Literal["none"] = "none"
    description: str = ""

    @model_validator(mode="after")
    def _check(self) -> WorkloadSection:
        simple = self.prompt_tokens is not None or self.output_tokens is not None
        if self.mixture is not None and simple:
            raise ValueError("give either prompt_tokens/output_tokens or mixture, not both")
        if self.mixture is None and (self.prompt_tokens is None or self.output_tokens is None):
            raise ValueError("workload needs prompt_tokens and output_tokens (or a mixture)")
        if self.mixture is not None:
            if not self.mixture:
                raise ValueError("mixture must contain at least one component")
            names = [c.name for c in self.mixture]
            if len(set(names)) != len(names):
                raise ValueError("mixture component names must be unique")
        return self

    def components(self) -> list[MixtureComponent]:
        if self.mixture is not None:
            return list(self.mixture)
        if self.prompt_tokens is None or self.output_tokens is None:  # pragma: no cover - rejected by the validator
            raise ValueError("a workload without a mixture needs prompt_tokens and output_tokens")
        return [
            MixtureComponent(
                name="main",
                weight=1.0,
                prompt_tokens=self.prompt_tokens,
                output_tokens=self.output_tokens,
            )
        ]

    def max_sequence_tokens(self) -> int:
        return max(c.prompt_tokens.max_value() + c.output_tokens.max_value() for c in self.components())


# --------------------------------------------------------------------------- search & optimizer
class BaselineSection(_Strict):
    label: Annotated[str, Field(min_length=1)] = "default"
    params: dict[str, Scalar]
    rationale: str = ""


class TPEOptions(_Strict):
    multivariate: bool = True
    n_ei_candidates: Annotated[int, Field(ge=1, le=1024)] = 24
    max_duplicate_retries: Annotated[int, Field(ge=0, le=64)] = 8


DEFAULT_DESCRIPTOR_FEATURES = [
    "log_mean_prompt_tokens",
    "log_mean_output_tokens",
    "log_offered_load",
    "cv_prompt_tokens",
    "cv_output_tokens",
]


class TransferOptions(_Strict):
    prior: str
    selection: Literal["nearest", "random_sources"] = "nearest"
    k_sources: Annotated[int, Field(ge=1, le=64)] = 2
    configs_per_source: Annotated[int, Field(ge=1, le=64)] = 2
    n_warm_start: Annotated[int, Field(ge=1, le=64)] = 3
    descriptor_features: list[str] = Field(default_factory=lambda: list(DEFAULT_DESCRIPTOR_FEATURES))
    ood_guard: bool = False
    ood_quantile: Annotated[float, Field(gt=0.0, le=1.0)] = 0.95
    then_optimizer: Literal["tpe", "random"] = "tpe"


class OptimizerSection(_Strict):
    kind: Literal["random", "tpe", "transfer", "grid"]
    seed: Annotated[int, Field(ge=0, lt=2**63)]
    initial_design: Literal["shared", "none"] = "shared"
    n_initial: Annotated[int, Field(ge=0, le=1000)] = 4
    repeats_per_candidate: Annotated[int, Field(ge=1, le=10)] = 1
    tpe: TPEOptions = Field(default_factory=TPEOptions)
    transfer: TransferOptions | None = None

    @model_validator(mode="after")
    def _check(self) -> OptimizerSection:
        if self.kind == "transfer" and self.transfer is None:
            raise ValueError("optimizer.kind 'transfer' requires an optimizer.transfer section")
        if self.kind != "transfer" and self.transfer is not None:
            raise ValueError("optimizer.transfer is only valid when optimizer.kind is 'transfer'")
        return self


# --------------------------------------------------------------------------- SLOs, constraints, budget
class UpperBound(_Strict):
    maximum: Annotated[float, Field(gt=0, allow_inf_nan=False)]


class AttainmentBound(_Strict):
    minimum: Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]


class FractionUpperBound(_Strict):
    maximum: Annotated[float, Field(ge=0, lt=1, allow_inf_nan=False)]


class RequestSLOs(_Strict):
    """Per-request qualification rule for goodput (inclusive upper bounds)."""

    ttft_ms: UpperBound | None = None
    end_to_end_ms: UpperBound | None = None
    tpot_ms: UpperBound | None = None

    def is_empty(self) -> bool:
        return self.ttft_ms is None and self.end_to_end_ms is None and self.tpot_ms is None


class Constraints(_Strict):
    """Aggregate feasibility constraints evaluated on pooled candidate measurements."""

    p95_ttft_ms: UpperBound | None = None
    p95_end_to_end_ms: UpperBound | None = None
    p95_tpot_ms: UpperBound | None = None
    issued_request_attainment: AttainmentBound | None = None
    max_failure_rate: FractionUpperBound | None = None


class BudgetSection(_Strict):
    max_trial_attempts: Annotated[int, Field(ge=1, le=100_000)]
    max_active_study_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    max_consecutive_failures: Annotated[int, Field(ge=1)]
    confirmation_attempts_reserved: Annotated[int, Field(ge=0)] = 0
    max_retries_per_repetition: Annotated[int, Field(ge=0, le=2)] = 2


class TimeoutsSection(_Strict):
    startup_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    request_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    trial_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)]


class MeasurementSection(_Strict):
    """Declared measurement policies. Each is a named, documented rule (see docs/methodology.md)."""

    latency_origin: Literal["issued"] = "issued"
    quantile_method: Literal["nearest_rank"] = "nearest_rank"
    tail_pooling: Literal["pooled_failure_censored"] = "pooled_failure_censored"
    candidate_aggregation: Literal["time_weighted_pooled"] = "time_weighted_pooled"
    feasibility_rule: Literal["all_repetitions_executed_and_pooled_constraints"] = (
        "all_repetitions_executed_and_pooled_constraints"
    )
    duration_policy: Literal["finite_cohort_full_drain"] = "finite_cohort_full_drain"
    cache_policy: Literal["fresh_server_per_attempt", "not_applicable"] = "not_applicable"
    interleave_confirmation: bool = True
    max_client_lag_ms: Annotated[float, Field(gt=0)] = 50.0
    retain_chunk_timestamps: bool = False
    # Confirmation verdict: |incumbent/baseline - 1| below this is reported as parity (predeclared).
    parity_tolerance: Annotated[float, Field(ge=0.0, lt=1.0)] = 0.02


class ArtifactsSection(_Strict):
    output_directory: str
    retain_request_records: bool = True
    compress_request_records: bool = False


class StudyConfig(_Strict):
    schema_version: Literal[1]
    study: StudySection
    backend: BackendConfig
    workload: WorkloadSection
    search_space: dict[str, ParamSpec]
    baseline: BaselineSection | None = None
    optimizer: OptimizerSection
    request_slos: RequestSLOs = Field(default_factory=RequestSLOs)
    constraints: Constraints = Field(default_factory=Constraints)
    budget: BudgetSection
    timeouts: TimeoutsSection
    measurement: MeasurementSection = Field(default_factory=MeasurementSection)
    artifacts: ArtifactsSection

    def space(self) -> SearchSpace:
        return SearchSpace(self.search_space)


# --------------------------------------------------------------------------- loading
@dataclass
class LoadedConfig:
    config: StudyConfig
    effective: dict[str, Any]
    source_path: str | None
    source_sha256: str | None
    overrides: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def protocol_hash(self) -> str:
        return protocol_hash(self.effective)

    @property
    def config_hash(self) -> str:
        return canonical_hash(self.effective)


def allowed_roots(base: Path | None = None) -> list[Path]:
    roots = [(base or Path.cwd()).resolve()]
    extra = os.environ.get("TITAN_ALLOWED_ROOTS", "")
    for part in extra.split(os.pathsep):
        if part.strip():
            roots.append(Path(part.strip()).expanduser().resolve())
    return roots


def resolve_authorized_path(raw: str, *, roots: list[Path], base: Path | None = None) -> Path:
    """Resolve ``raw`` (relative paths against ``base``/cwd) and require it to lie within ``roots``.

    Symlinks are resolved first, so a link cannot smuggle a path outside the roots.
    """
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = (base or Path.cwd()) / p
    resolved = p.resolve()
    for root in roots:
        try:
            resolved.relative_to(root)
            return resolved
        except ValueError:
            continue
    raise ConfigError(
        f"path {raw!r} resolves to {resolved}, outside the authorised locations",
        details=[f"authorised root: {r}" for r in roots]
        + ["add a root with the TITAN_ALLOWED_ROOTS environment variable if this location is intended"],
    )


def _set_dotted(doc: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    if not all(keys):
        raise ConfigError(f"invalid override key {dotted!r}")
    cur: Any = doc
    for k in keys[:-1]:
        if not isinstance(cur, dict):
            raise ConfigError(f"override {dotted!r} descends into a non-mapping value")
        cur = cur.setdefault(k, {})
    if not isinstance(cur, dict):
        raise ConfigError(f"override {dotted!r} descends into a non-mapping value")
    cur[keys[-1]] = value


def apply_overrides(doc: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``key.path=value`` overrides; values are parsed as YAML scalars/collections."""
    out = copy.deepcopy(doc)
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"override {item!r} must have the form section.key=value")
        key, raw = item.split("=", 1)
        try:
            value = yaml.safe_load(raw) if raw != "" else ""
        except yaml.YAMLError as exc:
            raise ConfigError(f"override {item!r} has an unparseable value: {exc}") from exc
        _set_dotted(out, key.strip(), value)
    return out


def _format_validation_error(exc: ValidationError, raw: Mapping[str, Any]) -> list[str]:
    out = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"] if not str(p).startswith("function-"))
        msg = err["msg"]
        last = str(err["loc"][-1]) if err["loc"] else ""
        if err["type"] == "extra_forbidden" and _CREDENTIAL_KEY.search(last):
            msg = "literal credentials are not accepted in configuration files; use api_key_env"
        elif err["type"] == "extra_forbidden":
            msg = "unknown key (check the spelling; unknown keys are rejected so typos cannot change experiments)"
        out.append(f"{loc}: {msg}")
    return out


def parse_config(doc: Mapping[str, Any]) -> StudyConfig:
    if not isinstance(doc, Mapping):
        raise ConfigError("configuration root must be a mapping")
    sv = doc.get("schema_version")
    if sv != SCHEMA_VERSION:
        raise ConfigError(
            f"unsupported schema_version {sv!r}; this TITAN release reads schema_version {SCHEMA_VERSION}"
        )
    try:
        return StudyConfig.model_validate(doc)
    except ValidationError as exc:
        raise ConfigError(
            "configuration failed structural validation", details=_format_validation_error(exc, doc)
        ) from exc


def load_config(
    path: str | os.PathLike[str] | None = None,
    *,
    document: Mapping[str, Any] | None = None,
    overrides: list[str] | None = None,
    output_directory: str | None = None,
    base: Path | None = None,
    check_paths: bool = True,
) -> LoadedConfig:
    """Load, override, validate and normalise a study configuration.

    Precedence (highest first): ``output_directory`` argument, ``--set`` overrides, file contents,
    schema defaults. The result's ``effective`` mapping is exactly what the study records.
    """
    overrides = list(overrides or [])
    source_sha = None
    if document is None:
        if path is None:
            raise ConfigError("no configuration given")
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"configuration file not found: {p}")
        try:
            document = yaml.safe_load(p.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ConfigError(f"{p}: invalid YAML: {exc}") from exc
        source_sha = sha256_file(p)
    doc = apply_overrides(dict(document or {}), overrides)
    if output_directory is not None:
        _set_dotted(doc, "artifacts.output_directory", output_directory)
    cfg = parse_config(doc)
    errors, warnings = semantic_errors(cfg, base=base, check_paths=check_paths)
    if errors:
        raise ConfigError("configuration failed semantic validation", details=errors)
    effective = cfg.model_dump(mode="json", by_alias=True)
    return LoadedConfig(
        config=cfg,
        effective=effective,
        source_path=str(path) if path is not None else None,
        source_sha256=source_sha,
        overrides=overrides,
        warnings=warnings,
    )


def protocol_view(effective: Mapping[str, Any]) -> dict[str, Any]:
    view = copy.deepcopy(dict(effective))
    for keys in NON_PROTOCOL_FIELDS:
        cur: Any = view
        for k in keys[:-1]:
            cur = cur.get(k, {}) if isinstance(cur, dict) else {}
        if isinstance(cur, dict):
            cur.pop(keys[-1], None)
    return view


def protocol_hash(effective: Mapping[str, Any]) -> str:
    return canonical_hash(protocol_view(effective))


# --------------------------------------------------------------------------- semantics
def _is_loopback_url(url: str) -> bool:
    host = urlparse(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def semantic_errors(
    cfg: StudyConfig, *, base: Path | None = None, check_paths: bool = True
) -> tuple[list[str], list[str]]:
    """Relationship checks that a schema alone cannot express. Returns (errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []

    # objective / direction
    req_dir, _unit = OBJECTIVES[cfg.study.objective]
    if cfg.study.direction != req_dir:
        errors.append(f"study.objective {cfg.study.objective!r} must be optimised with direction {req_dir!r}")
    if cfg.study.objective in GOODPUT_OBJECTIVES and cfg.request_slos.is_empty():
        errors.append(
            f"objective {cfg.study.objective!r} needs an explicit per-request qualifying rule: "
            "set at least one request_slos entry (otherwise goodput silently equals throughput)"
        )

    # search space
    space: SearchSpace | None = None
    try:
        space = cfg.space()
    except ValueError as exc:
        errors.append(f"search_space: {exc}")

    # backend-specific parameter compatibility
    from .backends import backend_parameter_rules  # local import avoids a cycle

    rules = backend_parameter_rules(cfg.backend.kind)
    if space is not None:
        for name, spec in cfg.search_space.items():
            rule = rules.get(name)
            if rule is None:
                errors.append(
                    f"search_space.{name}: backend {cfg.backend.kind!r} has no tunable parameter of this name "
                    f"(supported: {', '.join(sorted(rules)) or 'none'})"
                )
                continue
            if rule.quality_changing and cfg.study.kind == "performance_only":
                errors.append(
                    f"search_space.{name}: changes the computation (quality-changing) and cannot be searched in a "
                    "performance_only study"
                )
            values = spec.finite_values() if not isinstance(spec, FloatParam) else [spec.low, spec.high]
            for v in values:
                problem = rule.check(v)
                if problem:
                    errors.append(f"search_space.{name}: value {v!r} {problem}")
        if cfg.backend.kind == "openai_endpoint" and cfg.search_space:
            errors.append(
                "openai_endpoint backends observe an endpoint TITAN does not control; server settings cannot be "
                "tuned, so search_space must be empty (use `titan benchmark`)"
            )

    # baseline legality
    if cfg.baseline is not None and space is not None:
        for problem in space.validate_candidate(cfg.baseline.params):
            errors.append(f"baseline.params: {problem}")
    if cfg.baseline is None:
        warnings.append("no baseline configured: confirmation cannot compare the incumbent against a default")

    # budget relationships
    b = cfg.budget
    reps = cfg.optimizer.repeats_per_candidate
    if b.confirmation_attempts_reserved % 2 != 0:
        errors.append(
            "budget.confirmation_attempts_reserved must be even (split equally between baseline and incumbent)"
        )
    if b.confirmation_attempts_reserved >= b.max_trial_attempts:
        errors.append("budget.confirmation_attempts_reserved leaves no search budget")
    search_allowance = b.max_trial_attempts - b.confirmation_attempts_reserved
    minimum_needed = reps * (2 if cfg.baseline is not None else 1)
    if search_allowance < minimum_needed:
        errors.append(
            f"search allowance of {search_allowance} attempts cannot evaluate the baseline plus one candidate at "
            f"{reps} repetition(s) each (needs {minimum_needed})"
        )
    if space is not None and cfg.optimizer.kind == "grid" and not space.is_finite():
        errors.append("optimizer.kind 'grid' requires a finite search space")
    if space is not None and space.is_finite():
        size = space.size()
        if size is not None and cfg.optimizer.n_initial > size:
            errors.append(f"optimizer.n_initial={cfg.optimizer.n_initial} exceeds the {size} legal candidates")

    # timeouts
    t = cfg.timeouts
    if t.request_seconds > t.trial_seconds:
        errors.append("timeouts.request_seconds must not exceed timeouts.trial_seconds")
    if t.startup_seconds >= t.trial_seconds:
        errors.append(
            "timeouts.startup_seconds must be smaller than timeouts.trial_seconds (startup counts against it)"
        )
    if t.trial_seconds > b.max_active_study_seconds:
        errors.append("timeouts.trial_seconds exceeds budget.max_active_study_seconds: not even one attempt fits")

    # workload vs backend limits
    w = cfg.workload
    seq = w.max_sequence_tokens()
    be = cfg.backend
    if isinstance(be, SyntheticBackendConfig) and w.arrival.process == "closed_loop":
        errors.append("the synthetic scenario simulates open-loop arrivals only; closed_loop is not simulated")
    if isinstance(be, SyntheticBackendConfig) and seq > be.max_context_tokens:
        errors.append(f"workload sequences up to {seq} tokens exceed the backend context limit {be.max_context_tokens}")
    if isinstance(be, LlamaCppBackendConfig) and seq > be.ctx_size_per_slot:
        errors.append(f"workload sequences up to {seq} tokens exceed ctx_size_per_slot={be.ctx_size_per_slot}")
    if isinstance(be, VllmBackendConfig):
        if seq > be.max_model_len:
            errors.append(f"workload sequences up to {seq} tokens exceed max_model_len={be.max_model_len}")
        if be.template_incomplete:
            errors.append(
                "this vLLM configuration is a template (template_incomplete: true): set the model, model_source and "
                "paths for your machine, then set template_incomplete: false"
            )
    if not w.streaming and (cfg.request_slos.ttft_ms or cfg.request_slos.tpot_ms or cfg.constraints.p95_ttft_ms):
        errors.append("TTFT/TPOT rules require streaming responses (workload.streaming: true)")

    # endpoint authorisation: an endpoint never inherits permission to be load-tested
    if isinstance(be, OpenAIEndpointBackendConfig):
        auth = be.authorization
        if not _is_loopback_url(be.base_url) and not auth.allow_non_loopback:
            errors.append("backend.base_url is not loopback; set authorization.allow_non_loopback only if you own it")
        if be.api_key_env and not _is_loopback_url(be.base_url) and urlparse(be.base_url).scheme != "https":
            errors.append(
                "backend.api_key_env with a non-loopback http:// base_url would send the key in clear text; "
                "use https (or reach the endpoint through a loopback tunnel)"
            )
        if w.arrival.process != "closed_loop" and (w.arrival.rate_per_s or 0) > auth.max_request_rate_per_s:
            errors.append(
                f"workload rate {w.arrival.rate_per_s}/s exceeds the authorised {auth.max_request_rate_per_s}/s"
            )
        if w.arrival.process == "closed_loop" and (w.arrival.concurrency or 0) > auth.max_concurrency:
            errors.append(f"workload concurrency exceeds the authorised {auth.max_concurrency}")

    # literal credentials hidden in free-form argument lists: "--api-key=VALUE" and "--api-key", "VALUE"
    for args_name, args in _argument_lists(cfg):
        if _literal_credential_in(args):
            errors.append(
                f"{args_name}: literal credentials are not accepted in argument lists "
                "(pass a key through backend.api_key_env, or the engine's key-file option)"
            )

    # paths
    if check_paths:
        roots = allowed_roots(base)
        for label, raw in _path_fields(cfg):
            try:
                resolve_authorized_path(raw, roots=roots, base=base)
            except ConfigError as exc:
                errors.append(f"{label}: {exc.message}")

    return errors, warnings


_CREDENTIAL_ASSIGNMENT = re.compile(r"(api[_-]?key|token|secret|password|passwd)=\S+", re.IGNORECASE)
# a flag whose last word names a credential: --api-key, --hf-token, --password; not --api-key-file,
# --tokenizer or --max-num-batched-tokens
_CREDENTIAL_FLAG = re.compile(
    r"^-{1,2}(?:[a-z0-9]+[-_])*(?:api[-_]?key|apikey|token|secret|password|passwd)$", re.IGNORECASE
)


def _literal_credential_in(args: list[str]) -> bool:
    for i, a in enumerate(args):
        if _CREDENTIAL_ASSIGNMENT.search(a):
            return True
        nxt = args[i + 1] if i + 1 < len(args) else None
        if _CREDENTIAL_FLAG.match(a) and nxt is not None and not nxt.startswith("-"):
            return True
    return False


def _argument_lists(cfg: StudyConfig) -> list[tuple[str, list[str]]]:
    out: list[tuple[str, list[str]]] = []
    be = cfg.backend
    if isinstance(be, (LlamaCppBackendConfig, VllmBackendConfig)):
        out.append(("backend.fixed_args", be.fixed_args))
    lg = getattr(be, "load_generator", None)
    if isinstance(lg, AIPerfLoadGenerator):
        out.append(("backend.load_generator.extra_args", lg.extra_args))
    return out


def _path_fields(cfg: StudyConfig) -> list[tuple[str, str]]:
    out = [("artifacts.output_directory", cfg.artifacts.output_directory)]
    be = cfg.backend
    if isinstance(be, ReplayBackendConfig):
        out.append(("backend.dataset", be.dataset))
    if isinstance(be, LlamaCppBackendConfig):
        out.append(("backend.model_path", be.model_path))
        if os.sep in be.server_binary or "/" in be.server_binary:
            out.append(("backend.server_binary", be.server_binary))
    if cfg.optimizer.transfer is not None:
        out.append(("optimizer.transfer.prior", cfg.optimizer.transfer.prior))
    lg = getattr(be, "load_generator", None)
    if isinstance(lg, AIPerfLoadGenerator):
        if os.sep in lg.executable or "/" in lg.executable:
            out.append(("backend.load_generator.executable", lg.executable))
        if (
            lg.tokenizer != "builtin"
            and (os.sep in lg.tokenizer or "/" in lg.tokenizer)
            and Path(lg.tokenizer).expanduser().exists()
        ):
            out.append(("backend.load_generator.tokenizer", lg.tokenizer))
    return out


def summarize_space(cfg: StudyConfig) -> dict[str, Any]:
    space = cfg.space()
    return space.describe()


__all__ = [
    "AIPerfLoadGenerator",
    "BackendConfig",
    "CategoricalParam",
    "FloatParam",
    "IntegerParam",
    "LlamaCppBackendConfig",
    "LoadedConfig",
    "NativeLoadGenerator",
    "OpenAIEndpointBackendConfig",
    "ReplayBackendConfig",
    "StudyConfig",
    "SyntheticBackendConfig",
    "VllmBackendConfig",
    "load_config",
    "protocol_hash",
]
