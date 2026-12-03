"""Backend registry and declared tunable-parameter rules.

The rules are *declarations* checked at configuration time: which server
settings a backend can apply, their legal ranges, and whether a setting
changes the computation (``quality_changing``). Quality-changing settings are
rejected in performance-only studies, so a speed-up can never come from
silently changing what the model computes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParameterRule:
    name: str
    kind: str  # "int" | "float" | "str" | "bool"
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[Any, ...] | None = None
    quality_changing: bool = False
    server_flag: str | None = None
    description: str = ""

    def check(self, value: Any) -> str | None:
        if self.kind == "any":
            return None
        expected = {"int": int, "float": float, "str": str, "bool": bool}[self.kind]
        if type(value) is not expected:
            return f"must be of type {self.kind} for this backend"
        if self.choices is not None and value not in self.choices:
            return f"is not one of the backend's supported values {list(self.choices)}"
        if self.minimum is not None and isinstance(value, (int, float)) and value < self.minimum:
            return f"is below the backend minimum {self.minimum}"
        if self.maximum is not None and isinstance(value, (int, float)) and value > self.maximum:
            return f"is above the backend maximum {self.maximum}"
        return None


class _AnyParameter(dict):
    """Replay datasets define their own parameter names; legality is checked against the dataset."""

    def get(self, key: Any, default: Any = None) -> ParameterRule:
        return ParameterRule(name=str(key), kind="any", description="replay key (validated against the dataset)")

    def __contains__(self, key: object) -> bool:
        return True


SYNTHETIC_RULES = {
    "batch_cap": ParameterRule("batch_cap", "int", 1, 256, description="maximum concurrently active sequences"),
    "scheduler_window": ParameterRule(
        "scheduler_window", "int", 1, 64, description="admit new sequences every N engine iterations"
    ),
}

# llama.cpp llama-server flags (verified against the built binary's --help at run time).
LLAMACPP_RULES = {
    "parallel": ParameterRule(
        "parallel",
        "int",
        1,
        64,
        server_flag="--parallel",
        description="number of server slots (maximum concurrent sequences)",
    ),
    "batch_size": ParameterRule(
        "batch_size", "int", 16, 8192, server_flag="--batch-size", description="logical maximum batch size (tokens)"
    ),
    "ubatch_size": ParameterRule(
        "ubatch_size", "int", 16, 8192, server_flag="--ubatch-size", description="physical maximum batch size (tokens)"
    ),
    "threads": ParameterRule(
        "threads", "int", 1, 256, server_flag="--threads", description="CPU threads used for generation"
    ),
    "cache_type_k": ParameterRule(
        "cache_type_k",
        "str",
        choices=("f16", "q8_0", "q4_0"),
        quality_changing=True,
        server_flag="--cache-type-k",
        description="KV-cache quantisation (changes numerics)",
    ),
}

VLLM_RULES = {
    "max_num_seqs": ParameterRule("max_num_seqs", "int", 1, 4096, server_flag="--max-num-seqs"),
    "max_num_batched_tokens": ParameterRule(
        "max_num_batched_tokens", "int", 16, 1 << 20, server_flag="--max-num-batched-tokens"
    ),
    "enable_chunked_prefill": ParameterRule("enable_chunked_prefill", "bool", server_flag="--enable-chunked-prefill"),
    "enable_prefix_caching": ParameterRule("enable_prefix_caching", "bool", server_flag="--enable-prefix-caching"),
    "kv_cache_dtype": ParameterRule(
        "kv_cache_dtype", "str", choices=("auto", "fp8"), quality_changing=True, server_flag="--kv-cache-dtype"
    ),
    "quantization": ParameterRule(
        "quantization", "str", choices=("fp8", "awq", "gptq"), quality_changing=True, server_flag="--quantization"
    ),
}


def backend_parameter_rules(kind: str) -> dict[str, ParameterRule]:
    if kind == "synthetic":
        return SYNTHETIC_RULES
    if kind == "replay":
        return _AnyParameter()
    if kind == "llamacpp":
        return LLAMACPP_RULES
    if kind == "vllm":
        return VLLM_RULES
    if kind == "openai_endpoint":
        return {}
    raise KeyError(kind)


def create_backend(config: Any, run_dir: Any) -> Any:
    """Instantiate the backend for a validated :class:`~titan_inference.config.StudyConfig`."""
    kind = config.backend.kind
    if kind == "synthetic":
        from .synthetic import SyntheticBackend

        return SyntheticBackend(config.backend)
    if kind == "replay":
        from .replay import ReplayBackend

        return ReplayBackend(config.backend, config)
    if kind in ("llamacpp", "vllm", "openai_endpoint"):
        from .live import create_live_backend

        return create_live_backend(config, run_dir)
    raise KeyError(kind)
