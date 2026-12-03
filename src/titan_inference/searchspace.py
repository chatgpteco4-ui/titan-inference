"""Typed search spaces: categorical, integer and float parameters with one-level conditions.

A *candidate* is a mapping from active parameter names to values. Inactive
conditional parameters are omitted rather than set to a placeholder, so the
candidate identity (``candidate_id``) only depends on settings that actually
reach the backend.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator, Mapping
from typing import Annotated, Any, Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from .canonical import canonical_json, sha256_text

Scalar = Union[StrictBool, StrictInt, StrictFloat, StrictStr]

# Spaces larger than this are treated as "effectively infinite" for enumeration.
ENUMERATION_CAP = 200_000


def _type_key(v: Any) -> tuple[str, Any]:
    return (type(v).__name__, v)


def same_value(a: Any, b: Any) -> bool:
    """Type-exact equality: ``True`` is not ``1`` and ``4`` is not ``4.0``."""
    return type(a) is type(b) and a == b


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class Condition(_Strict):
    """Activate a parameter only when ``parent`` takes one of the listed values."""

    parent: str
    in_: list[Scalar] = Field(alias="in", min_length=1)


class CategoricalParam(_Strict):
    type: Literal["categorical"]
    values: list[Scalar] = Field(min_length=1)
    condition: Condition | None = None
    description: str = ""

    @field_validator("values")
    @classmethod
    def _unique(cls, v: list[Any]) -> list[Any]:
        seen = set()
        for item in v:
            key = _type_key(item)
            if key in seen:
                raise ValueError(f"duplicate categorical value {item!r}")
            seen.add(key)
        return v

    def finite_values(self) -> list[Any]:
        return list(self.values)

    def contains(self, value: Any) -> bool:
        return any(same_value(value, v) for v in self.values)


class IntegerParam(_Strict):
    type: Literal["integer"]
    low: StrictInt
    high: StrictInt
    step: StrictInt = 1
    log: StrictBool = False
    condition: Condition | None = None
    description: str = ""

    @model_validator(mode="after")
    def _check(self) -> IntegerParam:
        if self.low > self.high:
            raise ValueError(f"impossible integer range: low={self.low} > high={self.high}")
        if self.step < 1:
            raise ValueError("integer step must be >= 1")
        if self.log and (self.low < 1 or self.step != 1):
            raise ValueError("log-scaled integer parameters need low >= 1 and step == 1")
        return self

    def finite_values(self) -> list[int]:
        return list(range(self.low, self.high + 1, self.step))

    def contains(self, value: Any) -> bool:
        return type(value) is int and self.low <= value <= self.high and (value - self.low) % self.step == 0


class FloatParam(_Strict):
    type: Literal["float"]
    low: float
    high: float
    log: StrictBool = False
    condition: Condition | None = None
    description: str = ""

    @model_validator(mode="after")
    def _check(self) -> FloatParam:
        if not (math.isfinite(self.low) and math.isfinite(self.high)):
            raise ValueError("float bounds must be finite")
        if self.low >= self.high:
            raise ValueError(f"impossible float range: low={self.low} >= high={self.high}")
        if self.log and self.low <= 0:
            raise ValueError("log-scaled float parameters need low > 0")
        return self

    def contains(self, value: Any) -> bool:
        return type(value) is float and math.isfinite(value) and self.low <= value <= self.high


ParamSpec = Annotated[Union[CategoricalParam, IntegerParam, FloatParam], Field(discriminator="type")]


def candidate_id(params: Mapping[str, Any]) -> str:
    """Stable identity of a configuration: hash of its canonical JSON."""
    return "c_" + sha256_text(canonical_json(dict(params)))[:12]


class SearchSpace:
    """Validated view over the configured parameters."""

    def __init__(self, params: Mapping[str, CategoricalParam | IntegerParam | FloatParam]):
        if not params:
            raise ValueError("search space is empty")
        self.params: dict[str, CategoricalParam | IntegerParam | FloatParam] = dict(params)
        self._validate_conditions()
        self.order: list[str] = self._topological_order()

    # ------------------------------------------------------------------ structure
    def _validate_conditions(self) -> None:
        for name, spec in self.params.items():
            cond = spec.condition
            if cond is None:
                continue
            if cond.parent == name:
                raise ValueError(f"parameter {name!r} cannot be conditional on itself")
            if cond.parent not in self.params:
                raise ValueError(f"parameter {name!r} is conditional on unknown parameter {cond.parent!r}")
            parent = self.params[cond.parent]
            if isinstance(parent, FloatParam):
                raise ValueError(f"parameter {name!r}: conditions on continuous parameters are unsupported")
            for v in cond.in_:
                if not parent.contains(v):
                    raise ValueError(
                        f"parameter {name!r}: condition value {v!r} is outside the domain of {cond.parent!r}"
                    )

    def _topological_order(self) -> list[str]:
        order: list[str] = []
        state: dict[str, int] = {}

        def visit(n: str, stack: tuple[str, ...]) -> None:
            if state.get(n) == 2:
                return
            if state.get(n) == 1:
                raise ValueError("cyclic parameter conditions: " + " -> ".join((*stack, n)))
            state[n] = 1
            cond = self.params[n].condition
            if cond is not None:
                visit(cond.parent, (*stack, n))
            state[n] = 2
            order.append(n)

        for n in sorted(self.params):
            visit(n, ())
        return order

    # ------------------------------------------------------------------ queries
    def is_finite(self) -> bool:
        return all(not isinstance(p, FloatParam) for p in self.params.values())

    def is_active(self, name: str, assignment: Mapping[str, Any]) -> bool:
        cond = self.params[name].condition
        if cond is None:
            return True
        if cond.parent not in assignment:
            return False
        return any(same_value(assignment[cond.parent], v) for v in cond.in_)

    def enumerate(self, cap: int = ENUMERATION_CAP) -> Iterator[dict[str, Any]]:
        """Yield every legal candidate of a finite space in a deterministic order."""
        if not self.is_finite():
            raise ValueError("cannot enumerate a space with continuous parameters")
        produced = 0

        def rec(i: int, assignment: dict[str, Any]) -> Iterator[dict[str, Any]]:
            nonlocal produced
            if i == len(self.order):
                produced += 1
                if produced > cap:
                    raise ValueError(f"search space exceeds the enumeration cap of {cap}")
                yield dict(assignment)
                return
            name = self.order[i]
            if not self.is_active(name, assignment):
                yield from rec(i + 1, assignment)
                return
            spec = self.params[name]
            for v in spec.finite_values():  # type: ignore[union-attr]
                assignment[name] = v
                yield from rec(i + 1, assignment)
                del assignment[name]

        yield from rec(0, {})

    def size(self, cap: int = ENUMERATION_CAP) -> int | None:
        """Number of legal candidates, or ``None`` for continuous or oversized spaces."""
        if not self.is_finite():
            return None
        try:
            return sum(1 for _ in self.enumerate(cap=cap))
        except ValueError:
            return None

    def validate_candidate(self, candidate: Mapping[str, Any]) -> list[str]:
        """Return human-readable reasons why ``candidate`` is not legal (empty if legal)."""
        errors: list[str] = []
        for key in candidate:
            if key not in self.params:
                errors.append(f"unknown parameter {key!r}")
        for name in self.order:
            active = self.is_active(name, candidate)
            present = name in candidate
            if active and not present:
                errors.append(f"missing active parameter {name!r}")
            elif not active and present:
                errors.append(f"parameter {name!r} is inactive under this configuration and must be omitted")
            elif active and present and not self.params[name].contains(candidate[name]):
                errors.append(f"value {candidate[name]!r} is outside the domain of {name!r}")
        return errors

    def sample(self, rng: random.Random) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in self.order:
            if not self.is_active(name, out):
                continue
            spec = self.params[name]
            if isinstance(spec, CategoricalParam):
                out[name] = spec.values[rng.randrange(len(spec.values))]
            elif isinstance(spec, IntegerParam):
                if spec.log:
                    lo, hi = math.log(spec.low), math.log(spec.high + 1)
                    v = int(math.exp(rng.uniform(lo, hi)))
                    out[name] = min(max(v, spec.low), spec.high)
                else:
                    vals = spec.finite_values()
                    out[name] = vals[rng.randrange(len(vals))]
            else:
                if spec.log:
                    out[name] = math.exp(rng.uniform(math.log(spec.low), math.log(spec.high)))
                else:
                    out[name] = rng.uniform(spec.low, spec.high)
        return out

    def describe(self) -> dict[str, Any]:
        return {
            "parameters": {n: self.params[n].model_dump(by_alias=True) for n in self.order},
            "finite": self.is_finite(),
            "size": self.size(),
        }
