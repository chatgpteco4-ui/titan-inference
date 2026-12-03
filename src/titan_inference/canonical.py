"""Canonical serialisation, hashing, seed derivation and atomic file writes.

Identity hashes in TITAN (configuration, protocol, candidate, workload) are
computed over *canonical JSON*: keys sorted, no insignificant whitespace,
UTF-8, and non-finite floats rejected. Python's ``json`` module renders floats
with ``repr``, which is locale-independent and round-trips exactly, so the
same semantic value always produces the same bytes on every machine.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


def _normalize(obj: Any, path: str = "$") -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite float at {path} cannot be canonicalised")
        return obj
    if isinstance(obj, Mapping):
        out = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"non-string key {k!r} at {path}")
            out[k] = _normalize(v, f"{path}.{k}")
        return out
    if isinstance(obj, (list, tuple)):
        return [_normalize(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    raise TypeError(f"unsupported type {type(obj).__name__} at {path}")


def canonical_json(obj: Any) -> str:
    """Return the canonical JSON text for ``obj`` (sorted keys, compact, finite floats only)."""
    return json.dumps(_normalize(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def canonical_hash(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


def sha256_file(path: str | os.PathLike[str], chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def derive_seed(*parts: Any) -> int:
    """Derive a 63-bit seed from arbitrary canonicalisable parts.

    Seeds are *functions of identity* (study seed, candidate, phase, repetition)
    rather than of mutable RNG state, so an interrupted and resumed study
    reproduces the proposals and simulated noise of an uninterrupted one.
    """
    digest = hashlib.sha256(canonical_json(list(parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _fsync_dir(directory: Path) -> None:
    if os.name != "posix":  # directory fsync is a POSIX concept
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> None:
    """Write ``data`` to ``path`` atomically: temp file in the same directory, fsync, rename."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o644)  # mkstemp creates 0600; study artifacts are meant to be shareable
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
        _fsync_dir(target.parent)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def atomic_write_text(path: str | os.PathLike[str], text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def pretty_json(obj: Any) -> str:
    """Human-readable but still deterministic JSON (sorted keys, finite numbers only)."""
    return json.dumps(_normalize(obj), sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def atomic_write_json(path: str | os.PathLike[str], obj: Any) -> None:
    atomic_write_text(path, pretty_json(obj))


def write_jsonl(path: str | os.PathLike[str], rows: Iterable[Mapping[str, Any]], *, compress: bool) -> None:
    """Atomically write JSON lines (optionally gzip with a fixed mtime so bytes are reproducible)."""
    buf = io.StringIO()
    for row in rows:
        buf.write(canonical_json(row))
        buf.write("\n")
    raw = buf.getvalue().encode("utf-8")
    if compress:
        out = io.BytesIO()
        with gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as gz:
            gz.write(raw)
        raw = out.getvalue()
    atomic_write_bytes(path, raw)


def read_jsonl(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    rows: list[dict[str, Any]] = []
    with opener(p, "rt", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{p}: line {lineno} is not valid JSON: {exc}") from exc
    return rows


def read_json(path: str | os.PathLike[str]) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
