"""Security regression guards (see docs/release/SECURITY_AUDIT.md)."""

from __future__ import annotations

import re
from pathlib import Path

from titan_inference.backends.loadgen import EndpointTarget

SRC = Path(__file__).resolve().parents[2] / "src" / "titan_inference"
SOURCES = {p: p.read_text(encoding="utf-8") for p in SRC.rglob("*.py")}


def test_api_key_never_appears_in_repr():
    t = EndpointTarget("127.0.0.1", 8000, "model", api_key="sk-test-not-a-real-key")
    assert "sk-test" not in repr(t) and "api_key" not in repr(t)


def test_no_shell_execution_or_unsafe_deserialisation_in_the_package():
    patterns = {
        "shell=True": r"shell\s*=\s*True",
        "os.system": r"\bos\.system\(",
        "eval/exec": r"(?<![\w.])(eval|exec)\(",
        "pickle": r"\bimport pickle\b|\bpickle\.loads?\(",
        "yaml.load": r"\byaml\.load\(",
        "unverified TLS": r"verify\s*=\s*False|_create_unverified_context",
    }
    found = {
        name: [str(p.relative_to(SRC)) for p, text in SOURCES.items() if re.search(rx, text)]
        for name, rx in patterns.items()
    }
    assert all(not files for files in found.values()), found


def test_subprocesses_are_started_from_argument_lists():
    # every subprocess call site passes a list (or a variable holding one), never a formatted string
    for p, text in SOURCES.items():
        for m in re.finditer(r"subprocess\.(?:run|Popen|check_output|call)\(\s*([^,\n]+)", text):
            first = m.group(1).strip()
            assert not first.startswith(('f"', "f'", '"', "'")), f"{p.name}: {first}"
