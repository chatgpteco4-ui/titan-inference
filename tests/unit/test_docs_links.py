"""Documentation accuracy guard: every relative link in the tracked Markdown files resolves."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = [
    p
    for p in ROOT.rglob("*.md")
    if not any(part in {"runs", "dist", ".venv", "node_modules"} or part.startswith(".venv") for part in p.parts)
    and ".pytest_cache" not in p.parts
]


def test_relative_markdown_links_resolve():
    broken = []
    for doc in DOCS:
        for m in re.finditer(r"\]\(([^)\s]+)\)", doc.read_text(encoding="utf-8")):
            target = m.group(1)
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path = target.split("#")[0]
            if path and not (doc.parent / path).exists():
                broken.append(f"{doc.relative_to(ROOT)} -> {target}")
    assert not broken, broken
