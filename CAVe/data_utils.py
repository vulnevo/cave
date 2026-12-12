#!/usr/bin/env python3
"""Loading and rendering helpers for repository-level ReposVul instances."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator

from config import NORMALIZED_DIR

SPLITS = ("train", "valid", "test")


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_split(split: str, root: Path | None = None) -> list[dict[str, Any]]:
    root = root or NORMALIZED_DIR
    path = root / f"{split}.jsonl"
    if not path.exists():
        raise SystemExit(f"Missing split file: {path}")
    return list(read_jsonl(path))


def normalize_label(value: Any) -> int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "vul", "vulnerable", "yes", "positive"}:
            return 1
        if text in {"0", "false", "benign", "non-vul", "no", "negative"}:
            return 0
    return None


def render_repository_context(record: dict[str, Any], mode: str = "full") -> str:
    """Render one repository-level instance as prompt text.

    ``mode`` controls how much inter-procedural context is exposed:

    ``function``  only the target function (function-level ablation),
    ``context``   target plus caller/callee bodies,
    ``full``      target plus caller/callee bodies with call-relationship
                  markers, which is the repository-level setting used by CAVe.
    """
    target = (record.get("target") or "").strip()
    callers = [c.strip() for c in record.get("callers", []) if c and c.strip()]
    callees = [c.strip() for c in record.get("callees", []) if c and c.strip()]

    if mode == "function":
        return f"### Target function\n{target}\n"

    blocks: list[str] = []
    if callees:
        blocks.append("### Callee functions (reached from the target)")
        blocks.extend(callees)
    blocks.append("### Target function under analysis")
    blocks.append(target)
    if callers:
        blocks.append("### Caller functions (reach the target)")
        blocks.extend(callers)

    body = "\n\n".join(blocks)
    if mode == "context":
        return body + "\n"
    return (
        f"{body}\n\n"
        "### Call relationships\n"
        f"The target function is reachable from {len(callers)} caller(s) and "
        f"calls {len(callees)} callee function(s) directly. Treat the caller "
        "and callee bodies as repository context that may carry "
        "attacker-controlled data into, or out of, the target function.\n"
    )


def instance_key(record: dict[str, Any]) -> str:
    return str(record.get("id") or record.get("key") or record.get("index"))
