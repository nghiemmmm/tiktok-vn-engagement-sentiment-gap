"""Append-only JSONL utilities, resume helpers, and consistent SHA-256 hashing."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def append_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> int:
    """Append JSON records line-by-line (UTF-8, ensure_ascii=False). Returns count written."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read all valid JSON objects from a `.jsonl` file. Returns empty list if missing."""
    target = Path(path)
    if not target.exists():
        return []
    records: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {target}:{line_no}: {exc}") from exc
    return records


def load_completed_ids(path: str | Path, id_field: str = "id") -> set[str]:
    """Return the set of IDs already stored in a `.jsonl` file for safe resume."""
    completed: set[str] = set()
    for rec in read_jsonl(path):
        val = rec.get(id_field)
        if val is not None and str(val).strip():
            completed.add(str(val))
    return completed


def hash_author_id(author_id: str | int | None, salt: str) -> str | None:
    """Deterministic salted SHA-256 hash for commenter privacy (returns None if missing)."""
    if author_id is None:
        return None
    cleaned = str(author_id).strip()
    if not cleaned:
        return None
    if not salt:
        raise ValueError("HASH_SALT must be non-empty for privacy-preserving hashing.")
    digest = hashlib.sha256(f"{salt}:{cleaned}".encode("utf-8")).hexdigest()
    return digest


def write_json(path: str | Path, payload: Any) -> Path:
    """Write a pretty-formatted UTF-8 JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return target
