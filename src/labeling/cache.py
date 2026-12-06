"""Version-aware append-only JSONL cache for LLM labeling.

Adapted from `dmanhlr/llm-bulk-classifier/src/bulk_llm/cache.py`:
- Cache key = `SHA-256(comment_id | model_name | prompt_version)` so bumping
  `prompt_version` (e.g., `v1` -> `v2`) automatically invalidates stale labels.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from src.core.io_utils import append_jsonl, read_jsonl


def make_cache_key(comment_id: str, model_name: str, prompt_version: str) -> str:
    raw = f"{comment_id}|{model_name}|{prompt_version}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class LabelCache:
    """Persistent append-only JSONL cache keyed by `(comment_id, model, prompt_version)`."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._store: dict[str, dict[str, Any]] = {}
        for rec in read_jsonl(self.path):
            key = rec.get("cache_key")
            if key:
                self._store[str(key)] = rec

    def get(self, key: str) -> dict[str, Any] | None:
        return self._store.get(key)

    def put_many(self, records: list[dict[str, Any]]) -> int:
        new_recs = []
        for rec in records:
            key = str(rec["cache_key"])
            self._store[key] = rec
            new_recs.append(rec)
        return append_jsonl(self.path, new_recs)

    def __len__(self) -> int:
        return len(self._store)
