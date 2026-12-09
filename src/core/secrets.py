"""Unified secret loader supporting environment variables, local `.env`, and Google Colab Secrets."""

from __future__ import annotations

import os
from pathlib import Path

_DOTENV_LOADED = False


def _load_local_dotenv() -> None:
    """Lightweight `.env` parser (zero external dependency) for local runs."""
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    _DOTENV_LOADED = True
    env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        key, val = k.strip(), v.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def get_secret(name: str, *, required: bool = False, default: str | None = None) -> str | None:
    """Read a secret from environment variables, local `.env`, or Google Colab Secrets."""
    _load_local_dotenv()
    val = os.environ.get(name)
    if val:
        return val

    try:
        from google.colab import userdata  # type: ignore

        val = userdata.get(name)
        if val:
            return str(val)
    except Exception:
        pass

    if required and default is None:
        raise RuntimeError(
            f"Missing required secret '{name}'. Set it in Google Colab Secrets or local `.env`."
        )
    return default
