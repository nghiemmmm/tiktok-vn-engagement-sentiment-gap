"""Unified secret loader supporting Google Colab userdata and local environment/.env."""

from __future__ import annotations

import os


def get_secret(name: str, *, required: bool = False, default: str | None = None) -> str | None:
    """Read a secret from environment variables or Google Colab Secrets."""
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
            f"Missing required secret '{name}'. Set it in Google Colab Secrets or environment variables."
        )
    return default
