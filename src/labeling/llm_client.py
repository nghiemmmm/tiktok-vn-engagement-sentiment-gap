"""OpenAI-compatible Strict JSON Schema LLM client with automatic provider fallback.

Adapted from `Rhed-Dev/ai-interview-analyzer/src/ai_interview_analyzer/llm/openai_client.py`:
- Works seamlessly with Gemini OpenAI-compat, Groq, Qwen/vLLM, Mistral, and OpenAI.
- Enforces Pydantic-validated structured JSON output (`BatchLabelResponse`).
- Falls back automatically to `llm_fallback` on HTTP 429 / Quota errors.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

from src.core.config import ProjectConfig
from src.core.secrets import get_secret

log = logging.getLogger(__name__)


class AspectSentiment(BaseModel):
    aspect: str
    sentiment: Literal["pos", "neu", "neg"]


class CommentLabelItem(BaseModel):
    comment_id: str
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    aspects: list[AspectSentiment] = Field(default_factory=list)
    rationale: str = ""


class BatchLabelResponse(BaseModel):
    results: list[CommentLabelItem]


class LLMQuotaError(RuntimeError):
    """Raised when upstream returns HTTP 429 or quota exceeded."""


class OpenAIStrictClient:
    """Synchronous OpenAI-compatible chat client enforcing JSON output validated by Pydantic."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str,
        temperature: float = 0.0,
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise ValueError("API key is required for OpenAIStrictClient.")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout

    @classmethod
    def from_config(cls, cfg: ProjectConfig, *, use_fallback: bool = False) -> "OpenAIStrictClient":
        lab_cfg = cfg.raw["labeling"]
        block = lab_cfg["llm_fallback"] if use_fallback else lab_cfg["llm_primary"]
        api_key = get_secret(block["api_key_env_var"], required=True)
        assert api_key is not None
        return cls(
            api_key=api_key,
            model=str(block["model"]),
            base_url=str(block["base_url"]),
            temperature=float(lab_cfg.get("temperature", 0.0)),
        )

    def label_batch(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
    ) -> tuple[BatchLabelResponse, dict[str, int]]:
        """Send one batch request and return (validated BatchLabelResponse, token_usage)."""
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        resp = None
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=body)
                if resp.status_code >= 500 and attempt < 2:
                    time.sleep(0.5 * (2**attempt))
                    continue
                break
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise RuntimeError(f"LLM network error after retries: {exc}") from exc

        if resp is None:
            raise RuntimeError(f"LLM request failed: {last_exc}")

        if resp.status_code == 429 or "quota" in resp.text.lower():
            raise LLMQuotaError(f"HTTP {resp.status_code} quota/rate-limit: {resp.text[:250]}")
        if resp.status_code != 200:
            raise RuntimeError(f"LLM HTTP {resp.status_code}: {resp.text[:250]}")

        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        usage_raw = data.get("usage") or {}
        usage = {
            "prompt_tokens": int(usage_raw.get("prompt_tokens") or 0),
            "completion_tokens": int(usage_raw.get("completion_tokens") or 0),
        }

        try:
            parsed = BatchLabelResponse.model_validate_json(content)
        except ValidationError as exc:
            raise ValueError(f"LLM JSON failed Pydantic validation: {exc}") from exc
        return parsed, usage
