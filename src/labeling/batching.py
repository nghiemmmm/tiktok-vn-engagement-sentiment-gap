"""Video-grouped LLM batch labeling orchestrator with solo-retry, caching & budget guard.

Adapted from `dmanhlr/llm-bulk-classifier/src/bulk_llm/batching.py`:
- Groups comments by `video_id` so `vid_description` + truncated `asr_full_transcript`
  are sent ONCE per batch instead of repeated for every comment.
- Automatically solo-retries any comment missing or invalid in a batch reply.
- Flags `needs_review = True` when `confidence < review_threshold`.
- Persists every completed batch to `LabelCache` for crash-safe Colab resume.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol

import pandas as pd

from src.core.config import ProjectConfig
from src.labeling.cache import LabelCache, make_cache_key
from src.labeling.llm_client import BatchLabelResponse, LLMQuotaError, OpenAIStrictClient

log = logging.getLogger(__name__)


class BatchLLMProtocol(Protocol):
    model: str

    def label_batch(
        self, *, system_prompt: str, user_payload: dict[str, Any]
    ) -> tuple[BatchLabelResponse, dict[str, int]]: ...


def build_system_prompt(labels_cfg: list[dict[str, Any]]) -> str:
    label_lines = "\n".join(
        f'- "{item["name"]}": {item.get("description", "")}' for item in labels_cfg
    )
    valid_names = [item["name"] for item in labels_cfg]
    return (
        "Bạn là chuyên gia gán nhãn dữ liệu bình luận TikTok tiếng Việt.\n"
        f"Chỉ được chọn nhãn trong danh sách hợp lệ: {valid_names}.\n"
        f"Định nghĩa nhãn:\n{label_lines}\n"
        "Trả về DUY NHẤT một JSON object hợp lệ dạng:\n"
        '{"results": [{"comment_id": "...", "label": "...", "confidence": 0.0-1.0, '
        '"aspects": [{"aspect": "...", "sentiment": "pos|neu|neg"}], "rationale": "<=20 từ"}]}'
    )


def _estimate_cost_usd(usage: dict[str, int], price_in_per_1m: float = 0.15, price_out_per_1m: float = 0.60) -> float:
    return (
        usage.get("prompt_tokens", 0) * price_in_per_1m
        + usage.get("completion_tokens", 0) * price_out_per_1m
    ) / 1_000_000.0


def run_batch_labeling(
    cfg: ProjectConfig,
    df: pd.DataFrame,
    *,
    client: BatchLLMProtocol | None = None,
    fallback_client: BatchLLMProtocol | None = None,
) -> pd.DataFrame:
    """Label all rows in `df` with video-grouped batching, cache/resume, and solo-retry."""
    cfg.ensure_directories()
    lab_cfg = cfg.raw["labeling"]
    labels_cfg = lab_cfg["labels"]
    valid_labels = {item["name"] for item in labels_cfg}
    label_to_id = {item["name"]: int(item["id"]) for item in labels_cfg}

    prompt_version = str(lab_cfg.get("prompt_version", "v1"))
    batch_size = int(lab_cfg.get("batch_size", 10))
    review_threshold = float(lab_cfg.get("review_threshold", 0.75))
    max_budget = float(lab_cfg.get("max_budget_usd", 5.0))
    include_transcript = bool(lab_cfg.get("include_video_transcript", True))
    max_transcript_chars = int(lab_cfg.get("max_transcript_chars", 500))

    active_client: BatchLLMProtocol = client or OpenAIStrictClient.from_config(cfg, use_fallback=False)
    system_prompt = build_system_prompt(labels_cfg)
    cache = LabelCache(cfg.paths.cache_dir / "llm_labels_cache.jsonl")

    total_cost_usd = 0.0
    results_by_id: dict[str, dict[str, Any]] = {}

    def _call_with_fallback(payload: dict[str, Any]) -> tuple[BatchLabelResponse, dict[str, int]]:
        nonlocal active_client, fallback_client
        try:
            return active_client.label_batch(system_prompt=system_prompt, user_payload=payload)
        except LLMQuotaError:
            if fallback_client is None and client is None:
                fallback_client = OpenAIStrictClient.from_config(cfg, use_fallback=True)
            if fallback_client is not None:
                log.warning("Primary LLM hit quota/429. Switching to fallback model %s.", fallback_client.model)
                active_client = fallback_client
                return active_client.label_batch(system_prompt=system_prompt, user_payload=payload)
            raise

    # Group rows by video_id to send video description + transcript ONCE per batch
    group_col = "video_id" if lab_cfg.get("group_batch_by_video", True) and "video_id" in df.columns else None
    groups = df.groupby(group_col, sort=False) if group_col else [("all", df)]

    for vid_id, grp in groups:
        vid_desc = str(grp["vid_description"].iloc[0]) if "vid_description" in grp.columns else ""
        transcript = ""
        if include_transcript and "asr_full_transcript" in grp.columns:
            transcript = str(grp["asr_full_transcript"].iloc[0] or "")[:max_transcript_chars]

        pending_rows: list[dict[str, Any]] = []
        for _, row in grp.iterrows():
            cid = str(row["comment_id"])
            ckey = make_cache_key(cid, active_client.model, prompt_version)
            cached = cache.get(ckey)
            if cached is not None:
                results_by_id[cid] = cached
            else:
                pending_rows.append({"comment_id": cid, "text": str(row["raw_text"])})

        for start in range(0, len(pending_rows), batch_size):
            if total_cost_usd >= max_budget:
                log.warning("Budget guard reached ($%.4f >= $%.2f). Stopping safely.", total_cost_usd, max_budget)
                break

            chunk = pending_rows[start : start + batch_size]
            payload = {
                "video_id": str(vid_id),
                "video_description": vid_desc[:300],
                "video_transcript": transcript,
                "comments": chunk,
            }

            batch_preds: dict[str, dict[str, Any]] = {}
            try:
                resp, usage = _call_with_fallback(payload)
                total_cost_usd += _estimate_cost_usd(usage)
                for item in resp.results:
                    if item.label in valid_labels:
                        batch_preds[item.comment_id] = item.model_dump()
            except Exception as exc:
                log.warning("Batch failed for video %s (%s); falling back to solo retries.", vid_id, exc)

            # Solo-retry any missing or invalid items
            to_cache: list[dict[str, Any]] = []
            for row_item in chunk:
                cid = row_item["comment_id"]
                pred = batch_preds.get(cid)
                if pred is None and len(chunk) > 1:
                    solo_payload = {**payload, "comments": [row_item]}
                    try:
                        solo_resp, solo_usage = _call_with_fallback(solo_payload)
                        total_cost_usd += _estimate_cost_usd(solo_usage)
                        for s_item in solo_resp.results:
                            if s_item.comment_id == cid and s_item.label in valid_labels:
                                pred = s_item.model_dump()
                                break
                    except Exception as exc:
                        log.warning("Solo retry failed for comment %s: %s", cid, exc)

                if pred is not None:
                    conf = float(pred["confidence"])
                    rec = {
                        "cache_key": make_cache_key(cid, active_client.model, prompt_version),
                        "comment_id": cid,
                        "llm_label": pred["label"],
                        "llm_label_id": label_to_id[pred["label"]],
                        "llm_confidence": conf,
                        "llm_aspects_json": pred.get("aspects", []),
                        "llm_rationale": pred.get("rationale", ""),
                        "needs_review": conf < review_threshold,
                        "label_source": "llm",
                        "model_name": active_client.model,
                        "prompt_version": prompt_version,
                    }
                    to_cache.append(rec)
                    results_by_id[cid] = rec
                else:
                    results_by_id[cid] = {
                        "comment_id": cid,
                        "llm_label": None,
                        "llm_label_id": -1,
                        "llm_confidence": 0.0,
                        "llm_aspects_json": [],
                        "llm_rationale": "error:failed_labeling",
                        "needs_review": True,
                        "label_source": "error",
                        "model_name": active_client.model,
                        "prompt_version": prompt_version,
                    }

            if to_cache:
                cache.put_many(to_cache)

    out_df = df.copy()
    mapped = [results_by_id.get(str(cid), {}) for cid in out_df["comment_id"]]
    mapped_df = pd.DataFrame(mapped, index=out_df.index)
    for col in (
        "llm_label", "llm_label_id", "llm_confidence",
        "llm_aspects_json", "llm_rationale", "needs_review", "label_source",
    ):
        if col in mapped_df.columns:
            out_df[col] = mapped_df[col]

    out_df["label"] = out_df["llm_label"]
    out_df["label_id"] = out_df["llm_label_id"]
    return out_df
