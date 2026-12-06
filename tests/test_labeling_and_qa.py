"""Unit tests for `src.labeling` (Batching by video_id, Cache versioning, Solo-retry, QA Kappa)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from src.core.config import load_config
from src.labeling.batching import run_batch_labeling
from src.labeling.cache import make_cache_key
from src.labeling.llm_client import BatchLabelResponse, CommentLabelItem
from src.labeling.qa_metrics import bootstrap_ci, cohen_kappa, generate_qa_report, krippendorff_alpha, raw_agreement

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "task_config.yaml"


class _FakeLLMClient:
    """Offline deterministic LLM client simulating 1 missing row in batch -> solo retry."""

    def __init__(self, model: str = "fake-gemini-2.5") -> None:
        self.model = model
        self.calls: list[dict[str, Any]] = []

    def label_batch(
        self, *, system_prompt: str, user_payload: dict[str, Any]
    ) -> tuple[BatchLabelResponse, dict[str, int]]:
        self.calls.append(user_payload)
        comments = user_payload["comments"]
        # Deliberately omit the 2nd item on multi-item batch to verify solo-retry triggers!
        to_return = comments if len(comments) == 1 else [comments[0]]
        items = [
            CommentLabelItem(
                comment_id=c["comment_id"],
                label="POSITIVE" if "tốt" in c["text"] else "NEGATIVE",
                confidence=0.92 if "tốt" in c["text"] else 0.60,
                aspects=[],
                rationale="unit test",
            )
            for c in to_return
        ]
        return BatchLabelResponse(results=items), {"prompt_tokens": 100, "completion_tokens": 40}


def test_cache_key_changes_when_prompt_version_bumps():
    k1 = make_cache_key("c1", "gemini-2.5-flash", "v1")
    k2 = make_cache_key("c1", "gemini-2.5-flash", "v2")
    k3 = make_cache_key("c1", "llama-3.3-70b", "v1")
    assert k1 != k2
    assert k1 != k3


def test_batch_labeling_groups_by_video_retries_missing_and_caches(tmp_path: Path):
    cfg = load_config(CONFIG_PATH, data_root_override=tmp_path, force_colab=False)
    df = pd.DataFrame([
        {"comment_id": "c1", "video_id": "v1", "raw_text": "sản phẩm tốt lắm", "vid_description": "desc1", "asr_full_transcript": "abc" * 300},
        {"comment_id": "c2", "video_id": "v1", "raw_text": "quảng cáo lố quá", "vid_description": "desc1", "asr_full_transcript": "abc" * 300},
    ])

    fake = _FakeLLMClient()
    out1 = run_batch_labeling(cfg, df, client=fake)

    # First call was batch of 2 (truncated transcript <= 500 chars), second call was solo retry for c2
    assert len(fake.calls) == 2
    assert len(fake.calls[0]["video_transcript"]) <= 500
    assert list(out1["llm_label"]) == ["POSITIVE", "NEGATIVE"]
    assert list(out1["needs_review"]) == [False, True]  # 0.92 >= 0.75, 0.60 < 0.75

    # Second run must hit cache -> 0 new LLM calls!
    fake2 = _FakeLLMClient()
    out2 = run_batch_labeling(cfg, df, client=fake2)
    assert len(fake2.calls) == 0
    assert list(out2["llm_label"]) == ["POSITIVE", "NEGATIVE"]


def test_qa_metrics_cohen_kappa_krippendorff_and_report(tmp_path: Path):
    human = ["POS", "NEG", "NEU", "POS", "NEG", "POS", "NEU", "NEG"]
    llm = ["POS", "NEG", "NEU", "POS", "NEU", "POS", "NEU", "NEG"]

    assert raw_agreement(human, llm) == 7 / 8
    k = cohen_kappa(human, llm)
    assert 0.75 < k < 1.0

    # Unanimous single class -> NaN by design
    assert math.isnan(cohen_kappa(["POS", "POS"], ["POS", "POS"]))

    # Krippendorff's alpha with 3 raters and 1 missing value (None)
    alpha = krippendorff_alpha([
        ["POS", "NEG", "NEU", "POS", "NEG"],
        ["POS", "NEG", "NEU", "POS", None],
        ["POS", "NEG", "POS", "POS", "NEG"],
    ])
    assert 0.5 < alpha <= 1.0

    lo, hi = bootstrap_ci(human, llm, cohen_kappa, n_resamples=100, seed=42)
    assert lo <= hi

    report_path = tmp_path / "qa_report.json"
    rep = generate_qa_report(
        gold_human=human, gold_llm=llm, review_rate=0.125, min_kappa_threshold=0.75, out_path=report_path
    )
    assert rep["passes_threshold"] is True
    assert report_path.exists()
