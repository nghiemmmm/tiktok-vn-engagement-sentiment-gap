"""End-to-End Integration Smoke Test chaining Stage 1 -> Stage 2 -> Stage 3 -> Stage 4.

Verifies the complete data contract handoff across all 4 stages in one continuous run:
  Stage 1 (`ingest_raw_records` via Apify adapter)
    -> Stage 2 (`run_preprocessing_pipeline` + `run_eda_suite`)
    -> Stage 3 (`run_batch_labeling` with Fake LLM + `generate_qa_report`)
    -> Stage 4 (`load_or_infer_comment_sentiments` -> `build_video_level_dataset`
                -> `analyze_engagement_sentiment_gap` -> `run_engagement_ml_benchmark`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.collect.crawler import ingest_raw_records
from src.core.config import load_config
from src.eda.plots import run_eda_suite
from src.labeling.batching import run_batch_labeling
from src.labeling.llm_client import BatchLabelResponse, CommentLabelItem
from src.labeling.qa_metrics import generate_qa_report
from src.modeling.engagement_gap import (
    analyze_engagement_sentiment_gap,
    build_video_level_dataset,
    load_or_infer_comment_sentiments,
    run_engagement_ml_benchmark,
)
from src.preprocess.tabular import run_preprocessing_pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "task_config.yaml"


class _HeuristicFakeLLM:
    """Fast deterministic LLM mock for offline E2E pipeline verification."""

    def __init__(self, model: str = "gemini-2.5-flash-mock") -> None:
        self.model = model

    def label_batch(
        self, *, system_prompt: str, user_payload: dict[str, Any]
    ) -> tuple[BatchLabelResponse, dict[str, int]]:
        items = []
        for c in user_payload["comments"]:
            txt = c["text"].lower()
            if any(w in txt for w in ("lố", "tệ", "pr", "kích ứng")):
                lbl, conf = "NEGATIVE", 0.90
            elif any(w in txt for w in ("tốt", "đỉnh", "thích", "uy tín")):
                lbl, conf = "POSITIVE", 0.92
            else:
                lbl, conf = "NEUTRAL", 0.85
            items.append(
                CommentLabelItem(
                    comment_id=c["comment_id"],
                    label=lbl,
                    confidence=conf,
                    aspects=[],
                    rationale="e2e mock",
                )
            )
        return BatchLabelResponse(results=items), {"prompt_tokens": 120, "completion_tokens": 60}


def test_full_e2e_stage1_to_stage4_pipeline(tmp_path: Path):
    cfg = load_config(CONFIG_PATH, data_root_override=tmp_path, force_colab=False)
    rng = np.random.default_rng(42)

    # --- STAGE 1: Realistic Apify JSON records (18 videos across 6 KOLs x 15 comments each) ---
    sample_comments = [
        "@ban1 mua theo chị này mấy lần rùi thấy tốt lắm luôn 😍",
        "xin link mua với shop ơi da dầu dùng ổn ko ạ",
        "nhận booking quảng cáo lố qá hôm trước mua bị kích ứng 😭",
        "review có tâm thực sự dùng rất thích và uy tín nha",
        "giá bao nhiêu vậy ạ có mua được ở shopee không",
    ]
    raw_videos: list[dict[str, Any]] = []
    raw_comments: list[dict[str, Any]] = []

    for v_idx in range(18):
        kol = f"kol_vn_{v_idx % 6}"
        vid_id = f"7466656075014573{v_idx:03d}"
        url = f"https://www.tiktok.com/@{kol}/video/{vid_id}"
        play = int(rng.integers(30_000, 1_500_000))
        like = int(play * rng.uniform(0.015, 0.10))
        raw_videos.append({
            "id": vid_id,
            "webVideoUrl": url,
            "text": f"Review sản phẩm skincare chủ đề {v_idx % 3} #skincare #review",
            "createTimeISO": "2026-02-15T10:00:00Z",
            "textLanguage": "vi",
            "isAd": bool(v_idx % 3 == 0),
            "playCount": play,
            "diggCount": like,
            "commentCount": 60,
            "shareCount": int(like * 0.04),
            "collectCount": int(like * 0.08),
            "hashtags": [{"name": "skincare"}, {"name": f"topic{v_idx % 3}"}],
            "videoMeta": {"duration": int(rng.integers(20, 90))},
            "authorMeta": {
                "id": f"uid_{v_idx % 6}",
                "name": kol,
                "nickName": f"KOL {v_idx % 6}",
                "verified": bool(v_idx % 2 == 0),
                "fans": 25_000 * ((v_idx % 6) + 1),
                "heart": 800_000 * ((v_idx % 6) + 1),
                "video": 100,
            },
        })
        for c_idx in range(15):
            raw_comments.append({
                "cid": f"cmt_{v_idx}_{c_idx}",
                "videoWebUrl": url,
                "text": sample_comments[(v_idx + c_idx) % len(sample_comments)],
                "createTimeISO": "2026-02-15T12:00:00Z",
                "diggCount": int(rng.integers(0, 100)),
                "replyCommentTotal": 0,
                "uid": f"viewer_{v_idx}_{c_idx}",
                "replyCommentId": "0" if (c_idx == 0 or c_idx % 4 != 0) else f"cmt_{v_idx}_0",
            })

    s1_stats = ingest_raw_records(cfg, raw_videos, raw_comments, source="apify", hash_salt="e2e_salt")
    assert s1_stats["videos_added"] == 18
    assert s1_stats["comments_added"] == 270

    # --- STAGE 2: Tabular + 10-step VN Preprocessing + EDA ---
    df_clean, funnel = run_preprocessing_pipeline(cfg)
    assert len(df_clean) == 270
    assert funnel["final_clean_rows"] == 270
    saved_eda = run_eda_suite(cfg, df_clean, funnel=funnel)
    assert len(saved_eda) >= 4

    # --- STAGE 3: LLM Batch Labeling (grouped by video_id) + QA Kappa ---
    df_labeled = run_batch_labeling(cfg, df_clean, client=_HeuristicFakeLLM())
    df_labeled.to_parquet(cfg.paths.processed_dir / "llm_labeled.parquet", index=False)
    qa = generate_qa_report(
        gold_human=df_labeled["llm_label"].iloc[:30].tolist(),
        gold_llm=df_labeled["llm_label"].iloc[:30].tolist(),
        review_rate=float(df_labeled["needs_review"].mean()),
        out_path=cfg.paths.reports_dir / "qa_report.json",
    )
    assert qa["cohen_kappa"] == 1.0

    # --- STAGE 4: Video Aggregation -> Gap Analysis -> Dual CV ML + Permutation Importance ---
    df_sent = load_or_infer_comment_sentiments(cfg, df_clean)
    vid_df, agg_stats = build_video_level_dataset(cfg, df_sent)
    assert agg_stats["videos_retained"] == 18

    gap = analyze_engagement_sentiment_gap(cfg, vid_df, save_plot=True)
    assert gap["n_videos"] == 18
    assert (cfg.paths.figures_dir / "05_engagement_sentiment_gap_matrix.png").exists()

    cv_res = run_engagement_ml_benchmark(cfg, vid_df, export_explainability=True)
    assert cv_res["best_model"] in cv_res["models"]
    assert (cfg.paths.reports_dir / f"engagement_ml_cv_{cfg.dataset_version}.json").exists()
    assert (cfg.paths.reports_dir / f"permutation_importance_{cv_res['best_model']}.csv").exists()
