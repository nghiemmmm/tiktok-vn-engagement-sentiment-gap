"""Unit tests verifying all 5 technical constraints of `src.modeling.engagement_gap`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.config import load_config
from src.modeling.engagement_gap import (
    FORBIDDEN_LEAKAGE_COLS,
    analyze_engagement_sentiment_gap,
    build_video_level_dataset,
    canonicalize_sentiment_label,
    get_ml_feature_columns,
    load_or_infer_comment_sentiments,
    run_engagement_ml_benchmark,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "task_config.yaml"


def test_dynamic_id2label_canonicalization():
    assert canonicalize_sentiment_label("POS") == "pos"
    assert canonicalize_sentiment_label("POSITIVE") == "pos"
    assert canonicalize_sentiment_label("NEU") == "neu"
    assert canonicalize_sentiment_label("Neutral") == "neu"
    assert canonicalize_sentiment_label("NEG") == "neg"
    assert canonicalize_sentiment_label("Negative") == "neg"
    with pytest.raises(ValueError):
        canonicalize_sentiment_label("UNKNOWN_LABEL")


def test_ml_features_have_zero_leakage_and_no_multicollinearity():
    num_cols, cat_cols, text_col = get_ml_feature_columns()
    all_x = set(num_cols) | set(cat_cols) | {text_col}
    # Must contain net_sentiment & sentiment_entropy
    assert "net_sentiment" in all_x
    assert "sentiment_entropy" in all_x
    # Must NOT contain pct_pos/pct_neu/pct_neg or raw engagement counts
    assert all_x.isdisjoint(FORBIDDEN_LEAKAGE_COLS)


def test_video_aggregation_filtering_save_count_fillna_and_dual_cv(tmp_path: Path):
    cfg = load_config(CONFIG_PATH, data_root_override=tmp_path, force_colab=False)
    assert cfg.raw["engagement_gap"]["min_comments_per_video"] == 10

    rng = np.random.default_rng(42)
    rows = []
    # Build 24 synthetic videos across 6 KOLs:
    # - 20 videos with 12 comments each (retained: >= 10)
    # - 4 videos with 5 comments each (MUST be dropped by min_comments_per_video=10)
    for v_idx in range(24):
        n_cmts = 12 if v_idx < 20 else 5
        kol = f"kol_{v_idx % 6}"
        play = int(rng.integers(50_000, 1_000_000))
        like = int(play * rng.uniform(0.01, 0.12))
        save_val = None if v_idx % 3 == 0 else int(like * 0.1)  # Missing vid_save_count test!
        for c_idx in range(n_cmts):
            sent = ["pos", "neu", "neg"][int(rng.choice([0, 1, 2], p=[0.25, 0.55, 0.20]))]
            rows.append({
                "comment_id": f"c_{v_idx}_{c_idx}",
                "video_id": f"vid_{v_idx:02d}",
                "kol_username": kol,
                "kol_follower_count": 20_000 * ((v_idx % 6) + 1),
                "kol_heart_count": 500_000 * ((v_idx % 6) + 1),
                "kol_video_count": 50,
                "kol_verified": bool(v_idx % 2 == 0),
                "kol_tier": ["micro", "macro"][v_idx % 2],
                "vid_play_count": play,
                "vid_like_count": like,
                "vid_comment_count": n_cmts * 2,
                "vid_share_count": int(like * 0.05),
                "vid_save_count": save_val,
                "vid_duration": int(rng.integers(15, 90)),
                "vid_hashtag_count": int(rng.integers(1, 6)),
                "vid_is_ad": bool(v_idx % 4 == 0),
                "vid_post_hour": int(rng.integers(0, 24)),
                "vid_post_day": int(rng.integers(0, 7)),
                "vid_existtime_hrs": float(rng.uniform(24, 500)),
                "vid_description": f"Review sản phẩm skincare chủ đề {v_idx % 3}",
                "vid_hashtags": ["skincare", f"topic{v_idx % 3}"],
                "topic": f"topic_{v_idx % 3}",
                "cmt_word_count": int(rng.integers(3, 25)),
                "cmt_is_reply": int(c_idx % 4 == 0),
                "sent_label": sent,
                "sent_score": 0.88,
            })
    df_sent = pd.DataFrame(rows)

    vid_df, agg_stats = build_video_level_dataset(cfg, df_sent)
    assert agg_stats["total_videos_in"] == 24
    assert agg_stats["dropped_below_min_comments"] == 4
    assert agg_stats["videos_retained"] == 20
    assert not vid_df["vid_engagement_rate"].isna().any()
    assert (cfg.paths.processed_dir / "video_level_dataset.parquet").exists()

    # Gap Analysis JSON + Matrix plot
    gap = analyze_engagement_sentiment_gap(cfg, vid_df, save_plot=True)
    assert gap["n_videos"] == 20
    assert (cfg.paths.figures_dir / "05_engagement_sentiment_gap_matrix.png").exists()

    # Dual CV (StratifiedKFold + StratifiedGroupKFold by kol_username) + Permutation Importance
    cv_res = run_engagement_ml_benchmark(cfg, vid_df, export_explainability=True)
    assert "rf" in cv_res["models"] and "logistic" in cv_res["models"]
    assert "balanced_accuracy" in cv_res["models"]["rf"]["stratified_kfold"]
    assert "balanced_accuracy" in cv_res["models"]["rf"]["stratified_group_kfold_kol"]
    best_m = cv_res["best_model"]
    assert (cfg.paths.reports_dir / f"permutation_importance_{best_m}.csv").exists()
    assert (cfg.paths.figures_dir / f"06_permutation_importance_{best_m}.png").exists()


def test_load_or_infer_reads_llm_labeled_parquet_by_default(tmp_path: Path):
    cfg = load_config(CONFIG_PATH, data_root_override=tmp_path, force_colab=False)
    cfg.ensure_directories()
    assert cfg.raw["engagement_gap"]["sentiment_source"] == "llm"

    df_clean = pd.DataFrame([
        {"comment_id": "c1", "video_id": "v1", "cleaned_text_visobert": "rất tốt"},
        {"comment_id": "c2", "video_id": "v1", "cleaned_text_visobert": "quảng cáo lố"},
    ])
    llm_df = pd.DataFrame([
        {"comment_id": "c1", "label": "POSITIVE", "llm_confidence": 0.95},
        {"comment_id": "c2", "label": "NEGATIVE", "llm_confidence": 0.88},
    ])
    llm_df.to_parquet(cfg.paths.processed_dir / "llm_labeled.parquet", index=False)

    merged = load_or_infer_comment_sentiments(cfg, df_clean)
    assert list(merged["sent_label"]) == ["pos", "neg"]
    assert list(merged["sent_score"]) == [0.95, 0.88]
