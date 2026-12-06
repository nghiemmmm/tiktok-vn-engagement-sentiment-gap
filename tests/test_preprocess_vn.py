"""Unit tests for `src.preprocess` (Vietnamese 10-step text cleaner + 4-table tabular merge)."""

from __future__ import annotations

import json
from pathlib import Path

from src.collect.crawler import ingest_raw_records
from src.core.config import load_config
from src.preprocess.tabular import run_preprocessing_pipeline
from src.preprocess.text_vn import VietnameseTextCleaner

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "task_config.yaml"
RESOURCES_DIR = PROJECT_ROOT / "data" / "resources"


def test_vietnamese_text_cleaner_preserves_diacritics_mentions_emoji_and_splits_views():
    cleaner = VietnameseTextCleaner(
        teencode_path=RESOURCES_DIR / "teencode4.txt",
        stopwords_path=RESOURCES_DIR / "vietnamese-stopwords.txt",
        merge_phrases=["nhận booking", "quảng cáo lố"],
        mention_token="@USER",
    )

    sample = "@lananh123 xem https://vt.tiktok.com/abc/ này rùi thấy đắt qááá 😭 chắc nhận booking ko?"
    views = cleaner.clean_all_views(sample)

    # 1. raw_text keeps natural wording, only anonymizes @mention
    assert "@lananh123" not in views["raw_text"]
    assert "@USER" in views["raw_text"]
    assert "https://vt.tiktok.com" in views["raw_text"]

    # 2. cleaned_text_visobert removes URL, keeps @user, keeps Vietnamese diacritics (`đ`),
    #    normalizes teencode (`rùi` -> `rồi`), de-elongates, and does NOT insert `_` word segmentation
    vis = views["cleaned_text_visobert"]
    assert "https" not in vis and "tiktok" not in vis
    assert "@user" in vis
    assert "đắt" in vis
    assert "rồi" in vis
    assert "nhận_booking" not in vis  # ViSoBERT must NOT have underscore word segmentation

    # 3. cleaned_text_phobert merges phrases and keeps stopwords (e.g., `không`/`rồi`)
    pho = views["cleaned_text_phobert"]
    assert "nhận_booking" in pho
    assert "đắt" in pho

    # 4. cleaned_text_nostop drops @user and stopwords
    assert "@user" not in views["cleaned_text_nostop"]


def test_end_to_end_tabular_preprocessing_pipeline_offline(tmp_path: Path):
    cfg = load_config(CONFIG_PATH, data_root_override=tmp_path, force_colab=False)

    raw_videos = [
        {
            "id": "vid_001",
            "webVideoUrl": "https://www.tiktok.com/@kol_a/video/vid_001",
            "text": "Review siêu thật #skincare #review",
            "createTimeISO": "2026-02-15T08:00:00Z",
            "textLanguage": "vi",
            "isAd": True,
            "playCount": 2_000_000,  # Viral outlier — must NOT be dropped
            "diggCount": 80_000,
            "commentCount": 500,
            "shareCount": 1_500,
            "collectCount": 2_000,
            "hashtags": [{"name": "skincare"}, {"name": "review"}],
            "videoMeta": {"duration": 55},
            "authorMeta": {"id": "k1", "name": "kol_a", "fans": 350_000, "heart": 9_000_000, "video": 200},
        }
    ]
    raw_comments = [
        {
            "cid": "c1",
            "videoWebUrl": "https://www.tiktok.com/@kol_a/video/vid_001",
            "text": "@friend mua theo chị này mấy lần rùi mà lần này quảng cáo lố quá",
            "diggCount": 25,
            "uid": "user_1",
        },
        {
            "cid": "c2",
            "videoWebUrl": "https://www.tiktok.com/@kol_a/video/vid_001",
            "text": "xin link ạ",  # Short Vietnamese comment (<6 words) — must NOT be dropped by langdetect!
            "diggCount": 3,
            "uid": "user_2",
        },
        {
            "cid": "c3",
            "videoWebUrl": "https://www.tiktok.com/@kol_a/video/vid_001",
            "text": ".",  # Pure punctuation noise — MUST be dropped
            "diggCount": 0,
            "uid": "user_3",
        },
    ]

    ingest_raw_records(cfg, raw_videos, raw_comments, source="apify", hash_salt="unit_salt")
    df, funnel = run_preprocessing_pipeline(cfg)

    # Verify zero _x / _y merge collisions
    assert not any(c.endswith("_x") or c.endswith("_y") for c in df.columns)
    assert len(df) == 2  # c1 and c2 kept, c3 dropped
    assert funnel["raw_comments_loaded"] == 3
    assert funnel["final_clean_rows"] == 2

    # Verify required columns & viral outlier preservation
    for col in (
        "video_id", "comment_id", "kol_tier", "vid_engagement_rate",
        "log_vid_play_count", "vid_hashtag_count", "cmt_is_reply",
        "raw_text", "cleaned_text_visobert", "cleaned_text_phobert", "cleaned_text_nostop",
    ):
        assert col in df.columns

    assert (df["vid_play_count"] == 2_000_000).all()
    assert (df["kol_tier"] == "macro").all()
    assert (cfg.paths.processed_dir / "clean_dataset.parquet").exists()
    funnel_disk = json.loads((cfg.paths.reports_dir / "cleaning_funnel.json").read_text(encoding="utf-8"))
    assert funnel_disk["final_clean_rows"] == 2
