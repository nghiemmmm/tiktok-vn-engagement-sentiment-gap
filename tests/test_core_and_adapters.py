"""Unit tests for `src.core` and `src.collect` (Config, Hashing, Adapters, 2-tier Limits)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.collect.adapters import extract_video_id_from_url, normalize_comment, normalize_kol, normalize_video
from src.collect.crawler import _apply_comment_limits, ingest_raw_records
from src.core.config import load_config
from src.core.io_utils import append_jsonl, hash_author_id, load_completed_ids, read_jsonl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "task_config.yaml"


def test_load_config_local_vs_colab():
    local_cfg = load_config(CONFIG_PATH, force_colab=False)
    assert local_cfg.in_colab is False
    assert local_cfg.mode == "pilot"
    assert local_cfg.dataset_version == "v0_pilot"
    assert local_cfg.paths.raw_dir == PROJECT_ROOT / "data" / "raw" / "v0_pilot"
    assert local_cfg.raw["collection"]["crawler_primary"] == "apify"
    assert local_cfg.collection_limits["max_kols"] == 3
    assert local_cfg.collection_limits["max_replies_per_comment"] == 5

    colab_cfg = load_config(CONFIG_PATH, force_colab=True)
    assert colab_cfg.in_colab is True
    assert "MyDrive" in str(colab_cfg.paths.data_root)
    assert colab_cfg.paths.resources_dir == PROJECT_ROOT / "data" / "resources"


def test_hash_author_id_salted_and_null_safe():
    h1 = hash_author_id("123456", "salt_a")
    h2 = hash_author_id("123456", "salt_a")
    h3 = hash_author_id("123456", "salt_b")
    assert h1 == h2 and len(h1) == 64
    assert h1 != h3
    assert hash_author_id(None, "salt_a") is None
    assert hash_author_id("   ", "salt_a") is None
    with pytest.raises(ValueError):
        hash_author_id("123456", "")


def test_apify_and_tokscrape_adapters_produce_identical_schema():
    apify_video = {
        "id": "7466656075014573319",
        "webVideoUrl": "https://www.tiktok.com/@kol_vn/video/7466656075014573319",
        "text": "Review kem chống nắng #review",
        "createTimeISO": "2026-02-15T12:30:00Z",
        "textLanguage": "vi",
        "isAd": True,
        "playCount": "1.2M",
        "diggCount": "45.5K",
        "commentCount": 320,
        "shareCount": 110,
        "collectCount": 500,
        "hashtags": [{"name": "review"}, {"name": "kemchongnang"}],
        "videoMeta": {"duration": 45},
        "authorMeta": {
            "id": "u_1",
            "name": "kol_vn",
            "nickName": "KOL VN",
            "verified": True,
            "fans": 250000,
            "heart": 5000000,
            "video": 120,
        },
    }
    tokscrape_video = {
        "id": "7466656075014573319",
        "url": "https://www.tiktok.com/@kol_vn/video/7466656075014573319",
        "description": "Review kem chống nắng #review",
        "created_at": "2026-02-15T12:30:00Z",
        "author_username": "kol_vn",
        "language": "vi",
        "is_ad": True,
        "is_slideshow": False,
        "duration": 45,
        "hashtags": ["review", "kemchongnang"],
        "play_count": 1200000,
        "like_count": 45500,
        "comment_count": 320,
        "share_count": 110,
        "save_count": 500,
    }

    v_apify = normalize_video(apify_video, source="apify", scrape_time="2026-02-16T00:00:00Z")
    v_tok = normalize_video(tokscrape_video, source="tokscrape", scrape_time="2026-02-16T00:00:00Z")
    assert set(v_apify.keys()) == set(v_tok.keys())
    assert v_apify["play_count"] == 1_200_000 == v_tok["play_count"]
    assert v_apify["like_count"] == 45_500 == v_tok["like_count"]
    assert v_apify["is_ad"] is True

    kol = normalize_kol(apify_video, source="apify", kol_alias="KOL_001")
    assert kol["username"] == "kol_vn"
    assert kol["follower_count"] == 250_000
    assert kol["kol_alias"] == "KOL_001"

    apify_cmt = {
        "cid": "c_1",
        "videoWebUrl": "https://www.tiktok.com/@kol_vn/video/7466656075014573319",
        "text": "Hàng dùng ok lắm",
        "diggCount": 12,
        "replyCommentTotal": 1,
        "uid": "viewer_99",
        "replyCommentId": "0",
    }
    norm_c = normalize_comment(apify_cmt, hash_salt="secret_salt", source="apify")
    assert norm_c["video_id"] == "7466656075014573319"
    assert norm_c["parent_id"] is None
    assert norm_c["author_hash"] == hash_author_id("viewer_99", "secret_salt")
    assert extract_video_id_from_url(apify_cmt["videoWebUrl"]) == "7466656075014573319"


def test_two_tier_comment_limits_and_jsonl_resume(tmp_path: Path):
    cfg = load_config(CONFIG_PATH, data_root_override=tmp_path, force_colab=False)
    raw_videos = [
        {
            "id": "v1",
            "webVideoUrl": "https://www.tiktok.com/@kol1/video/v1",
            "text": "Video 1",
            "textLanguage": "vi",
            "playCount": 10000,
            "authorMeta": {"name": "kol1", "fans": 50000},
        }
    ]
    # 1 top-level comment with 10 replies + 2 more top-level comments
    raw_comments = [
        {"cid": "c_top1", "videoWebUrl": "https://www.tiktok.com/@kol1/video/v1", "text": "Top 1", "uid": "u1"},
        *[
            {
                "cid": f"c_rep{i}",
                "videoWebUrl": "https://www.tiktok.com/@kol1/video/v1",
                "text": f"Reply {i}",
                "uid": f"ur{i}",
                "replyCommentId": "c_top1",
            }
            for i in range(10)
        ],
        {"cid": "c_top2", "videoWebUrl": "https://www.tiktok.com/@kol1/video/v1", "text": "Top 2", "uid": "u2"},
    ]

    # Direct cap check: max 5 replies per comment -> 1 top + 5 replies + 1 top = 7 comments total
    stats1 = ingest_raw_records(cfg, raw_videos, raw_comments, source="apify", hash_salt="test_salt")
    assert stats1 == {"kols_added": 1, "videos_added": 1, "comments_added": 7}

    # Re-running ingestion must resume idempotently (0 duplicates added)
    stats2 = ingest_raw_records(cfg, raw_videos, raw_comments, source="apify", hash_salt="test_salt")
    assert stats2 == {"kols_added": 0, "videos_added": 0, "comments_added": 0}
    assert len(read_jsonl(cfg.paths.raw_dir / "raw_comments.jsonl")) == 7
    assert "v1" in load_completed_ids(cfg.paths.raw_dir / "raw_videos.jsonl", id_field="id")
