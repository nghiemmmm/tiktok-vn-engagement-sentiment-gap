"""Stage 2 Tabular Cleaning, 4-Table Prefix Merge, Feature Engineering & Cleaning Funnel.

Follows `specs/02_preprocessing_and_eda_spec.md` and `dthn-anna/ViTIED` tabular schema:
- Applies strict column prefixes (`kol_`, `vid_`, `cmt_`, `asr_`) before merging to prevent `_x`/`_y`.
- Uses 2-tier Vietnamese language filtering (only runs `langdetect` when `cmt_word_count >= 6`).
- Preserves viral video outliers and adds `log_vid_play_count` + `kol_tier`.
- Exports `clean_dataset.parquet` and `outputs/${dataset_version}/reports/cleaning_funnel.json`.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from src.core.config import ProjectConfig
from src.core.io_utils import read_jsonl, write_json
from src.preprocess.text_vn import VietnameseTextCleaner

try:
    from langdetect import detect as _langdetect  # type: ignore
except ImportError:
    _langdetect = None

_VN_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    flags=re.IGNORECASE,
)


def _is_vietnamese_comment(
    text: str,
    *,
    vid_lang: str | None,
    cmt_lang: str | None,
    min_words_for_langdetect: int = 6,
    teencode_keys: set[str] | None = None,
) -> bool:
    if str(cmt_lang or "").lower() == "vi":
        return True
    words = text.split()
    if len(words) < min_words_for_langdetect:
        if str(vid_lang or "").lower() == "vi":
            return True
        if _VN_DIACRITIC_RE.search(text):
            return True
        if teencode_keys and any(w in teencode_keys for w in words):
            return True
        return False

    if _langdetect is not None:
        try:
            return _langdetect(text) == "vi"
        except Exception:
            pass
    return str(vid_lang or "").lower() == "vi" or bool(_VN_DIACRITIC_RE.search(text))


def _prefix_kols(records: list[dict[str, Any]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=["kol_username", "kol_alias", "kol_follower_count", "kol_heart_count", "kol_verified"])
    df = pd.DataFrame(records).drop_duplicates(subset=["username"], keep="last")
    rename_map = {c: f"kol_{c}" for c in df.columns if not c.startswith("kol_")}
    return df.rename(columns=rename_map)


def _prefix_videos(records: list[dict[str, Any]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=["video_id", "kol_username"])
    df = pd.DataFrame(records).drop_duplicates(subset=["id"], keep="last")
    rename_map = {}
    for c in df.columns:
        if c == "id":
            rename_map[c] = "video_id"
        elif c == "author_username":
            rename_map[c] = "kol_username"
        elif c == "topic":
            rename_map[c] = "topic"
        elif not c.startswith("vid_"):
            rename_map[c] = f"vid_{c}"
    return df.rename(columns=rename_map)


def _prefix_comments(records: list[dict[str, Any]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=["comment_id", "video_id", "cmt_text"])
    df = pd.DataFrame(records).drop_duplicates(subset=["id"], keep="last")
    rename_map = {}
    for c in df.columns:
        if c == "id":
            rename_map[c] = "comment_id"
        elif c in ("video_id", "author_hash"):
            rename_map[c] = c
        elif not c.startswith("cmt_"):
            rename_map[c] = f"cmt_{c}"
    return df.rename(columns=rename_map)


def _prefix_transcripts(records: list[dict[str, Any]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=["video_id", "asr_status", "asr_model", "asr_full_transcript"])
    df = pd.DataFrame(records).drop_duplicates(subset=["video_id"], keep="last")
    keep = [c for c in ("video_id", "asr_status", "asr_model", "full_transcript", "duration") if c in df.columns]
    df = df[keep].rename(columns={"full_transcript": "asr_full_transcript", "duration": "asr_duration"})
    return df


def run_preprocessing_pipeline(cfg: ProjectConfig) -> tuple[pd.DataFrame, dict[str, int]]:
    """Run Stage 2 cleaning & feature engineering, writing `clean_dataset.parquet` and funnel JSON."""
    cfg.ensure_directories()
    prep_cfg = cfg.raw["preprocessing"]

    raw_kols = read_jsonl(cfg.paths.raw_dir / "raw_kols.jsonl")
    raw_videos = read_jsonl(cfg.paths.raw_dir / "raw_videos.jsonl")
    raw_comments = read_jsonl(cfg.paths.raw_dir / "raw_comments.jsonl")
    raw_transcripts = read_jsonl(cfg.paths.raw_dir / "raw_transcripts.jsonl")

    funnel: dict[str, int] = {"raw_comments_loaded": len(raw_comments)}

    df_kols = _prefix_kols(raw_kols)
    df_videos = _prefix_videos(raw_videos)
    df_comments = _prefix_comments(raw_comments)
    df_transcripts = _prefix_transcripts(raw_transcripts)

    funnel["after_dedup_comments"] = len(df_comments)

    # Merge 4 tables cleanly (no _x / _y)
    df = df_comments.merge(df_videos, on="video_id", how="left")
    if "kol_username" in df.columns and not df_kols.empty:
        df = df.merge(df_kols, on="kol_username", how="left")
    if not df_transcripts.empty:
        df = df.merge(df_transcripts, on="video_id", how="left")
    else:
        df["asr_status"] = "disabled"
        df["asr_full_transcript"] = ""

    df["asr_status"] = df.get("asr_status", pd.Series("disabled", index=df.index)).fillna("disabled")
    df["asr_full_transcript"] = df.get("asr_full_transcript", pd.Series("", index=df.index)).fillna("")

    # 10-step Vietnamese text cleaning
    cleaner = VietnameseTextCleaner(
        teencode_path=cfg.paths.resources_dir / prep_cfg["teencode_file"],
        stopwords_path=cfg.paths.resources_dir / prep_cfg["stopwords_file"],
        merge_phrases=prep_cfg.get("merge_phrases", []),
        mention_token=prep_cfg.get("anonymize_mentions_token", "@USER"),
    )
    views = df["cmt_text"].fillna("").apply(cleaner.clean_all_views)
    views_df = pd.DataFrame(views.tolist(), index=df.index)
    for col_name in ("raw_text", "cleaned_text_visobert", "cleaned_text_phobert", "cleaned_text_nostop"):
        df[col_name] = views_df[col_name]

    # Filter empty / too-short comments
    min_words = int(prep_cfg.get("min_word_count", 2))
    df["cmt_word_count"] = df["cleaned_text_visobert"].apply(lambda s: len(str(s).split()))
    df = df[df["cmt_word_count"] >= min_words].copy()
    funnel["after_min_word_filter"] = len(df)

    # 2-tier Vietnamese language filter
    lang_min_words = int(prep_cfg.get("langdetect_min_words", 6))
    teencode_keys = set(cleaner.space_teencode.keys())
    vi_mask = [
        _is_vietnamese_comment(
            txt,
            vid_lang=vl,
            cmt_lang=cl,
            min_words_for_langdetect=lang_min_words,
            teencode_keys=teencode_keys,
        )
        for txt, vl, cl in zip(
            df["cleaned_text_visobert"],
            df.get("vid_language", pd.Series(None, index=df.index)),
            df.get("cmt_language", pd.Series(None, index=df.index)),
        )
    ]
    df = df[vi_mask].copy()
    funnel["after_vietnamese_filter"] = len(df)

    # Fill numeric counts & engineer tabular features (preserve viral outliers!)
    count_cols = [
        "vid_play_count", "vid_like_count", "vid_comment_count",
        "vid_share_count", "vid_save_count", "cmt_like_count",
        "cmt_reply_count", "kol_follower_count", "kol_heart_count",
    ]
    for col_name in count_cols:
        if col_name not in df.columns:
            df[col_name] = 0
        df[col_name] = pd.to_numeric(df[col_name], errors="coerce").fillna(0).astype("int64")

    denom = df["vid_play_count"].clip(lower=1)
    df["vid_engagement_rate"] = (
        df["vid_like_count"] + df["vid_comment_count"] + df["vid_share_count"]
    ) / denom
    df["log_vid_play_count"] = np.log1p(df["vid_play_count"])

    if "vid_hashtags" in df.columns:
        df["vid_hashtag_count"] = df["vid_hashtags"].apply(
            lambda x: len(x) if isinstance(x, list) else 0
        )
    else:
        df["vid_hashtag_count"] = 0

    df["cmt_is_reply"] = df["cmt_parent_id"].notna().astype("int64")

    # Temporal features in Asia/Ho_Chi_Minh
    if "vid_created_at" in df.columns:
        created_dt = pd.to_datetime(df["vid_created_at"], utc=True, errors="coerce")
        local_dt = created_dt.dt.tz_convert(cfg.timezone)
        df["vid_post_hour"] = local_dt.dt.hour.fillna(-1).astype("int64")
        df["vid_post_day"] = local_dt.dt.dayofweek.fillna(-1).astype("int64")
        if "vid_scrape_time" in df.columns:
            scrape_dt = pd.to_datetime(df["vid_scrape_time"], utc=True, errors="coerce")
            df["vid_existtime_hrs"] = (
                (scrape_dt - created_dt).dt.total_seconds() / 3600.0
            ).clip(lower=0).fillna(0.0)

    # Discretize KOL follower count into `kol_tier` for Stage 5 Metadata Fusion
    fusion_cfg = cfg.raw["modeling"]["metadata_fusion"]
    bins = fusion_cfg.get("kol_tier_bins", [0, 10_000, 100_000, 1_000_000, 1_000_000_000])
    labels = fusion_cfg.get("kol_tier_labels", ["nano", "micro", "macro", "mega"])
    df["kol_tier"] = pd.cut(
        df["kol_follower_count"], bins=bins, labels=labels, include_lowest=True
    ).astype(str)

    if "vid_is_ad" not in df.columns:
        df["vid_is_ad"] = False
    df["vid_is_ad"] = df["vid_is_ad"].map(lambda x: bool(x) if pd.notna(x) else False)

    funnel["final_clean_rows"] = len(df)

    # Save parquet & cleaning funnel JSON
    out_parquet = cfg.paths.processed_dir / "clean_dataset.parquet"
    df.to_parquet(out_parquet, index=False)
    write_json(cfg.paths.reports_dir / "cleaning_funnel.json", funnel)
    return df, funnel
