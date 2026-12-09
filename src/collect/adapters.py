"""Schema normalization adapters for Apify (default), tokscrape, and TikTokApi.

All raw inputs are mapped into the exact JSONL contracts defined in
`specs/01_data_collection_spec.md`, with commenter `author_id` hashed via
`SHA-256(salt + author_id)` so raw commenter identities are never persisted.
"""

from __future__ import annotations

import datetime
import re
from typing import Any

from src.core.io_utils import hash_author_id

_VIDEO_ID_RE = re.compile(r"/(?:video|photo)/([^/?#]+)")


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _to_iso_utc(val: Any) -> str | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        return datetime.datetime.fromtimestamp(float(val), tz=datetime.timezone.utc).isoformat()
    if isinstance(val, datetime.datetime):
        dt = val if val.tzinfo else val.replace(tzinfo=datetime.timezone.utc)
        return dt.astimezone(datetime.timezone.utc).isoformat()
    text = str(val).strip()
    if text.isdigit():
        return datetime.datetime.fromtimestamp(int(text), tz=datetime.timezone.utc).isoformat()
    return text


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or val == "":
        return default
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        return int(val)
    s = str(val).strip().upper().replace(",", "")
    try:
        if s.endswith("K"):
            return int(float(s[:-1]) * 1_000)
        if s.endswith("M"):
            return int(float(s[:-1]) * 1_000_000)
        if s.endswith("B"):
            return int(float(s[:-1]) * 1_000_000_000)
        return int(float(s))
    except ValueError:
        return default


def extract_video_id_from_url(url: str | None) -> str:
    if not url:
        return ""
    match = _VIDEO_ID_RE.search(str(url))
    return match.group(1) if match else ""


def _extract_hashtags(raw_tags: Any) -> list[str]:
    if not raw_tags:
        return []
    out: list[str] = []
    for item in raw_tags:
        if isinstance(item, str) and item.strip():
            out.append(item.strip().lstrip("#").lower())
        elif isinstance(item, dict):
            name = item.get("name") or item.get("title") or item.get("hashtagName")
            if name and str(name).strip():
                out.append(str(name).strip().lstrip("#").lower())
    return list(dict.fromkeys(out))


def normalize_kol(
    item: dict[str, Any],
    *,
    source: str = "apify",
    kol_alias: str | None = None,
    scrape_time: str | None = None,
) -> dict[str, Any]:
    """Normalize KOL/User metadata from Apify (`authorMeta`), tokscrape, or TikTokApi."""
    now = scrape_time or utc_now_iso()
    author = item.get("authorMeta") or item.get("author") or item

    username = (
        author.get("username")
        or author.get("name")
        or author.get("uniqueId")
        or author.get("unique_id")
        or ""
    )
    return {
        "id": str(author.get("id") or author.get("uid") or username),
        "username": str(username),
        "kol_alias": kol_alias or f"KOL_{username}",
        "nickname": str(author.get("nickname") or author.get("nickName") or ""),
        "verified": bool(author.get("verified", False)),
        "follower_count": _safe_int(
            author.get("follower_count")
            if author.get("follower_count") is not None
            else author.get("fans", author.get("followerCount"))
        ),
        "heart_count": _safe_int(
            author.get("heart_count")
            if author.get("heart_count") is not None
            else author.get("heart", author.get("heartCount"))
        ),
        "video_count": _safe_int(
            author.get("video_count")
            if author.get("video_count") is not None
            else author.get("video", author.get("videoCount"))
        ),
        "region": str(author.get("region") or "VN"),
        "scrape_time": now,
        "source_crawler": source,
    }


def normalize_video(
    item: dict[str, Any],
    *,
    source: str = "apify",
    scrape_time: str | None = None,
) -> dict[str, Any]:
    """Normalize video metadata from Apify, tokscrape, or TikTokApi."""
    now = scrape_time or utc_now_iso()
    author = item.get("authorMeta") or item.get("author") or {}
    video_meta = item.get("videoMeta") or item.get("video") or {}
    stats = item.get("stats") or {}

    url = str(item.get("url") or item.get("webVideoUrl") or "")
    vid_id = str(item.get("id") or extract_video_id_from_url(url))
    author_username = str(
        item.get("author_username")
        or author.get("name")
        or author.get("uniqueId")
        or author.get("username")
        or ""
    )
    if not url and vid_id:
        url = f"https://www.tiktok.com/@{author_username or '_'}/video/{vid_id}"

    is_slideshow = bool(
        item.get("is_slideshow")
        or item.get("isSlideshow")
        or ("imagePost" in item and bool(item["imagePost"]))
    )

    return {
        "id": vid_id,
        "url": url,
        "author_username": author_username,
        "description": str(item.get("description") or item.get("text") or item.get("desc") or ""),
        "created_at": _to_iso_utc(
            item.get("created_at") or item.get("createTimeISO") or item.get("createTime")
        ),
        "scrape_time": now,
        "duration": _safe_int(
            item.get("duration") if item.get("duration") is not None else video_meta.get("duration")
        ),
        "is_slideshow": is_slideshow,
        "language": item.get("language") or item.get("textLanguage"),
        "hashtags": _extract_hashtags(item.get("hashtags") or item.get("challenges")),
        "is_ad": bool(item.get("is_ad") if item.get("is_ad") is not None else item.get("isAd", False)),
        "play_count": _safe_int(
            item.get("play_count")
            if item.get("play_count") is not None
            else item.get("playCount", stats.get("playCount"))
        ),
        "like_count": _safe_int(
            item.get("like_count")
            if item.get("like_count") is not None
            else item.get("diggCount", stats.get("diggCount"))
        ),
        "comment_count": _safe_int(
            item.get("comment_count")
            if item.get("comment_count") is not None
            else item.get("commentCount", stats.get("commentCount"))
        ),
        "share_count": _safe_int(
            item.get("share_count")
            if item.get("share_count") is not None
            else item.get("shareCount", stats.get("shareCount"))
        ),
        "save_count": _safe_int(
            item.get("save_count")
            if item.get("save_count") is not None
            else item.get("collectCount", stats.get("collectCount"))
        ),
        "topic": str(item.get("topic") or "general"),
        "source_crawler": source,
    }


def normalize_comment(
    item: dict[str, Any],
    *,
    hash_salt: str,
    source: str = "apify",
    video_id_fallback: str = "",
) -> dict[str, Any]:
    """Normalize a comment/reply from Apify, tokscrape, or TikTokApi and hash commenter ID."""
    user = item.get("user") or {}
    vid_id = str(
        item.get("video_id")
        or item.get("aweme_id")
        or extract_video_id_from_url(item.get("videoWebUrl"))
        or video_id_fallback
    )
    raw_author_id = (
        item.get("author_id")
        or item.get("uid")
        or user.get("uid")
        or item.get("uniqueId")
        or user.get("unique_id")
    )
    raw_parent = (
        item.get("parent_id")
        or item.get("repliesToId")
        or item.get("replyCommentId")
        or item.get("reply_id")
    )
    parent_id = None if raw_parent in (None, "", "0", 0) else str(raw_parent)

    return {
        "id": str(item.get("id") or item.get("cid") or ""),
        "video_id": vid_id,
        "text": str(item.get("text") or item.get("comment") or ""),
        "created_at": _to_iso_utc(
            item.get("created_at") or item.get("createTimeISO") or item.get("create_time") or item.get("createTime")
        ),
        "like_count": _safe_int(
            item.get("like_count")
            if item.get("like_count") is not None
            else item.get("diggCount", item.get("digg_count", item.get("likes_count")))
        ),
        "reply_count": _safe_int(
            item.get("reply_count")
            if item.get("reply_count") is not None
            else item.get("replyCommentTotal", item.get("reply_comment_total"))
        ),
        "language": item.get("language") or item.get("comment_language"),
        "author_hash": hash_author_id(raw_author_id, hash_salt),
        "parent_id": parent_id,
        "source_crawler": source,
    }
