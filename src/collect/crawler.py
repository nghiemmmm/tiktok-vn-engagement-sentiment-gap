"""Stage 1A Collector: Apify-first (live API or local JSON import) with tokscrape fallback.

Follows `specs/01_data_collection_spec.md`:
- Supports `seed_video_urls`, `kol_usernames`, and `hashtags`.
- Enforces 2-tier comment limits (`max_comments_per_video` & `max_replies_per_comment`).
- Append-only JSONL output with automatic resume by `video_id` / `comment_id`.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.collect.adapters import normalize_comment, normalize_kol, normalize_video
from src.core.config import ProjectConfig
from src.core.io_utils import append_jsonl, load_completed_ids
from src.core.secrets import get_secret

log = logging.getLogger(__name__)


def _apply_comment_limits(
    comments: list[dict[str, Any]],
    *,
    max_comments_per_video: int,
    max_replies_per_comment: int,
) -> list[dict[str, Any]]:
    """Enforce 2-tier comment cap per video so one reply thread never exhausts the quota."""
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in comments:
        by_video[c["video_id"]].append(c)

    selected: list[dict[str, Any]] = []
    for vid_id, vid_comments in by_video.items():
        top_level = [c for c in vid_comments if c.get("parent_id") is None]
        replies_by_parent: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for c in vid_comments:
            if c.get("parent_id") is not None:
                replies_by_parent[str(c["parent_id"])].append(c)

        vid_out: list[dict[str, Any]] = []
        # 1. Prioritize top-level comments + bounded replies per comment
        for top in top_level:
            if len(vid_out) >= max_comments_per_video:
                break
            vid_out.append(top)
            for rep in replies_by_parent.get(top["id"], [])[:max_replies_per_comment]:
                if len(vid_out) >= max_comments_per_video:
                    break
                vid_out.append(rep)
        # 2. If dataset only contained orphan replies, include them up to the cap
        if not top_level:
            vid_out.extend(vid_comments[:max_comments_per_video])

        selected.extend(vid_out)
        log.debug("Video %s: kept %d/%d comments", vid_id, len(vid_out), len(vid_comments))
    return selected


def _load_json_files_from_dir(
    directory: Path, *, attach_topic_from_filename: bool = False
) -> list[dict[str, Any]]:
    if not directory.exists():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        recs = [x for x in payload if isinstance(x, dict)] if isinstance(payload, list) else ([payload] if isinstance(payload, dict) else [])
        if attach_topic_from_filename:
            for rec in recs:
                rec.setdefault("topic", path.stem)
        items.extend(recs)
    return items


def _get_dataset_id(run: Any) -> str:
    """Compatible with both `apify-client` v2.x (`Run.default_dataset_id`) and v1.x (`dict`)."""
    if isinstance(run, dict):
        return str(run["defaultDatasetId"])
    return str(getattr(run, "default_dataset_id", None) or getattr(run, "defaultDatasetId"))


def _collect_via_apify_api(cfg: ProjectConfig) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run Apify TikTok Scraper + Comments Scraper Actors via `apify-client`."""
    try:
        from apify_client import ApifyClient  # type: ignore
    except ImportError as exc:
        raise ImportError("Install `apify-client` (`pip install -r requirements/01_collect.txt`).") from exc

    apify_cfg = cfg.raw["collection"]["apify"]
    token = get_secret(apify_cfg["api_token_env_var"], required=True)
    client = ApifyClient(token)

    targets = cfg.raw["collection"]["targets"]
    limits = cfg.collection_limits

    video_input: dict[str, Any] = {
        "resultsPerPage": limits["max_videos_per_kol"],
    }
    if targets.get("seed_video_urls"):
        video_input["postURLs"] = list(targets["seed_video_urls"])
    elif targets.get("kol_usernames"):
        video_input["profiles"] = list(targets["kol_usernames"])[: limits["max_kols"]]
    elif targets.get("hashtags"):
        video_input["hashtags"] = list(targets["hashtags"])
    else:
        raise ValueError("Provide at least one target in `collection.targets` (seed_video_urls/kol_usernames/hashtags).")

    log.info("Running Apify video actor: %s", apify_cfg["video_actor"])
    vid_run = client.actor(apify_cfg["video_actor"]).call(run_input=video_input)
    raw_videos = list(client.dataset(_get_dataset_id(vid_run)).iterate_items())

    video_urls = [v.get("webVideoUrl") or v.get("url") for v in raw_videos if v.get("webVideoUrl") or v.get("url")]
    if not video_urls:
        return raw_videos, []

    comment_input = {
        "postURLs": video_urls,
        "commentsPerPost": limits["max_comments_per_video"],
        "maxRepliesPerComment": limits.get("max_replies_per_comment", 5) if limits.get("with_replies", True) else 0,
    }
    log.info("Running Apify comment actor: %s for %d videos", apify_cfg["comment_actor"], len(video_urls))
    cmt_run = client.actor(apify_cfg["comment_actor"]).call(run_input=comment_input)
    raw_comments = list(client.dataset(_get_dataset_id(cmt_run)).iterate_items())
    return raw_videos, raw_comments


def ingest_raw_records(
    cfg: ProjectConfig,
    raw_videos: list[dict[str, Any]],
    raw_comments: list[dict[str, Any]],
    *,
    source: str = "apify",
    hash_salt: str | None = None,
) -> dict[str, int]:
    """Normalize, anonymize, apply 2-tier caps, and append-only write to `raw_*.jsonl`."""
    cfg.ensure_directories()
    salt = hash_salt or get_secret(cfg.raw["preprocessing"]["hash_salt_env_var"], required=True)
    assert salt is not None

    kols_path = cfg.paths.raw_dir / "raw_kols.jsonl"
    videos_path = cfg.paths.raw_dir / "raw_videos.jsonl"
    comments_path = cfg.paths.raw_dir / "raw_comments.jsonl"

    done_kols = load_completed_ids(kols_path, id_field="username")
    done_videos = load_completed_ids(videos_path, id_field="id")
    done_comments = load_completed_ids(comments_path, id_field="id")

    alias_counter = len(done_kols)
    new_kols: list[dict[str, Any]] = []
    new_videos: list[dict[str, Any]] = []

    for item in raw_videos:
        vid = normalize_video(item, source=source)
        if vid["id"] and vid["id"] not in done_videos:
            new_videos.append(vid)
            done_videos.add(vid["id"])

        username = vid["author_username"]
        if username and username not in done_kols:
            alias_counter += 1
            kol = normalize_kol(item, source=source, kol_alias=f"KOL_{alias_counter:03d}")
            new_kols.append(kol)
            done_kols.add(username)

    norm_comments = [
        normalize_comment(c, hash_salt=salt, source=source)
        for c in raw_comments
    ]
    limits = cfg.collection_limits
    capped_comments = _apply_comment_limits(
        norm_comments,
        max_comments_per_video=int(limits["max_comments_per_video"]),
        max_replies_per_comment=int(limits.get("max_replies_per_comment", 5)),
    )
    new_comments = [c for c in capped_comments if c["id"] and c["id"] not in done_comments]

    n_kols = append_jsonl(kols_path, new_kols)
    n_videos = append_jsonl(videos_path, new_videos)
    n_comments = append_jsonl(comments_path, new_comments)
    return {"kols_added": n_kols, "videos_added": n_videos, "comments_added": n_comments}


def run_collection_pipeline(cfg: ProjectConfig, *, hash_salt: str | None = None) -> dict[str, int]:
    """Entry point for Notebook 01 collection step (Apify live API or Apify JSON import)."""
    provider = cfg.raw["collection"]["crawler_primary"]
    if provider == "apify":
        raw_videos, raw_comments = _collect_via_apify_api(cfg)
        return ingest_raw_records(cfg, raw_videos, raw_comments, source="apify", hash_salt=hash_salt)
    if provider == "apify_import":
        apify_cfg = cfg.raw["collection"]["apify"]
        vid_dir = cfg.paths.data_root / apify_cfg["import_videos_dir"]
        cmt_dir = cfg.paths.data_root / apify_cfg["import_comments_dir"]
        raw_videos = _load_json_files_from_dir(vid_dir, attach_topic_from_filename=True)
        raw_comments = _load_json_files_from_dir(cmt_dir)
        return ingest_raw_records(cfg, raw_videos, raw_comments, source="apify", hash_salt=hash_salt)
    raise NotImplementedError(
        f"Provider '{provider}' selected. Use 'apify' / 'apify_import' (recommended on Colab) "
        "or call tokscrape/TikTokApi externally and pass records into `ingest_raw_records(..., source='tokscrape')`."
    )
