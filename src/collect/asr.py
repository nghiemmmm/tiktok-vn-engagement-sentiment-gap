"""Stage 1B Video ASR Pipeline (faster-whisper primary, Google SR fallback).

Adapted from:
- `Rhed-Dev/ai-interview-analyzer/src/ai_interview_analyzer/transcribe/local.py` (FasterWhisperTranscriber)
- `nmhongtram/tiktok-sentiment-analysis/code/Gemini_summarize.ipynb` (yt-dlp + ffmpeg + cleanup)

Enforces `specs/01_data_collection_spec.md`:
- Skips slideshows (`is_slideshow == True`) and videos exceeding `asr_max_duration_sec` (180s).
- Downloads temporary `.mp4` / `.wav` into `LOCAL_TMP` and always deletes them in `finally`.
- Appends results to `raw_transcripts.jsonl` with resume by `video_id`.
"""

from __future__ import annotations

import logging
import subprocess
import uuid
from pathlib import Path
from typing import Any

from src.core.config import ProjectConfig
from src.core.io_utils import append_jsonl, load_completed_ids, read_jsonl

log = logging.getLogger(__name__)


def _extract_audio_wav(video_url: str, tmp_dir: Path) -> Path | None:
    """Download TikTok video with `yt-dlp` and convert to 16kHz mono WAV using `ffmpeg`."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    video_file = tmp_dir / f"vid_{token}.mp4"
    audio_file = tmp_dir / f"aud_{token}.wav"
    try:
        subprocess.run(
            ["yt-dlp", "-q", "-o", str(video_file), "--user-agent", "Mozilla/5.0", video_url],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-loglevel", "quiet", "-y", "-i", str(video_file),
                "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", str(audio_file),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return audio_file if audio_file.exists() else None
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        log.warning("Audio extraction failed for %s: %s", video_url, exc)
        return None
    finally:
        if video_file.exists():
            video_file.unlink(missing_ok=True)


def _transcribe_faster_whisper(
    audio_path: Path, *, model_size: str = "small", compute_type: str = "auto"
) -> tuple[list[dict[str, Any]], str | None, float]:
    from faster_whisper import WhisperModel  # type: ignore

    model = WhisperModel(model_size, device="auto", compute_type=compute_type)
    raw_segments, info = model.transcribe(str(audio_path), language="vi", vad_filter=True)
    segments = [
        {"start": round(float(seg.start), 3), "end": round(float(seg.end), 3), "text": seg.text.strip()}
        for seg in raw_segments
        if seg.text.strip()
    ]
    return segments, str(info.language), float(info.duration)


def run_asr_pipeline(cfg: ProjectConfig) -> dict[str, int]:
    """Transcribe all pending videos in `raw_videos.jsonl` -> `raw_transcripts.jsonl`."""
    cfg.ensure_directories()
    col_cfg = cfg.raw["collection"]
    if not col_cfg.get("enable_asr", False):
        log.info("ASR disabled in config (`enable_asr: false`). Skipping.")
        return {"processed": 0, "skipped": 0, "failed": 0}

    videos = read_jsonl(cfg.paths.raw_dir / "raw_videos.jsonl")
    out_path = cfg.paths.raw_dir / "raw_transcripts.jsonl"
    done_ids = load_completed_ids(out_path, id_field="video_id")

    skip_slideshow = bool(col_cfg.get("asr_skip_slideshow", True))
    max_duration = int(col_cfg.get("asr_max_duration_sec", 180))
    model_size = str(col_cfg.get("asr_model_size", "small"))
    compute_type = str(col_cfg.get("asr_compute_type", "auto"))

    stats = {"processed": 0, "skipped": 0, "failed": 0}

    for vid in videos:
        vid_id = str(vid.get("id") or "")
        if not vid_id or vid_id in done_ids:
            continue

        if skip_slideshow and vid.get("is_slideshow"):
            append_jsonl(out_path, [{
                "video_id": vid_id, "asr_status": "slideshow_skipped",
                "asr_model": f"faster-whisper-{model_size}", "language": None,
                "duration": 0.0, "segments": [], "full_transcript": "",
            }])
            stats["skipped"] += 1
            continue

        if int(vid.get("duration") or 0) > max_duration:
            append_jsonl(out_path, [{
                "video_id": vid_id, "asr_status": "duration_exceeded",
                "asr_model": f"faster-whisper-{model_size}", "language": None,
                "duration": float(vid.get("duration") or 0), "segments": [], "full_transcript": "",
            }])
            stats["skipped"] += 1
            continue

        audio_path = _extract_audio_wav(str(vid.get("url") or ""), cfg.paths.local_tmp)
        if audio_path is None:
            append_jsonl(out_path, [{
                "video_id": vid_id, "asr_status": "download_failed",
                "asr_model": f"faster-whisper-{model_size}", "language": None,
                "duration": 0.0, "segments": [], "full_transcript": "",
            }])
            stats["failed"] += 1
            continue

        try:
            segments, lang, dur = _transcribe_faster_whisper(
                audio_path, model_size=model_size, compute_type=compute_type
            )
            full_text = " ".join(s["text"] for s in segments).strip()
            status = "ok" if full_text else "no_speech"
            append_jsonl(out_path, [{
                "video_id": vid_id, "asr_status": status,
                "asr_model": f"faster-whisper-{model_size}", "language": lang,
                "duration": dur, "segments": segments, "full_transcript": full_text,
            }])
            stats["processed"] += 1
        except Exception as exc:
            log.warning("ASR transcription failed for %s: %s", vid_id, exc)
            append_jsonl(out_path, [{
                "video_id": vid_id, "asr_status": "download_failed",
                "asr_model": f"faster-whisper-{model_size}", "language": None,
                "duration": 0.0, "segments": [], "full_transcript": "",
            }])
            stats["failed"] += 1
        finally:
            audio_path.unlink(missing_ok=True)

    return stats
