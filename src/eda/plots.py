"""Stage 3 EDA & Visualization Suite.

Adapted from `nmhongtram/tiktok-sentiment-analysis/code/TikTok_sentiment.ipynb`:
- Cleaning funnel bar chart
- Ads vs Non-Ads `vid_engagement_rate` bar + boxplot
- Top 10 Hashtags (`barh`)
- Comment word count histogram with P95 marker
- Vietnamese WordClouds (overall + 2-syllable compound words) with Vietnamese font support
"""

from __future__ import annotations

import logging
import urllib.request
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.core.config import ProjectConfig

log = logging.getLogger(__name__)


def _ensure_vn_font(cfg: ProjectConfig) -> str | None:
    """Download Montserrat TTF into local_tmp if needed so WordCloud renders Vietnamese diacritics."""
    font_path = cfg.paths.local_tmp / "montserrat.ttf"
    if font_path.exists():
        return str(font_path)
    url = cfg.raw["preprocessing"].get("wordcloud_font_url")
    if not url:
        return None
    try:
        font_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, font_path)
        return str(font_path)
    except Exception as exc:
        log.warning("Could not download Vietnamese font (%s); using default font.", exc)
        return None


def plot_cleaning_funnel(funnel: dict[str, int], out_path: Path) -> None:
    stages = list(funnel.keys())
    counts = list(funnel.values())
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(stages, counts, color="#4C78A8")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h, f"{int(h)}", ha="center", va="bottom", fontsize=9)
    ax.set_title("Phễu Làm Sạch Dữ Liệu (Data Cleaning Funnel)")
    ax.set_ylabel("Số lượng bình luận")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ads_vs_non_ads(df: pd.DataFrame, out_path: Path) -> None:
    vid_df = df.drop_duplicates(subset=["video_id"])[["vid_is_ad", "vid_engagement_rate"]].dropna()
    if vid_df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    avg_df = vid_df.groupby("vid_is_ad")["vid_engagement_rate"].mean().reset_index()
    avg_df["label"] = avg_df["vid_is_ad"].map({False: "Non-Ads", True: "Ads"})
    sns.barplot(data=avg_df, x="label", y="vid_engagement_rate", hue="label", legend=False, ax=axes[0], palette=["skyblue", "orange"])
    axes[0].set_title("Engagement Rate trung bình: Ads vs Non-Ads")
    axes[0].set_xlabel("")

    vid_df = vid_df.copy()
    vid_df["label"] = vid_df["vid_is_ad"].map({False: "Non-Ads", True: "Ads"})
    sns.boxplot(data=vid_df, x="label", y="vid_engagement_rate", hue="label", legend=False, ax=axes[1], palette=["skyblue", "orange"])
    axes[1].set_title("Phân bố Engagement Rate theo loại video")
    axes[1].set_xlabel("")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_top_hashtags(df: pd.DataFrame, out_path: Path, top_k: int = 10) -> None:
    if "vid_hashtags" not in df.columns:
        return
    vid_df = df.drop_duplicates(subset=["video_id"])
    counter: Counter[str] = Counter()
    for tags in vid_df["vid_hashtags"]:
        if isinstance(tags, (list, np.ndarray)):
            for t in tags:
                if str(t).strip():
                    counter[str(t).strip().lower()] += 1
    if not counter:
        return
    top = counter.most_common(top_k)
    names, freqs = zip(*top)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(names, freqs, color="skyblue")
    ax.invert_yaxis()
    ax.set_title(f"Top {top_k} Hashtag phổ biến")
    ax.set_xlabel("Tần suất xuất hiện")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_word_length_hist(df: pd.DataFrame, out_path: Path) -> None:
    if "cmt_word_count" not in df.columns or df.empty:
        return
    counts = df["cmt_word_count"].dropna()
    p95 = float(np.percentile(counts, 95))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(counts, bins=30, color="#4C78A8", edgecolor="white")
    ax.axvline(p95, color="red", linestyle="--", label=f"P95 = {p95:.0f} từ")
    ax.set_title("Phân phối độ dài bình luận (số từ)")
    ax.set_xlabel("Số lượng từ")
    ax.set_ylabel("Số lượng bình luận")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_wordclouds(df: pd.DataFrame, figures_dir: Path, font_path: str | None) -> None:
    try:
        from wordcloud import WordCloud  # type: ignore
    except ImportError:
        log.warning("`wordcloud` not installed; skipping WordCloud plots.")
        return

    all_tokens = Counter(
        tok
        for text in df["cleaned_text_nostop"].fillna("")
        for tok in str(text).split()
        if tok
    )
    if not all_tokens:
        return

    for suffix, freq_dict, title in [
        ("wordcloud_all.png", dict(all_tokens), "WordCloud - Toàn bộ từ"),
        (
            "wordcloud_compound.png",
            {k: v for k, v in all_tokens.items() if "_" in k},
            "WordCloud - Từ ghép (>= 2 âm tiết)",
        ),
    ]:
        if not freq_dict:
            continue
        wc = WordCloud(
            font_path=font_path, width=900, height=450, background_color="white"
        ).generate_from_frequencies(freq_dict)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(title)
        plt.tight_layout()
        fig.savefig(figures_dir / suffix, dpi=150)
        plt.close(fig)

    # POS-tagged WordClouds (Noun, Verb, Adjective) adapted from TikTok_sentiment.ipynb
    try:
        from pyvi import ViPosTagger  # type: ignore

        pos_counters: dict[str, Counter[str]] = {"N": Counter(), "V": Counter(), "A": Counter()}
        for text in df["cleaned_text_nostop"].fillna(""):
            t = str(text).strip()
            if not t:
                continue
            words, tags = ViPosTagger.postagging(t)
            for w, tag in zip(words, tags):
                if tag in pos_counters:
                    pos_counters[tag][w] += 1

        for tag, fname, title in [
            ("N", "wordcloud_nouns.png", "WordCloud - Danh từ (N)"),
            ("V", "wordcloud_verbs.png", "WordCloud - Động từ (V)"),
            ("A", "wordcloud_adjs.png", "WordCloud - Tính từ (A)"),
        ]:
            if not pos_counters[tag]:
                continue
            wc = WordCloud(
                font_path=font_path, width=900, height=450, background_color="white"
            ).generate_from_frequencies(dict(pos_counters[tag]))
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            ax.set_title(title)
            plt.tight_layout()
            fig.savefig(figures_dir / fname, dpi=150)
            plt.close(fig)
    except ImportError:
        log.debug("`pyvi` not installed; skipping POS WordClouds.")


def run_eda_suite(
    cfg: ProjectConfig,
    df: pd.DataFrame,
    funnel: dict[str, int] | None = None,
) -> list[Path]:
    """Generate all Phase 1 EDA figures into `outputs/${dataset_version}/figures/`."""
    cfg.ensure_directories()
    fig_dir = cfg.paths.figures_dir
    saved: list[Path] = []

    if funnel:
        p = fig_dir / "01_cleaning_funnel.png"
        plot_cleaning_funnel(funnel, p)
        saved.append(p)

    p = fig_dir / "02_ads_vs_non_ads.png"
    plot_ads_vs_non_ads(df, p)
    if p.exists():
        saved.append(p)

    p = fig_dir / "03_top_hashtags.png"
    plot_top_hashtags(df, p)
    if p.exists():
        saved.append(p)

    p = fig_dir / "04_comment_length_hist.png"
    plot_word_length_hist(df, p)
    if p.exists():
        saved.append(p)

    font_path = _ensure_vn_font(cfg)
    plot_wordclouds(df, fig_dir, font_path)
    for name in ("wordcloud_all.png", "wordcloud_compound.png"):
        if (fig_dir / name).exists():
            saved.append(fig_dir / name)

    return saved
