"""Engagement-Sentiment Gap Analysis & Pure-ML Video Engagement Prediction.

Inspired by Rizki et al. (2026), adapted for Vietnamese TikTok with strict DS rigor:
1. Dynamic `model.config.id2label` reading for `5CD-AI/Vietnamese-Sentiment-visobert`,
   batched GPU/CPU inference, and comment-level parquet caching before video aggregation.
2. Filters videos with `< min_comments_per_video` (default 10) and safely `fillna(0)` on
   `vid_save_count` when computing `vid_engagement_rate`.
3. Keeps `pct_pos`, `pct_neu`, `pct_neg` for EDA/Gap Matrix, while ML feature matrix `X`
   ONLY uses `net_sentiment` and `sentiment_entropy` (avoids multicollinearity) and
   NEVER includes raw engagement count columns (zero target leakage).
4. Zero-leakage `ColumnTransformer` + `Pipeline` (`StandardScaler`, `OneHotEncoder`,
   `TfidfVectorizer + TruncatedSVD` fit inside every fold) evaluated on BOTH
   `StratifiedKFold(5)` and `StratifiedGroupKFold(5)` grouped by `kol_username`.
5. Small-data anti-overfit hyperparameters (200-600 videos) for LR/RF/XGBoost/LightGBM,
   plus BOTH Permutation Importance and SHAP Beeswarm Plot.
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.core.config import ProjectConfig
from src.core.io_utils import write_json

log = logging.getLogger(__name__)

# Columns strictly FORBIDDEN in X (used to compute target y -> would cause data leakage)
FORBIDDEN_LEAKAGE_COLS = {
    "vid_play_count",
    "vid_like_count",
    "vid_comment_count",
    "vid_share_count",
    "vid_save_count",
    "log_vid_play_count",
    "vid_engagement_rate",
    "engagement_level",
    "engagement_label",
    # Multicollinear sentiment percentages (kept for EDA/Gap Matrix only!)
    "pct_pos",
    "pct_neu",
    "pct_neg",
}


def canonicalize_sentiment_label(raw_label: str) -> str:
    """Map dynamic `model.config.id2label` strings (e.g. POS/POSITIVE/LABEL_2) to pos|neu|neg."""
    s = str(raw_label).strip().lower()
    if "pos" in s:
        return "pos"
    if "neg" in s:
        return "neg"
    if "neu" in s:
        return "neu"
    raise ValueError(f"Unrecognized sentiment label from model.config.id2label: '{raw_label}'")


def infer_comment_sentiments_batched(
    cfg: ProjectConfig,
    df_comments: pd.DataFrame,
    *,
    text_col: str = "cleaned_text_visobert",
    force_recompute: bool = False,
) -> pd.DataFrame:
    """Run batched sentiment inference using dynamic `model.config.id2label` and cache to parquet."""
    cfg.ensure_directories()
    eg_cfg = cfg.raw["engagement_gap"]
    model_name = str(eg_cfg.get("sentiment_model", "5CD-AI/Vietnamese-Sentiment-visobert"))
    batch_size = int(eg_cfg.get("sentiment_batch_size", 64))
    max_length = int(eg_cfg.get("sentiment_max_length", 256))

    cache_path = cfg.paths.cache_dir / f"visobert_sentiment_{cfg.dataset_version}.parquet"
    if cache_path.exists() and not force_recompute:
        cached = pd.read_parquet(cache_path)
        if len(cached) == len(df_comments) and set(cached["comment_id"]) == set(df_comments["comment_id"]):
            log.info("Loaded cached comment sentiments from %s (%d rows).", cache_path, len(cached))
            return df_comments.merge(
                cached[["comment_id", "sent_label", "sent_score"]],
                on="comment_id",
                how="left",
            )

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    model.eval()

    # Dynamically read `model.config.id2label` (never hardcode 0/1/2!)
    id2label = {int(k): canonicalize_sentiment_label(v) for k, v in model.config.id2label.items()}
    log.info("Resolved dynamic id2label for %s: %s", model_name, id2label)

    texts = df_comments[text_col].fillna("").astype(str).tolist()
    pred_labels: list[str] = []
    pred_scores: list[float] = []

    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(
                batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(device)
            probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
            pred_ids = probs.argmax(axis=-1)
            for idx_row, pid in enumerate(pred_ids):
                pred_labels.append(id2label[int(pid)])
                pred_scores.append(float(probs[idx_row, int(pid)]))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out = df_comments.copy()
    out["sent_label"] = pred_labels
    out["sent_score"] = pred_scores
    out[["comment_id", "sent_label", "sent_score"]].to_parquet(cache_path, index=False)
    return out


def load_or_infer_comment_sentiments(
    cfg: ProjectConfig,
    df_clean: pd.DataFrame,
    *,
    llm_labeled_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load comment sentiments from Notebook 03 (`llm_labeled.parquet`) or fallback to ViSoBERT."""
    source = str(cfg.raw["engagement_gap"].get("sentiment_source", "llm")).lower()
    if source == "llm":
        path = Path(llm_labeled_path) if llm_labeled_path else (cfg.paths.processed_dir / "llm_labeled.parquet")
        if not path.exists():
            raise FileNotFoundError(
                f"Expected LLM labels from Notebook 03 at {path}. "
                "Run `notebooks/03_llm_label_and_qa.ipynb` first or set `engagement_gap.sentiment_source: visobert`."
            )
        llm_df = pd.read_parquet(path)
        label_col = "label" if "label" in llm_df.columns else "llm_label"
        valid = llm_df[llm_df[label_col].notna()].copy()
        valid["sent_label"] = valid[label_col].astype(str).apply(canonicalize_sentiment_label)
        valid["sent_score"] = pd.to_numeric(valid.get("llm_confidence", 1.0), errors="coerce").fillna(1.0)
        keep_cols = ["comment_id", "sent_label", "sent_score"]
        return df_clean.merge(valid[keep_cols].drop_duplicates("comment_id"), on="comment_id", how="inner")

    return infer_comment_sentiments_batched(cfg, df_clean, text_col="cleaned_text_visobert")


def _shannon_entropy(probs: list[float]) -> float:
    arr = np.array([p for p in probs if p > 0.0], dtype=float)
    if arr.size == 0:
        return 0.0
    return float(-np.sum(arr * np.log2(arr)))


def build_video_level_dataset(
    cfg: ProjectConfig,
    df_with_sentiment: pd.DataFrame,
    *,
    min_comments_override: int | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Aggregate comment-level DataFrame to 1-row-per-video dataset with safe `fillna(0)` & noise filter."""
    cfg.ensure_directories()
    eg_cfg = cfg.raw["engagement_gap"]
    min_cmts = (
        int(min_comments_override)
        if min_comments_override is not None
        else int(eg_cfg.get("min_comments_per_video", 10))
    )
    target_bins = int(eg_cfg.get("target_bins", 3))

    df = df_with_sentiment.copy()
    for col in ("vid_play_count", "vid_like_count", "vid_comment_count", "vid_share_count", "vid_save_count"):
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    records: list[dict[str, Any]] = []
    total_videos = 0
    dropped_low_cmts = 0

    for vid_id, grp in df.groupby("video_id", sort=False):
        total_videos += 1
        n_cmts = len(grp)
        if n_cmts < min_cmts:
            dropped_low_cmts += 1
            continue

        first = grp.iloc[0]
        sent_counts = grp["sent_label"].astype(str).str.lower().value_counts()
        pct_pos = float(sent_counts.get("pos", 0) / n_cmts)
        pct_neu = float(sent_counts.get("neu", 0) / n_cmts)
        pct_neg = float(sent_counts.get("neg", 0) / n_cmts)

        play = float(first["vid_play_count"])
        like = float(first["vid_like_count"])
        cmt = float(first["vid_comment_count"])
        share = float(first["vid_share_count"])
        save = float(first["vid_save_count"])
        eng_rate = (like + cmt + share + save) / max(play, 1.0)

        kol_followers = float(pd.to_numeric(first.get("kol_follower_count", 0), errors="coerce") or 0)
        kol_hearts = float(pd.to_numeric(first.get("kol_heart_count", 0), errors="coerce") or 0)
        kol_vids = float(pd.to_numeric(first.get("kol_video_count", 1), errors="coerce") or 1)

        desc = str(first.get("vid_description", "") or "")
        hashtags = first.get("vid_hashtags", [])
        hashtag_str = " ".join(str(h) for h in hashtags) if isinstance(hashtags, (list, np.ndarray)) else ""

        records.append({
            "video_id": str(vid_id),
            "kol_username": str(first.get("kol_username", "unknown") or "unknown"),
            "n_comments_sampled": int(n_cmts),
            # Target & EDA-only engagement metrics (FORBIDDEN in X!)
            "vid_play_count": play,
            "log_vid_play_count": float(np.log1p(play)),
            "vid_engagement_rate": float(eng_rate),
            # EDA-only sentiment percentages (FORBIDDEN in X to avoid multicollinearity!)
            "pct_pos": round(pct_pos, 4),
            "pct_neu": round(pct_neu, 4),
            "pct_neg": round(pct_neg, 4),
            # Valid ML Features: Sentiment & Discussion
            "net_sentiment": round(pct_pos - pct_neg, 4),
            "sentiment_entropy": round(_shannon_entropy([pct_pos, pct_neu, pct_neg]), 4),
            "avg_cmt_word_count": float(pd.to_numeric(grp.get("cmt_word_count", 0), errors="coerce").fillna(0).mean()),
            "reply_ratio": float(pd.to_numeric(grp.get("cmt_is_reply", 0), errors="coerce").fillna(0).mean()),
            # Valid ML Features: Video Metadata
            "vid_duration": float(pd.to_numeric(first.get("vid_duration", 0), errors="coerce") or 0),
            "vid_hashtag_count": int(pd.to_numeric(first.get("vid_hashtag_count", 0), errors="coerce") or 0),
            "vid_is_ad": int(bool(first.get("vid_is_ad", False))),
            "vid_post_hour": int(pd.to_numeric(first.get("vid_post_hour", -1), errors="coerce") or -1),
            "vid_post_day": int(pd.to_numeric(first.get("vid_post_day", -1), errors="coerce") or -1),
            "vid_existtime_hrs": float(pd.to_numeric(first.get("vid_existtime_hrs", 0), errors="coerce") or 0),
            "caption_word_count": len(desc.split()),
            # Valid ML Features: KOL Scale
            "log_kol_follower_count": float(np.log1p(max(kol_followers, 0.0))),
            "kol_verified": int(bool(first.get("kol_verified", False))),
            "kol_tier": str(first.get("kol_tier", "unknown") or "unknown"),
            "kol_avg_hearts_per_video": float(kol_hearts / max(kol_vids, 1.0)),
            # Valid ML Features: Topic & Text for in-fold TF-IDF+SVD
            "topic": str(first.get("topic", "general") or "general"),
            "vid_text_for_tfidf": f"{desc} {hashtag_str}".strip(),
        })

    vid_df = pd.DataFrame(records)
    stats_meta = {
        "total_videos_in": total_videos,
        "dropped_below_min_comments": dropped_low_cmts,
        "videos_retained": len(vid_df),
        "min_comments_per_video": min_cmts,
    }
    if vid_df.empty:
        return vid_df, stats_meta

    # Create quantile target `engagement_level` (0..target_bins-1)
    if target_bins == 2:
        thresh = float(vid_df["vid_engagement_rate"].quantile(0.75))
        vid_df["engagement_level"] = (vid_df["vid_engagement_rate"] >= thresh).astype(int)
        vid_df["engagement_label"] = vid_df["engagement_level"].map({0: "Normal", 1: "High_Viral"})
    else:
        vid_df["engagement_level"] = pd.qcut(
            vid_df["vid_engagement_rate"].rank(method="first"),
            q=target_bins,
            labels=list(range(target_bins)),
        ).astype(int)
        label_map = {0: "Low", 1: "Medium", 2: "High"}
        vid_df["engagement_label"] = vid_df["engagement_level"].map(label_map)

    out_path = cfg.paths.processed_dir / "video_level_dataset.parquet"
    vid_df.to_parquet(out_path, index=False)
    return vid_df, stats_meta


def analyze_engagement_sentiment_gap(
    cfg: ProjectConfig,
    vid_df: pd.DataFrame,
    *,
    save_plot: bool = True,
) -> dict[str, Any]:
    """Compute Pearson/Spearman correlations and 4-quadrant Engagement-Sentiment Gap Matrix."""
    cfg.ensure_directories()
    x = vid_df["net_sentiment"].astype(float).values
    y = vid_df["vid_engagement_rate"].astype(float).values

    pearson_r, pearson_p = stats.pearsonr(x, y) if len(vid_df) >= 3 and np.std(x) > 0 and np.std(y) > 0 else (0.0, 1.0)
    spearman_r, spearman_p = stats.spearmanr(x, y) if len(vid_df) >= 3 and np.std(x) > 0 and np.std(y) > 0 else (0.0, 1.0)

    med_sent = float(np.median(x))
    med_eng = float(np.median(y))

    def _quadrant(row: pd.Series) -> str:
        hi_eng = row["vid_engagement_rate"] >= med_eng
        hi_sent = row["net_sentiment"] >= med_sent
        if hi_eng and hi_sent:
            return "Q1_Viral_Positive"
        if hi_eng and not hi_sent:
            return "Q2_Viral_Controversial_Gap"
        if not hi_eng and hi_sent:
            return "Q3_Hidden_Gem_Positive"
        return "Q4_Low_Performance"

    quadrants = vid_df.apply(_quadrant, axis=1)
    quad_counts = quadrants.value_counts().to_dict()

    summary = {
        "n_videos": int(len(vid_df)),
        "mean_pct_pos": round(float(vid_df["pct_pos"].mean()), 4),
        "mean_pct_neu": round(float(vid_df["pct_neu"].mean()), 4),
        "mean_pct_neg": round(float(vid_df["pct_neg"].mean()), 4),
        "pearson_r": round(float(pearson_r), 4),
        "pearson_p": round(float(pearson_p), 6),
        "spearman_rho": round(float(spearman_r), 4),
        "spearman_p": round(float(spearman_p), 6),
        "median_net_sentiment": round(med_sent, 4),
        "median_engagement_rate": round(med_eng, 4),
        "quadrant_counts": {str(k): int(v) for k, v in quad_counts.items()},
    }
    write_json(cfg.paths.reports_dir / f"engagement_gap_analysis_{cfg.dataset_version}.json", summary)

    if save_plot and not vid_df.empty:
        fig, ax = plt.subplots(figsize=(8.5, 6))
        colors = vid_df["vid_is_ad"].map({0: "#2E86AB", 1: "#E94F37"})
        ax.scatter(x, y, c=colors, alpha=0.75, edgecolors="white", s=55)
        ax.axvline(med_sent, color="gray", linestyle="--", linewidth=1.2)
        ax.axhline(med_eng, color="gray", linestyle="--", linewidth=1.2)
        ax.set_title(
            f"Engagement–Sentiment Gap Matrix (r={pearson_r:.3f}, rho={spearman_r:.3f})"
        )
        ax.set_xlabel("Net Sentiment (pct_pos - pct_neg)")
        ax.set_ylabel("Video Engagement Rate")
        plt.tight_layout()
        fig.savefig(cfg.paths.figures_dir / "05_engagement_sentiment_gap_matrix.png", dpi=150)
        plt.close(fig)

    return summary


def get_ml_feature_columns() -> tuple[list[str], list[str], str]:
    """Return strictly non-leaking, non-multicollinear `(numeric_cols, categorical_cols, text_col)`."""
    numeric_cols = [
        "net_sentiment",
        "sentiment_entropy",
        "avg_cmt_word_count",
        "reply_ratio",
        "vid_duration",
        "vid_hashtag_count",
        "vid_is_ad",
        "vid_post_hour",
        "vid_post_day",
        "vid_existtime_hrs",
        "caption_word_count",
        "log_kol_follower_count",
        "kol_verified",
        "kol_avg_hearts_per_video",
    ]
    categorical_cols = ["kol_tier", "topic"]
    text_col = "vid_text_for_tfidf"
    assert FORBIDDEN_LEAKAGE_COLS.isdisjoint(set(numeric_cols) | set(categorical_cols) | {text_col})
    return numeric_cols, categorical_cols, text_col


def build_zero_leakage_preprocessor(
    cfg: ProjectConfig,
    *,
    svd_components_override: int | None = None,
) -> ColumnTransformer:
    """Build `ColumnTransformer` fitting Scaler, OHE, and TF-IDF+SVD strictly inside each CV fold."""
    eg_cfg = cfg.raw["engagement_gap"]
    num_cols, cat_cols, text_col = get_ml_feature_columns()
    max_feats = int(eg_cfg.get("tfidf_max_features", 300))
    n_svd = (
        int(svd_components_override)
        if svd_components_override is not None
        else int(eg_cfg.get("svd_components", 8))
    )

    text_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=max_feats, min_df=1)),
        ("svd", TruncatedSVD(n_components=n_svd, random_state=cfg.seed)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("txt", text_pipe, text_col),
        ],
        remainder="drop",
    )


def build_regularized_models(cfg: ProjectConfig) -> dict[str, Any]:
    """Build small-data anti-overfit pure-ML models (200-600 videos)."""
    eg_cfg = cfg.raw["engagement_gap"]
    ao = eg_cfg.get("anti_overfit", {})
    seed = cfg.seed
    selected = set(eg_cfg.get("models", ["logistic", "rf", "xgboost", "lightgbm"]))

    models: dict[str, Any] = {}
    if "logistic" in selected:
        models["logistic"] = LogisticRegression(
            C=0.5, max_iter=1000, class_weight="balanced", random_state=seed
        )
    if "rf" in selected:
        models["rf"] = RandomForestClassifier(
            n_estimators=200,
            max_depth=int(ao.get("rf_max_depth", 4)),
            min_samples_leaf=int(ao.get("rf_min_samples_leaf", 5)),
            max_features="sqrt",
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    if "xgboost" in selected:
        try:
            from xgboost import XGBClassifier  # type: ignore

            models["xgboost"] = XGBClassifier(
                n_estimators=150,
                max_depth=int(ao.get("xgb_max_depth", 3)),
                learning_rate=0.05,
                min_child_weight=int(ao.get("xgb_min_child_weight", 5)),
                subsample=float(ao.get("subsample", 0.8)),
                colsample_bytree=float(ao.get("colsample_bytree", 0.8)),
                reg_lambda=2.0,
                random_state=seed,
                eval_metric="mlogloss",
                n_jobs=-1,
            )
        except ImportError:
            log.warning("`xgboost` not installed; skipping XGBClassifier.")
    if "lightgbm" in selected:
        try:
            from lightgbm import LGBMClassifier  # type: ignore

            models["lightgbm"] = LGBMClassifier(
                n_estimators=150,
                max_depth=int(ao.get("lgbm_max_depth", 3)),
                num_leaves=7,
                learning_rate=0.05,
                min_child_samples=int(ao.get("lgbm_min_child_samples", 10)),
                subsample=float(ao.get("subsample", 0.8)),
                colsample_bytree=float(ao.get("colsample_bytree", 0.8)),
                class_weight="balanced",
                random_state=seed,
                verbose=-1,
                n_jobs=-1,
            )
        except ImportError:
            log.warning("`lightgbm` not installed; skipping LGBMClassifier.")
    return models


def _evaluate_cv_scheme(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray | None,
    splitter: Any,
    base_preprocessor: ColumnTransformer,
    estimator: Any,
) -> dict[str, float]:
    bal_accs, macro_f1s, aucs = [], [], []
    n_classes = len(np.unique(y))

    split_iter = splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)
    for tr_idx, va_idx in split_iter:
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        if len(np.unique(y_tr)) < 2:
            continue

        pipe = Pipeline([
            ("prep", clone(base_preprocessor)),
            ("clf", clone(estimator)),
        ])
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_va)
        bal_accs.append(float(balanced_accuracy_score(y_va, preds)))
        macro_f1s.append(float(f1_score(y_va, preds, average="macro", zero_division=0)))

        if hasattr(pipe, "predict_proba") and len(np.unique(y_va)) == n_classes:
            probs = pipe.predict_proba(X_va)
            try:
                if n_classes == 2:
                    aucs.append(float(roc_auc_score(y_va, probs[:, 1])))
                else:
                    aucs.append(float(roc_auc_score(y_va, probs, multi_class="ovr", average="macro")))
            except ValueError:
                pass

    return {
        "balanced_accuracy": round(float(np.mean(bal_accs)) if bal_accs else 0.0, 4),
        "macro_f1": round(float(np.mean(macro_f1s)) if macro_f1s else 0.0, 4),
        "roc_auc": round(float(np.mean(aucs)) if aucs else 0.0, 4),
    }


def run_engagement_ml_benchmark(
    cfg: ProjectConfig,
    vid_df: pd.DataFrame,
    *,
    export_explainability: bool = True,
) -> dict[str, Any]:
    """Run dual CV (StratifiedKFold + StratifiedGroupKFold by kol_username), Permutation Importance & SHAP."""
    cfg.ensure_directories()
    num_cols, cat_cols, text_col = get_ml_feature_columns()
    X = vid_df[num_cols + cat_cols + [text_col]].copy()
    y = vid_df["engagement_level"].astype(int).values
    groups = vid_df["kol_username"].astype(str).values

    # Safely cap SVD components for small pilot datasets
    eg_cfg = cfg.raw["engagement_gap"]
    n_splits_cfg = int(eg_cfg.get("cv_splits", 5))
    min_class_count = int(pd.Series(y).value_counts().min())
    n_splits_skf = max(2, min(n_splits_cfg, min_class_count))
    n_unique_kols = len(np.unique(groups))
    n_splits_sgkf = max(2, min(n_splits_cfg, n_unique_kols, min_class_count))

    svd_k = min(int(eg_cfg.get("svd_components", 8)), max(1, len(vid_df) // 4))
    preprocessor = build_zero_leakage_preprocessor(cfg, svd_components_override=svd_k)
    models = build_regularized_models(cfg)

    skf = StratifiedKFold(n_splits=n_splits_skf, shuffle=True, random_state=cfg.seed)
    sgkf = StratifiedGroupKFold(n_splits=n_splits_sgkf) if n_unique_kols >= 2 else None

    results: dict[str, Any] = {"cv_splits_skf": n_splits_skf, "cv_splits_sgkf": n_splits_sgkf, "models": {}}
    best_name, best_score = "", -1.0

    for name, est in models.items():
        skf_metrics = _evaluate_cv_scheme(X, y, None, skf, preprocessor, est)
        sgkf_metrics = (
            _evaluate_cv_scheme(X, y, groups, sgkf, preprocessor, est) if sgkf is not None else {}
        )
        results["models"][name] = {
            "stratified_kfold": skf_metrics,
            "stratified_group_kfold_kol": sgkf_metrics,
        }
        if skf_metrics["balanced_accuracy"] > best_score:
            best_score = skf_metrics["balanced_accuracy"]
            best_name = name

    results["best_model"] = best_name
    write_json(cfg.paths.reports_dir / f"engagement_ml_cv_{cfg.dataset_version}.json", results)

    # Fit best model on full X, y for Permutation Importance & SHAP Beeswarm Plot
    if export_explainability and best_name and best_name in models:
        best_pipe = Pipeline([
            ("prep", clone(preprocessor)),
            ("clf", clone(models[best_name])),
        ])
        best_pipe.fit(X, y)

        # 1. Permutation Importance (on raw feature columns -> directly interpretable!)
        perm = permutation_importance(
            best_pipe, X, y, n_repeats=10, scoring="balanced_accuracy", random_state=cfg.seed, n_jobs=-1
        )
        perm_df = pd.DataFrame({
            "feature": list(X.columns),
            "importance_mean": perm.importances_mean.round(4),
            "importance_std": perm.importances_std.round(4),
        }).sort_values("importance_mean", ascending=False)
        perm_df.to_csv(
            cfg.paths.reports_dir / f"permutation_importance_{best_name}.csv",
            index=False,
            encoding="utf-8-sig",
        )

        fig, ax = plt.subplots(figsize=(8, 5.5))
        top_p = perm_df.head(12)
        ax.barh(top_p["feature"], top_p["importance_mean"], xerr=top_p["importance_std"], color="#4C78A8")
        ax.invert_yaxis()
        ax.set_title(f"Permutation Importance (Balanced Accuracy) — {best_name}")
        plt.tight_layout()
        fig.savefig(cfg.paths.figures_dir / f"06_permutation_importance_{best_name}.png", dpi=150)
        plt.close(fig)

        # 2. SHAP Beeswarm Plot (for tree models when `shap` is installed)
        if best_name in ("rf", "xgboost", "lightgbm"):
            try:
                import shap  # type: ignore

                prep_fitted = best_pipe.named_steps["prep"]
                clf_fitted = best_pipe.named_steps["clf"]
                X_trans = prep_fitted.transform(X)
                feat_names = list(prep_fitted.get_feature_names_out())

                explainer = shap.TreeExplainer(clf_fitted)
                shap_vals = explainer.shap_values(X_trans)
                # For multi-class (shape N x F x C or list of C arrays), plot High-Engagement class (-1)
                if isinstance(shap_vals, list):
                    sv_plot = shap_vals[-1]
                elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
                    sv_plot = shap_vals[:, :, -1]
                else:
                    sv_plot = shap_vals

                plt.figure(figsize=(9, 6))
                shap.summary_plot(sv_plot, X_trans, feature_names=feat_names, show=False, max_display=12)
                plt.title(f"SHAP Beeswarm (High Engagement Class) — {best_name}")
                plt.tight_layout()
                plt.savefig(cfg.paths.figures_dir / f"07_shap_beeswarm_{best_name}.png", dpi=150)
                plt.close()
            except ImportError:
                log.warning("`shap` not installed; skipping SHAP Beeswarm plot.")

    return results
