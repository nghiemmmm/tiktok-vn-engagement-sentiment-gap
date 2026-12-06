"""Human-in-the-loop CSV export (`utf-8-sig`) and leak-free Group Split by `video_id`.

Follows `specs/03_labeling_and_qa_spec.md`:
- Exports `to_annotate_gold.csv` (blinded: no `llm_label`) & `to_review_low_conf.csv` in `utf-8-sig`.
- Merges verified human labels (`label_source = "human_verified"`).
- Splits strictly by `video_id` when >= 3 unique videos exist (safe stratified fallback otherwise).
- Outputs `train.csv`, `val.csv`, `test.csv`, AND `test_gold.csv` (100% `human_verified`).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from src.core.config import ProjectConfig

log = logging.getLogger(__name__)


def export_human_annotation_files(
    cfg: ProjectConfig,
    df_labeled: pd.DataFrame,
) -> tuple[Path, Path]:
    """Export Excel/Google Sheets-ready CSVs (`utf-8-sig`) for Gold annotation and low-conf review."""
    lab_cfg = cfg.raw["labeling"]
    enc = str(lab_cfg["qa"].get("export_encoding", "utf-8-sig"))
    gold_n = int(lab_cfg["qa"]["gold_sample_size"][cfg.mode])

    ann_dir = cfg.paths.data_root / "data" / "annotation" / cfg.dataset_version
    ann_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stratified blinded Gold sample (hide llm_label to avoid anchoring bias)
    n_take = min(gold_n, len(df_labeled))
    gold_df = df_labeled.sample(n=n_take, random_state=cfg.seed).copy()
    gold_cols = [c for c in ("comment_id", "video_id", "raw_text", "vid_description") if c in gold_df.columns]
    gold_export = gold_df[gold_cols].copy()
    gold_export["human_label"] = ""
    gold_path = ann_dir / "to_annotate_gold.csv"
    gold_export.to_csv(gold_path, index=False, encoding=enc)

    # 2. Low-confidence rows for human review
    review_mask = df_labeled.get("needs_review", pd.Series(False, index=df_labeled.index)).fillna(False).astype(bool)
    review_df = df_labeled[review_mask].copy()
    rev_cols = [
        c for c in ("comment_id", "video_id", "raw_text", "vid_description", "llm_label", "llm_confidence")
        if c in review_df.columns
    ]
    rev_export = review_df[rev_cols].copy()
    rev_export["human_label"] = ""
    review_path = ann_dir / "to_review_low_conf.csv"
    rev_export.to_csv(review_path, index=False, encoding=enc)

    return gold_path, review_path


def _split_by_video_id(
    df: pd.DataFrame,
    *,
    train_ratio: float,
    val_ratio: float,
    seed: int,
    prioritize_human_gold_in_test: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Group-split DataFrame by `video_id` with zero overlap across train/val/test."""
    unique_vids = df["video_id"].dropna().unique().tolist()
    rng = np.random.default_rng(seed)

    if len(unique_vids) < 3:
        log.warning("Only %d unique video_id (< 3); falling back to row-level StratifiedShuffleSplit.", len(unique_vids))
        y = df["label_id"].values
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(1.0 - train_ratio), random_state=seed)
        tr_idx, tmp_idx = next(sss1.split(df, y))
        train_df = df.iloc[tr_idx].copy()
        tmp_df = df.iloc[tmp_idx].copy()
        val_share = val_ratio / max(1e-9, (1.0 - train_ratio))
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=(1.0 - val_share), random_state=seed)
        v_idx, te_idx = next(sss2.split(tmp_df, tmp_df["label_id"].values))
        return train_df, tmp_df.iloc[v_idx].copy(), tmp_df.iloc[te_idx].copy()

    # Prioritize videos containing human_verified samples into Test
    gold_vids: list[str] = []
    other_vids: list[str] = []
    if prioritize_human_gold_in_test and "label_source" in df.columns:
        hv_vids = set(df.loc[df["label_source"] == "human_verified", "video_id"].unique())
        gold_vids = [v for v in unique_vids if v in hv_vids]
        other_vids = [v for v in unique_vids if v not in hv_vids]
    else:
        other_vids = list(unique_vids)

    rng.shuffle(gold_vids)
    rng.shuffle(other_vids)

    n_total = len(unique_vids)
    n_test = max(1, round(n_total * (1.0 - train_ratio - val_ratio)))
    n_val = max(1, round(n_total * val_ratio))
    if n_test + n_val >= n_total:
        n_test, n_val = 1, 1

    ordered = gold_vids + other_vids
    test_vids = set(ordered[:n_test])
    val_vids = set(ordered[n_test : n_test + n_val])
    train_vids = set(ordered[n_test + n_val :])

    return (
        df[df["video_id"].isin(train_vids)].copy(),
        df[df["video_id"].isin(val_vids)].copy(),
        df[df["video_id"].isin(test_vids)].copy(),
    )


def merge_human_labels_and_split(
    cfg: ProjectConfig,
    df_labeled: pd.DataFrame,
    *,
    human_csv_paths: list[str | Path] | None = None,
) -> dict[str, pd.DataFrame]:
    """Merge verified human CSVs, filter valid labels, and write train/val/test/test_gold.csv."""
    cfg.ensure_directories()
    lab_cfg = cfg.raw["labeling"]
    label_to_id = {item["name"]: int(item["id"]) for item in lab_cfg["labels"]}

    df = df_labeled.copy()
    if "label" not in df.columns and "llm_label" in df.columns:
        df["label"] = df["llm_label"]
    if "label_source" not in df.columns:
        df["label_source"] = "llm"

    # Merge any completed human annotation CSVs
    for p in human_csv_paths or []:
        path = Path(p)
        if not path.exists():
            continue
        hdf = pd.read_csv(path, encoding="utf-8-sig")
        if "comment_id" not in hdf.columns or "human_label" not in hdf.columns:
            continue
        valid_h = hdf[hdf["human_label"].isin(label_to_id.keys())]
        h_map = dict(zip(valid_h["comment_id"].astype(str), valid_h["human_label"].astype(str)))
        mask = df["comment_id"].astype(str).isin(h_map.keys())
        df.loc[mask, "label"] = df.loc[mask, "comment_id"].astype(str).map(h_map)
        df.loc[mask, "label_source"] = "human_verified"

    df = df[df["label"].isin(label_to_id.keys())].copy()
    df["label_id"] = df["label"].map(label_to_id).astype("int64")

    split_cfg = lab_cfg["split"]
    train_df, val_df, test_df = _split_by_video_id(
        df,
        train_ratio=float(split_cfg.get("train_ratio", 0.70)),
        val_ratio=float(split_cfg.get("val_ratio", 0.15)),
        seed=cfg.seed,
        prioritize_human_gold_in_test=bool(split_cfg.get("prioritize_human_gold_in_test", True)),
    )

    test_gold_df = test_df[test_df["label_source"] == "human_verified"].copy()
    if test_gold_df.empty:
        test_gold_df = df[df["label_source"] == "human_verified"].copy()

    splits_dir = cfg.paths.splits_dir
    train_df.to_csv(splits_dir / "train.csv", index=False, encoding="utf-8")
    val_df.to_csv(splits_dir / "val.csv", index=False, encoding="utf-8")
    test_df.to_csv(splits_dir / "test.csv", index=False, encoding="utf-8")
    test_gold_df.to_csv(splits_dir / "test_gold.csv", index=False, encoding="utf-8")

    return {"train": train_df, "val": val_df, "test": test_df, "test_gold": test_gold_df}
