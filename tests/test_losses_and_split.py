"""Unit tests for leak-free Group Split, `test_gold.csv`, Class Weights, FocalLoss & Evaluator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.core.config import load_config
from src.labeling.splitter import export_human_annotation_files, merge_human_labels_and_split
from src.modeling.evaluator import compile_eval_summary, evaluate_predictions, export_error_analysis
from src.modeling.losses import compute_class_weights

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "task_config.yaml"


def test_group_split_zero_video_leakage_and_test_gold(tmp_path: Path):
    cfg = load_config(CONFIG_PATH, data_root_override=tmp_path, force_colab=False)

    # 6 distinct videos x 3 comments = 18 comments
    rows = []
    labels = ["NEGATIVE", "NEUTRAL", "POSITIVE"]
    for v_idx in range(6):
        for c_idx in range(3):
            lbl = labels[(v_idx + c_idx) % 3]
            rows.append({
                "comment_id": f"c_{v_idx}_{c_idx}",
                "video_id": f"vid_{v_idx}",
                "raw_text": f"Bình luận mẫu {v_idx}_{c_idx}",
                "vid_description": f"Video {v_idx}",
                "llm_label": lbl,
                "llm_confidence": 0.65 if c_idx == 0 else 0.90,
                "needs_review": c_idx == 0,
                "label": lbl,
                "label_source": "llm",
            })
    df_labeled = pd.DataFrame(rows)

    gold_csv, review_csv = export_human_annotation_files(cfg, df_labeled)
    assert gold_csv.exists() and review_csv.exists()

    # Simulate human filling gold CSV for video 0
    gdf = pd.read_csv(gold_csv, encoding="utf-8-sig", dtype={"human_label": "object"})
    gdf.loc[gdf["video_id"] == "vid_0", "human_label"] = "NEGATIVE"
    gdf.to_csv(gold_csv, index=False, encoding="utf-8-sig")

    splits = merge_human_labels_and_split(cfg, df_labeled, human_csv_paths=[gold_csv])
    tr_vids = set(splits["train"]["video_id"])
    va_vids = set(splits["val"]["video_id"])
    te_vids = set(splits["test"]["video_id"])

    # Strict zero leakage across splits!
    assert tr_vids.isdisjoint(va_vids)
    assert tr_vids.isdisjoint(te_vids)
    assert va_vids.isdisjoint(te_vids)

    # test_gold.csv must contain 100% human_verified rows
    assert len(splits["test_gold"]) > 0
    assert (splits["test_gold"]["label_source"] == "human_verified").all()


def test_class_weights_focal_loss_and_evaluator(tmp_path: Path):
    cfg = load_config(CONFIG_PATH, data_root_override=tmp_path, force_colab=False)

    # Balanced class weights: minority class 0 must have highest weight
    weights = compute_class_weights([0, 1, 1, 1, 2, 2], n_classes=3)
    assert weights[0] > weights[2] > weights[1]

    # Test FocalLoss if torch is available in local venv
    try:
        import torch
        from src.modeling.losses import FocalLoss

        logits = torch.tensor([[2.0, -1.0, 0.5], [-0.5, 1.5, 0.2]], dtype=torch.float32)
        targets = torch.tensor([0, 1], dtype=torch.long)
        fl = FocalLoss(gamma=2.0, alpha=torch.tensor(weights, dtype=torch.float32))
        loss_val = fl(logits, targets)
        assert float(loss_val.item()) > 0.0
    except ImportError:
        pass

    # Test evaluator dual scoring + eval_summary.md + error_analysis CSV
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 1, 0, 1, 2])
    metrics = evaluate_predictions(
        cfg,
        model_name="visobert_focal",
        y_true_full=y_true,
        y_pred_full=y_pred,
        y_true_gold=y_true[:3],
        y_pred_gold=y_pred[:3],
        latency_ms_per_sample=4.5,
        plot_cm=False,
    )
    assert metrics["test_full"]["minority_f1"] == 1.0
    summary_md = compile_eval_summary(cfg)
    assert "visobert_focal" in summary_md.read_text(encoding="utf-8")

    test_df = pd.DataFrame({
        "comment_id": [f"c{i}" for i in range(6)],
        "video_id": ["v1"] * 6,
        "raw_text": [f"text {i}" for i in range(6)],
        "label_id": y_true,
    })
    err_csv = export_error_analysis(cfg, test_df, y_pred, model_name="visobert_focal")
    err_df = pd.read_csv(err_csv, encoding="utf-8-sig")
    assert len(err_df) == 1  # Only index 2 was misclassified
