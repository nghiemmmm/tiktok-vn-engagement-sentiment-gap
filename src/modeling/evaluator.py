"""Stage 6 Evaluation: Dual test/test_gold scoring, `metrics_*.json`, `eval_summary.md` & Error Analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.core.config import ProjectConfig
from src.core.io_utils import write_json


def _score_split(y_true: np.ndarray, y_pred: np.ndarray, minority_class_id: int) -> dict[str, float]:
    if len(y_true) == 0:
        return {"macro_f1": 0.0, "minority_f1": 0.0, "weighted_f1": 0.0, "accuracy": 0.0}
    per_class_f1 = f1_score(y_true, y_pred, average=None, labels=sorted(set(y_true) | set(y_pred)), zero_division=0)
    label_list = sorted(set(y_true) | set(y_pred))
    min_f1 = float(per_class_f1[label_list.index(minority_class_id)]) if minority_class_id in label_list else 0.0
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "minority_f1": round(min_f1, 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
    }


def evaluate_predictions(
    cfg: ProjectConfig,
    *,
    model_name: str,
    y_true_full: np.ndarray,
    y_pred_full: np.ndarray,
    y_true_gold: np.ndarray | None = None,
    y_pred_gold: np.ndarray | None = None,
    latency_ms_per_sample: float = 0.0,
    model_size_mb: float = 0.0,
    plot_cm: bool = True,
) -> dict[str, Any]:
    """Compute standardized metrics on `test.csv` & `test_gold.csv` and save `metrics_*.json`."""
    cfg.ensure_directories()
    minority_id = int(cfg.raw["modeling"].get("minority_class_id", 0))
    label_names = [item["name"] for item in cfg.raw["labeling"]["labels"]]

    metrics_full = _score_split(np.asarray(y_true_full), np.asarray(y_pred_full), minority_id)
    metrics_gold = (
        _score_split(np.asarray(y_true_gold), np.asarray(y_pred_gold), minority_id)
        if y_true_gold is not None and y_pred_gold is not None and len(y_true_gold) > 0
        else metrics_full
    )

    payload = {
        "model_name": model_name,
        "dataset_version": cfg.dataset_version,
        "seed": cfg.seed,
        "test_full": metrics_full,
        "test_gold": metrics_gold,
        "latency_ms_per_sample": round(float(latency_ms_per_sample), 3),
        "model_size_mb": round(float(model_size_mb), 2),
    }
    write_json(cfg.paths.reports_dir / f"metrics_{model_name}_{cfg.dataset_version}.json", payload)

    if plot_cm and len(y_true_full) > 0:
        cm = confusion_matrix(y_true_full, y_pred_full, labels=list(range(len(label_names))))
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=label_names, yticklabels=label_names, ax=ax)
        ax.set_title(f"Confusion Matrix — {model_name}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        plt.tight_layout()
        fig.savefig(cfg.paths.figures_dir / f"cm_{model_name}.png", dpi=150)
        plt.close(fig)

    return payload


def compile_eval_summary(cfg: ProjectConfig) -> Path:
    """Aggregate all `metrics_*_<ver>.json` files into a single Markdown comparison table."""
    pattern = f"metrics_*_{cfg.dataset_version}.json"
    files = sorted(cfg.paths.reports_dir.glob(pattern))
    lines = [
        f"# Evaluation Summary (`{cfg.dataset_version}`)",
        "",
        "| Model | Gold Macro-F1 | Gold Minority-F1 | Full Macro-F1 | Full Accuracy | Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for fp in files:
        m = json.loads(fp.read_text(encoding="utf-8"))
        tg, tf = m["test_gold"], m["test_full"]
        lines.append(
            f"| `{m['model_name']}` | **{tg['macro_f1']:.4f}** | {tg['minority_f1']:.4f} | "
            f"{tf['macro_f1']:.4f} | {tf['accuracy']:.4f} | {m['latency_ms_per_sample']:.2f} |"
        )
    out_path = cfg.paths.reports_dir / "eval_summary.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def export_error_analysis(
    cfg: ProjectConfig,
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    *,
    model_name: str = "best_model",
    max_samples: int = 30,
) -> Path:
    """Export top misclassified samples in `utf-8-sig` CSV for qualitative Error Analysis."""
    id_to_name = {int(item["id"]): str(item["name"]) for item in cfg.raw["labeling"]["labels"]}
    df = test_df.copy()
    df["pred_label_id"] = np.asarray(y_pred)
    df["pred_label"] = df["pred_label_id"].map(id_to_name)
    df["true_label"] = df["label_id"].map(id_to_name)
    if y_prob is not None:
        df["pred_prob"] = np.max(np.asarray(y_prob), axis=-1).round(4)
    else:
        df["pred_prob"] = np.nan

    errors = df[df["pred_label_id"] != df["label_id"]].head(max_samples).copy()
    errors["error_category"] = ""  # To be annotated: sarcasm / new_teencode / missing_context / boundary
    cols = [
        c for c in ("comment_id", "video_id", "raw_text", "true_label", "pred_label", "pred_prob", "error_category")
        if c in errors.columns
    ]
    out_path = cfg.paths.reports_dir / f"error_analysis_{model_name}.csv"
    errors[cols].to_csv(out_path, index=False, encoding="utf-8-sig")
    return out_path
