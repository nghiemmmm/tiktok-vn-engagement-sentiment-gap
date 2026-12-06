"""Branch 1 Baseline: Batch PhoBERT-v2 embeddings + Pure Scikit-learn ML (Zero TensorFlow).

Adapted and improved from `nmhongtram/tiktok-sentiment-analysis/code/TikTok_sentiment.ipynb`:
- Uses `cleaned_text_phobert` (fixes raw-column bug in original notebook).
- Batched extraction with `attention_mask`-weighted mean pooling + `.npy` disk cache.
- Pure scikit-learn classifiers (`LogisticRegression`, `SVC`, `RandomForestClassifier`, `MLPClassifier`)
  with `class_weight="balanced"` and `scoring="f1_macro"` (avoids TF/PyTorch GPU VRAM conflicts).
"""

from __future__ import annotations

import gc
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from src.core.config import ProjectConfig


def extract_phobert_embeddings_batched(
    texts: list[str],
    *,
    model_name: str = "vinai/phobert-base-v2",
    batch_size: int = 64,
    max_length: int = 256,
    cache_path: Path | None = None,
) -> np.ndarray:
    """Extract attention-mask-weighted mean-pooled 768-d embeddings with optional `.npy` cache."""
    if cache_path is not None and cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape[0] == len(texts):
            return arr

    import torch
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch_texts = [str(t or "") for t in texts[start : start + batch_size]]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            outputs = model(**enc)
            hidden = outputs.last_hidden_state  # (B, L, H)
            mask = enc["attention_mask"].unsqueeze(-1).float()  # (B, L, 1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            chunks.append(pooled.cpu().numpy().astype(np.float32))

    embeddings = np.vstack(chunks) if chunks else np.empty((0, 768), dtype=np.float32)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embeddings)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return embeddings


def train_baseline_ml_suite(
    cfg: ProjectConfig,
    train_df: pd.DataFrame,
    X_train: np.ndarray,
    *,
    save_models: bool = True,
) -> dict[str, Any]:
    """Train balanced sklearn classifiers with RandomizedSearchCV (`scoring='f1_macro'`)."""
    ml_cfg = cfg.raw["modeling"]["baseline_ml"]
    y_train = train_df["label_id"].values
    scoring = str(ml_cfg.get("cv_scoring", "f1_macro"))
    seed = cfg.seed

    specs: dict[str, tuple[Any, dict[str, Any]]] = {
        "logistic": (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
            {"C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "svm": (
            SVC(class_weight="balanced", probability=True, random_state=seed),
            {"C": [0.1, 1.0, 10.0], "kernel": ["linear", "rbf"]},
        ),
        "rf": (
            RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=-1),
            {"n_estimators": [100, 200], "max_depth": [None, 20, 40]},
        ),
        "mlp": (
            MLPClassifier(hidden_layer_sizes=(256, 128), early_stopping=True, max_iter=30, random_state=seed),
            {"alpha": [1e-4, 1e-3, 1e-2]},
        ),
    }

    trained: dict[str, Any] = {}
    selected = ml_cfg.get("classifiers", ["logistic", "svm", "rf", "mlp"])
    n_splits = min(5, max(2, int(pd.Series(y_train).value_counts().min())))

    for name in selected:
        if name not in specs:
            continue
        est, param_dist = specs[name]
        n_iter = min(6, int(np.prod([len(v) for v in param_dist.values()])))
        search = RandomizedSearchCV(
            est,
            param_distributions=param_dist,
            n_iter=n_iter,
            cv=n_splits,
            scoring=scoring,
            random_state=seed,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        trained[name] = best_model

        if save_models:
            out_path = cfg.paths.checkpoints_dir / f"baseline_{name}.pkl"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("wb") as fh:
                pickle.dump(best_model, fh)

    return trained
