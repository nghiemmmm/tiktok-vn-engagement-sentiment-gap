"""Branch 2 & 3B: Fine-tune `uitnlp/visobert` / `vinai/phobert-base-v2` with Class Weight / Focal Loss.

Adapted from `Dorayaki1201/Toxic-Comment-Classification/src/transformer.py`:
- Selects `cleaned_text_visobert` for `uitnlp/visobert` and `cleaned_text_phobert` for PhoBERT.
- Supports `ce`, `weighted_ce`, and `focal` (`FocalLoss`) loss variants.
- Supports Branch 3B text+transcript pairs via `truncation="only_second"`.
- Enforces Colab T4 hygiene: `fp16=True`, `save_total_limit=1`, `gradient_accumulation_steps`,
  `metric_for_best_model="macro_f1"`, and explicit VRAM cleanup.
"""

from __future__ import annotations

import gc
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.core.config import ProjectConfig
from src.modeling.losses import compute_class_weights

log = logging.getLogger(__name__)


def seed_everything(seed: int = 42) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_text_column(cfg: ProjectConfig, model_name: str) -> str:
    col_map = cfg.raw["modeling"]["text_column_by_model"]
    if "visobert" in model_name.lower():
        return str(col_map["visobert"])
    return str(col_map["phobert"])


def train_transformer_model(
    cfg: ProjectConfig,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    model_name: str = "uitnlp/visobert",
    loss_variant: str = "weighted_ce",
    include_transcript_pair: bool = False,
) -> tuple[Any, Any, Path]:
    """Fine-tune a Vietnamese Transformer and return `(model, tokenizer, best_checkpoint_dir)`."""
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )
    from src.modeling.losses import FocalLoss

    if "visobert" in model_name.lower():
        major = int(transformers.__version__.split(".")[0])
        if major >= 5:
            raise RuntimeError(
                f"Detected transformers=={transformers.__version__}. "
                "Pin `transformers>=4.36,<5.0` because transformers 5.x breaks uitnlp/visobert tokenization."
            )

    seed_everything(cfg.seed)
    t_cfg = cfg.raw["modeling"]["transformer"]
    labels_cfg = cfg.raw["labeling"]["labels"]
    n_classes = len(labels_cfg)
    max_length = int(cfg.raw["modeling"].get("max_length", 256))
    text_col = resolve_text_column(cfg, model_name)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    class _PairOrSingleDataset(torch.utils.data.Dataset):
        def __init__(self, frame: pd.DataFrame) -> None:
            texts = frame[text_col].fillna("").astype(str).tolist()
            if include_transcript_pair and "asr_full_transcript" in frame.columns:
                pairs = frame["asr_full_transcript"].fillna("").astype(str).tolist()
                self.encodings = tokenizer(
                    texts,
                    pairs,
                    truncation=str(t_cfg.get("pair_truncation", "only_second")),
                    max_length=max_length,
                )
            else:
                self.encodings = tokenizer(texts, truncation=True, max_length=max_length)
            self.labels = frame["label_id"].astype(int).tolist()

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            item = {k: v[idx] for k, v in self.encodings.items()}
            item["labels"] = self.labels[idx]
            return item

    train_ds = _PairOrSingleDataset(train_df)
    val_ds = _PairOrSingleDataset(val_df)

    id2label = {int(item["id"]): str(item["name"]) for item in labels_cfg}
    label2id = {v: k for k, v in id2label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=n_classes, id2label=id2label, label2id=label2id
    )

    weights_tensor = None
    if loss_variant in ("weighted_ce", "focal"):
        cw = compute_class_weights(train_df["label_id"].tolist(), n_classes=n_classes)
        weights_tensor = torch.tensor(cw, dtype=torch.float32)

    focal_fn = FocalLoss(gamma=float(t_cfg.get("focal_gamma", 2.0)), alpha=weights_tensor)

    class _ImbalancedTrainer(Trainer):
        def compute_loss(self, mdl, inputs, return_outputs=False, **kwargs):  # type: ignore[override]
            labels = inputs.pop("labels")
            outputs = mdl(**inputs)
            logits = outputs.logits
            if loss_variant == "focal":
                loss = focal_fn(logits, labels)
            elif loss_variant == "weighted_ce":
                w = weights_tensor.to(logits.device) if weights_tensor is not None else None
                loss = F.cross_entropy(logits, labels, weight=w)
            else:
                loss = F.cross_entropy(logits, labels)
            return (loss, outputs) if return_outputs else loss

    def _compute_metrics(eval_pred: Any) -> dict[str, float]:
        preds = np.asarray(eval_pred.predictions).argmax(axis=-1)
        y_true = np.asarray(eval_pred.label_ids)
        return {
            "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y_true, preds)),
        }

    safe_tag = f"{model_name.split('/')[-1]}_{loss_variant}" + ("_asr" if include_transcript_pair else "")
    tmp_ckpt_dir = cfg.paths.local_tmp / f"ckpt_{safe_tag}"
    best_save_dir = cfg.paths.checkpoints_dir / safe_tag

    args = TrainingArguments(
        output_dir=str(tmp_ckpt_dir),
        num_train_epochs=float(t_cfg.get("epochs", 4)),
        per_device_train_batch_size=int(t_cfg.get("batch_size", 16)),
        per_device_eval_batch_size=int(t_cfg.get("batch_size", 16)) * 2,
        gradient_accumulation_steps=int(t_cfg.get("gradient_accumulation_steps", 1)),
        learning_rate=float(t_cfg.get("learning_rate", 2e-5)),
        warmup_ratio=float(t_cfg.get("warmup_ratio", 0.1)),
        weight_decay=float(t_cfg.get("weight_decay", 0.01)),
        fp16=bool(cfg.raw["modeling"].get("fp16", True)) and torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=int(t_cfg.get("save_total_limit", 1)),
        load_best_model_at_end=True,
        metric_for_best_model=str(t_cfg.get("metric_for_best_model", "macro_f1")),
        greater_is_better=True,
        report_to="none",
        seed=cfg.seed,
    )

    trainer = _ImbalancedTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=_compute_metrics,
    )
    trainer.train()

    best_save_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(best_save_dir))
    tokenizer.save_pretrained(str(best_save_dir))

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return model, tokenizer, best_save_dir
