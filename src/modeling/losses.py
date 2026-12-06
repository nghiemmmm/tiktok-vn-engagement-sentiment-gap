"""Imbalanced-class loss functions & balanced class weights.

Adapted from:
- `Dorayaki1201/Toxic-Comment-Classification/src/transformer.py` (`compute_class_weights`)
- `HuNom12/Phobert-focal-subcon/src/losses.py` (`FocalLoss`, `SupConLoss`, `JointFocalSupConLoss`)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore


def compute_class_weights(labels: Sequence[int], n_classes: int) -> list[float]:
    """Balanced class weights: `N / (n_classes * count_c)`."""
    arr = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(arr, minlength=n_classes)
    if (counts == 0).any():
        raise ValueError(f"Zero-count class found in training labels: {counts.tolist()}")
    return (len(arr) / (n_classes * counts)).tolist()


if nn is not None:

    class FocalLoss(nn.Module):
        """Multi-class Focal Loss with optional per-class alpha weights."""

        def __init__(self, gamma: float = 2.0, alpha: torch.Tensor | None = None, reduction: str = "mean"):
            super().__init__()
            self.gamma = gamma
            self.alpha = alpha
            self.reduction = reduction

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            weight = self.alpha.to(logits.device) if self.alpha is not None else None
            ce = F.cross_entropy(logits, targets, weight=weight, reduction="none")
            pt = torch.exp(-ce)
            loss = ((1.0 - pt) ** self.gamma) * ce
            if self.reduction == "mean":
                return loss.mean()
            if self.reduction == "sum":
                return loss.sum()
            return loss


    class SupConLoss(nn.Module):
        """Supervised Contrastive Loss (Khosla et al., NeurIPS 2020)."""

        def __init__(self, temperature: float = 0.07):
            super().__init__()
            self.temperature = temperature

        def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            device = features.device
            batch_size = features.shape[0]
            labels = labels.contiguous().view(-1, 1)
            mask = torch.eq(labels, labels.T).float().to(device)

            sim_matrix = torch.matmul(features, features.T) / self.temperature
            sim_max, _ = torch.max(sim_matrix, dim=1, keepdim=True)
            logits = sim_matrix - sim_max.detach()

            logits_mask = torch.ones_like(mask) - torch.eye(batch_size, device=device)
            mask = mask * logits_mask

            exp_logits = torch.exp(logits) * logits_mask
            log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)

            pos_per_row = mask.sum(1)
            valid_rows = pos_per_row > 0
            if valid_rows.sum() == 0:
                return torch.tensor(0.0, device=device, requires_grad=True)

            mean_log_prob_pos = (mask[valid_rows] * log_prob[valid_rows]).sum(1) / pos_per_row[valid_rows]
            return -mean_log_prob_pos.mean()


    class JointFocalSupConLoss(nn.Module):
        def __init__(
            self,
            gamma: float = 2.0,
            alpha: torch.Tensor | None = None,
            temperature: float = 0.07,
            lambda_supcon: float = 0.2,
        ):
            super().__init__()
            self.focal = FocalLoss(gamma=gamma, alpha=alpha)
            self.supcon = SupConLoss(temperature=temperature)
            self.lambda_supcon = lambda_supcon

        def forward(
            self, logits: torch.Tensor, proj_features: torch.Tensor, targets: torch.Tensor
        ) -> torch.Tensor:
            return self.focal(logits, targets) + self.lambda_supcon * self.supcon(proj_features, targets)
