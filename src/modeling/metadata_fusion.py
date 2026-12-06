"""Branch 3A: Transformer + Discrete KOL/Video Metadata Fusion (`CustLinear` / `BasisCustLinear`).

Adapted from `sonlam1102/vispamdetection/meta-data/BERT/pt-vispam-phobert-category.ipynb`:
- Combines Transformer pooled text representation with discrete metadata embeddings
  (`vid_is_ad` in {0, 1} and binned `kol_tier` in {nano, micro, macro, mega}).
"""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore


if nn is not None:

    class BasisCustLinear(nn.Module):
        """Low-rank basis-conditioned classification head over discrete metadata IDs."""

        def __init__(
            self,
            meta_cardinalities: list[int],
            state_size: int,
            num_classes: int,
            meta_dim: int = 32,
            num_bases: int = 4,
        ) -> None:
            super().__init__()
            self.state_size = state_size
            self.num_classes = num_classes
            self.embeddings = nn.ModuleList([nn.Embedding(card, meta_dim) for card in meta_cardinalities])
            total_meta_dim = meta_dim * len(meta_cardinalities)
            self.proj = nn.Sequential(
                nn.Linear(total_meta_dim, 64),
                nn.Tanh(),
                nn.Linear(64, num_bases, bias=False),
                nn.Softmax(dim=1),
                nn.Linear(num_bases, state_size * num_classes),
            )

        def forward(self, text_repr: torch.Tensor, meta_ids: list[torch.Tensor]) -> torch.Tensor:
            conc = torch.cat([emb(idx) for emb, idx in zip(self.embeddings, meta_ids)], dim=1)
            weights = self.proj(conc).view(text_repr.shape[0], self.state_size, self.num_classes)
            return torch.bmm(text_repr.unsqueeze(1), weights).squeeze(1)


    class MetadataFusionClassifier(nn.Module):
        """Backbone Transformer (ViSoBERT/PhoBERT) + BasisCustLinear over KOL/video metadata."""

        def __init__(
            self,
            backbone_name: str,
            meta_cardinalities: list[int],
            num_classes: int,
            dropout: float = 0.2,
        ) -> None:
            super().__init__()
            from transformers import AutoModel

            self.encoder = AutoModel.from_pretrained(backbone_name)
            hidden = self.encoder.config.hidden_size
            self.drop = nn.Dropout(dropout)
            self.head = BasisCustLinear(
                meta_cardinalities=meta_cardinalities,
                state_size=hidden,
                num_classes=num_classes,
            )
            self.bias = nn.Parameter(torch.zeros(1, num_classes))

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            meta_ids: list[torch.Tensor],
        ) -> torch.Tensor:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            # Mean pooling masked by attention_mask (works for both RoBERTa/ViSoBERT & PhoBERT)
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            return self.head(self.drop(pooled), meta_ids) + self.bias
