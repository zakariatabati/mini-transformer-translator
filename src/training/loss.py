"""Padding-aware translation loss."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class TranslationLoss(nn.Module):
    """Cross-entropy over target-vocabulary logits, ignoring Spanish PAD labels."""

    def __init__(self, pad_id: int) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.cross_entropy = nn.CrossEntropyLoss(ignore_index=pad_id)

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Calculate mean token loss for [batch, length, vocab] model logits."""
        if logits.ndim != 3:
            raise ValueError("logits must have shape [batch, target_length, vocabulary]")
        if targets.ndim != 2:
            raise ValueError("targets must have shape [batch, target_length]")
        if logits.shape[:2] != targets.shape:
            raise ValueError("logit batch/length dimensions must match targets")
        if not torch.any(targets.ne(self.pad_id)):
            raise ValueError("targets contain no non-padding labels")

        return self.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )
