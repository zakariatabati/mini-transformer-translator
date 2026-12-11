"""Manual scaled dot-product attention."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class ScaledDotProductAttention(nn.Module):
    """Compute attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V.

    Q (queries) represents the information each position is looking for.
    K (keys) represents what each position offers for matching against queries.
    V (values) contains the information combined according to the attention weights.

    Inputs have shape ``[..., query_length, d_k]``, ``[..., key_length, d_k]``,
    and ``[..., key_length, value_dim]``. The mask must be broadcastable to
    ``[..., query_length, key_length]``; True/non-zero entries indicate allowed
    query-key pairs.
    """

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if query.ndim < 2 or key.ndim < 2 or value.ndim < 2:
            raise ValueError("query, key, and value must have at least 2 dimensions")
        if query.size(-1) != key.size(-1):
            raise ValueError("query and key feature dimensions must match")
        if key.size(-2) != value.size(-2):
            raise ValueError("key and value sequence lengths must match")

        # QK^T gives one compatibility score for every query-key pair.
        scores = torch.matmul(query, key.transpose(-2, -1))

        # Scaling by sqrt(d_k) keeps dot products from growing too large.
        scores = scores / math.sqrt(query.size(-1))

        if mask is not None:
            # Broadcast the mask over attention heads/batches and exclude
            # forbidden positions before softmax so their probabilities are zero.
            mask = mask.to(device=scores.device, dtype=torch.bool)
            try:
                mask = torch.broadcast_to(mask, scores.shape)
            except RuntimeError as exc:
                raise ValueError(
                    f"mask with shape {tuple(mask.shape)} is not broadcastable "
                    f"to attention scores {tuple(scores.shape)}"
                ) from exc

            if not torch.all(mask.any(dim=-1)):
                raise ValueError("each query must have at least one valid key")
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

        # Normalize across keys so each query's attention weights sum to one.
        attention_weights = torch.softmax(scores, dim=-1)

        # Use the weights to form a weighted sum of value vectors.
        output = torch.matmul(attention_weights, value)
        return output, attention_weights


class MultiHeadAttention(nn.Module):
    """Project inputs into heads and apply scaled dot-product attention."""

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        if d_model <= 0 or num_heads <= 0:
            raise ValueError("d_model and num_heads must be positive")
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)
        self.attention = ScaledDotProductAttention()

    def _split_heads(self, projected: Tensor) -> Tensor:
        """Reshape [batch, length, d_model] to [batch, heads, length, d_k]."""
        batch_size, sequence_length, _ = projected.shape
        return (
            projected.view(
                batch_size,
                sequence_length,
                self.num_heads,
                self.d_k,
            )
            .transpose(1, 2)
        )

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Tensor | None = None,
        need_weights: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        """Apply self- or cross-attention to batch-first input tensors.

        Query has shape [batch, query_length, d_model]; key and value have
        shape [batch, key_length, d_model]. Masks may be [query_length,
        key_length], [batch, query_length, key_length], [batch, 1,
        query_length, key_length], or [batch, heads, query_length, key_length].
        True/non-zero mask entries indicate allowed positions.
        """
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            raise ValueError("query, key, and value must have shape [batch, sequence, d_model]")
        if query.size(0) != key.size(0) or key.size(0) != value.size(0):
            raise ValueError("query, key, and value must have the same batch size")
        if query.size(-1) != self.d_model or key.size(-1) != self.d_model:
            raise ValueError(f"query and key feature dimensions must be {self.d_model}")
        if value.size(-1) != self.d_model:
            raise ValueError(f"value feature dimension must be {self.d_model}")
        if key.size(1) != value.size(1):
            raise ValueError("key and value sequence lengths must match")

        # Learned projections let each head attend in its own representation space.
        projected_query = self._split_heads(self.W_Q(query))
        projected_key = self._split_heads(self.W_K(key))
        projected_value = self._split_heads(self.W_V(value))

        if mask is not None:
            if mask.ndim == 3:
                # Insert the head axis so a batch mask broadcasts across heads.
                mask = mask.unsqueeze(1)
            elif mask.ndim not in (2, 4):
                raise ValueError("mask must have 2, 3, or 4 dimensions")

        # Every head attends independently over its own projected Q, K, and V.
        attended, attention_weights = self.attention(
            projected_query,
            projected_key,
            projected_value,
            mask=mask,
        )

        # Join the heads back into d_model features and apply the output projection.
        concatenated = attended.transpose(1, 2).contiguous().view(
            query.size(0),
            query.size(1),
            self.d_model,
        )
        output = self.W_O(concatenated)
        return output, attention_weights if need_weights else None
