"""Token and sinusoidal positional embeddings for the Transformer."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class TokenEmbedding(nn.Module):
    """Convert token IDs to scaled learned vectors of dimension d_model."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        padding_idx: int | None = None,
    ) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if d_model <= 0:
            raise ValueError("d_model must be positive")

        self.d_model = d_model
        self.embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=padding_idx,
        )

    def forward(self, token_ids: Tensor) -> Tensor:
        if token_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("token_ids must contain integer indices")
        return self.embedding(token_ids) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """Add sinusoidal position information to a token-embedding sequence."""

    def __init__(self, d_model: int, max_sequence_length: int = 5000) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError("d_model must be positive")
        if max_sequence_length <= 0:
            raise ValueError("max_sequence_length must be positive")

        self.d_model = d_model
        self.max_sequence_length = max_sequence_length

        position = torch.arange(max_sequence_length, dtype=torch.float32).unsqueeze(1)
        dimension = torch.arange(d_model, dtype=torch.float32).unsqueeze(0)
        angle_rates = torch.pow(
            10000.0,
            -torch.floor(dimension / 2.0) * 2.0 / d_model,
        )
        angles = position * angle_rates

        positional_encoding = torch.zeros(
            1,
            max_sequence_length,
            d_model,
            dtype=torch.float32,
        )
        positional_encoding[..., 0::2] = torch.sin(angles[..., 0::2])
        positional_encoding[..., 1::2] = torch.cos(angles[..., 1::2])

        self.register_buffer("positional_encoding", positional_encoding)

    def forward(self, embeddings: Tensor) -> Tensor:
        if embeddings.ndim != 3:
            raise ValueError("embeddings must have shape [batch, sequence, d_model]")

        sequence_length = embeddings.size(1)
        if embeddings.size(2) != self.d_model:
            raise ValueError(
                f"embedding dimension must be {self.d_model}, "
                f"received {embeddings.size(2)}"
            )
        if sequence_length > self.max_sequence_length:
            raise ValueError(
                f"sequence length {sequence_length} exceeds maximum "
                f"{self.max_sequence_length}"
            )

        return embeddings + self.positional_encoding[:, :sequence_length, :]


class TransformerEmbeddings(nn.Module):
    """Combine scaled token embeddings, positional encoding, and dropout."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_sequence_length: int,
        dropout: float = 0.1,
        padding_idx: int | None = None,
    ) -> None:
        super().__init__()
        self.token_embedding = TokenEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            padding_idx=padding_idx,
        )
        self.positional_encoding = PositionalEncoding(
            d_model=d_model,
            max_sequence_length=max_sequence_length,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, token_ids: Tensor) -> Tensor:
        embeddings = self.token_embedding(token_ids)
        embeddings = self.positional_encoding(embeddings)
        return self.dropout(embeddings)
