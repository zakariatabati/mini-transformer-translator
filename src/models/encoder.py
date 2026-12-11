"""Encoder stack for the manually implemented Transformer."""

from __future__ import annotations

from torch import Tensor, nn

from src.models.attention import MultiHeadAttention
from src.models.embeddings import TransformerEmbeddings


class EncoderLayer(nn.Module):
    """One self-attention and feed-forward block with residual normalization."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_ff <= 0:
            raise ValueError("d_ff must be positive")

        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(d_model)

        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.feed_forward_dropout = nn.Dropout(dropout)
        self.feed_forward_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        hidden_states: Tensor,
        src_mask: Tensor | None = None,
        need_weights: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        """Apply self-attention then feed-forward transformations.

        ``src_mask`` uses True/non-zero entries for valid query-key pairs and
        is broadcastable to [batch, heads, sequence, sequence].
        """
        attention_output, attention_weights = self.self_attention(
            hidden_states,
            hidden_states,
            hidden_states,
            mask=src_mask,
            need_weights=need_weights,
        )
        hidden_states = self.attention_norm(
            hidden_states + self.attention_dropout(attention_output)
        )

        feed_forward_output = self.feed_forward(hidden_states)
        hidden_states = self.feed_forward_norm(
            hidden_states + self.feed_forward_dropout(feed_forward_output)
        )
        return hidden_states, attention_weights


class Encoder(nn.Module):
    """Embed source token IDs and process them through encoder layers."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int,
        max_sequence_length: int,
        dropout: float = 0.1,
        padding_idx: int | None = None,
    ) -> None:
        super().__init__()
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")

        self.embeddings = TransformerEmbeddings(
            vocab_size=vocab_size,
            d_model=d_model,
            max_sequence_length=max_sequence_length,
            dropout=dropout,
            padding_idx=padding_idx,
        )
        self.layers = nn.ModuleList(
            [
                EncoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        src: Tensor,
        src_padding_mask: Tensor | None = None,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        """Return encoder states, optionally with per-layer attention weights.

        ``src_padding_mask`` has shape [batch, source_length] and follows the
        common convention that True marks padding. Padded source keys are
        excluded from attention; valid tokens are marked False.
        """
        if src.ndim != 2:
            raise ValueError("src must have shape [batch, source_length]")

        attention_mask = None
        if src_padding_mask is not None:
            if src_padding_mask.shape != src.shape:
                raise ValueError("src_padding_mask must have the same shape as src")
            attention_mask = (~src_padding_mask.to(dtype=bool))[:, None, None, :]

        hidden_states = self.embeddings(src)
        attention_weights: list[Tensor] = []
        for layer in self.layers:
            hidden_states, layer_weights = layer(
                hidden_states,
                src_mask=attention_mask,
                need_weights=return_attention,
            )
            if return_attention:
                if layer_weights is None:
                    raise RuntimeError("Attention weights were requested but not returned")
                attention_weights.append(layer_weights)

        if return_attention:
            return hidden_states, attention_weights
        return hidden_states
