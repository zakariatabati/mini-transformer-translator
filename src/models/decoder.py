"""Decoder stack for the manually implemented Transformer."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from src.models.attention import MultiHeadAttention
from src.models.embeddings import TransformerEmbeddings


def create_causal_mask(sequence_length: int, device: torch.device) -> Tensor:
    """Return a boolean [target_length, target_length] mask allowing past/current keys."""
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    return torch.tril(
        torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=device)
    )


class DecoderLayer(nn.Module):
    """One masked self-attention, cross-attention, and feed-forward block."""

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
        self.self_attention_dropout = nn.Dropout(dropout)
        self.self_attention_norm = nn.LayerNorm(d_model)

        self.cross_attention = MultiHeadAttention(d_model, num_heads)
        self.cross_attention_dropout = nn.Dropout(dropout)
        self.cross_attention_norm = nn.LayerNorm(d_model)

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
        encoder_output: Tensor,
        tgt_mask: Tensor | None = None,
        src_mask: Tensor | None = None,
        need_weights: bool = False,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Transform target states using masked self-attention and source context.

        Both masks use True/non-zero entries for allowed query-key pairs and
        must be broadcastable to the attention score dimensions.
        """
        self_output, self_weights = self.self_attention(
            hidden_states,
            hidden_states,
            hidden_states,
            mask=tgt_mask,
            need_weights=need_weights,
        )
        hidden_states = self.self_attention_norm(
            hidden_states + self.self_attention_dropout(self_output)
        )

        cross_output, cross_weights = self.cross_attention(
            hidden_states,
            encoder_output,
            encoder_output,
            mask=src_mask,
            need_weights=need_weights,
        )
        hidden_states = self.cross_attention_norm(
            hidden_states + self.cross_attention_dropout(cross_output)
        )

        feed_forward_output = self.feed_forward(hidden_states)
        hidden_states = self.feed_forward_norm(
            hidden_states + self.feed_forward_dropout(feed_forward_output)
        )
        return hidden_states, self_weights, cross_weights


class Decoder(nn.Module):
    """Embed target IDs and process them using decoder layers and encoder states."""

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
                DecoderLayer(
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
        tgt: Tensor,
        encoder_output: Tensor,
        tgt_padding_mask: Tensor | None = None,
        src_padding_mask: Tensor | None = None,
        return_attention: bool = False,
        tgt_attention_mask: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, dict[str, list[Tensor]]]:
        """Return decoder states, optionally with self- and cross-attention maps.

        Padding masks have shape [batch, sequence] and use True to mark padding.
        The causal mask and target key-padding mask are combined for decoder
        self-attention. The source mask is applied to cross-attention keys.
        """
        if tgt.ndim != 2:
            raise ValueError("tgt must have shape [batch, target_length]")
        if encoder_output.ndim != 3:
            raise ValueError(
                "encoder_output must have shape [batch, source_length, d_model]"
            )
        if tgt.size(0) != encoder_output.size(0):
            raise ValueError("tgt and encoder_output must have the same batch size")

        batch_size, target_length = tgt.shape
        causal_mask = create_causal_mask(target_length, tgt.device)
        target_attention_mask = causal_mask[None, None, :, :]
        if tgt_attention_mask is not None:
            explicit_mask = tgt_attention_mask.to(device=tgt.device, dtype=torch.bool)
            if explicit_mask.ndim == 3:
                explicit_mask = explicit_mask.unsqueeze(1)
            elif explicit_mask.ndim not in (2, 4):
                raise ValueError("tgt_attention_mask must have 2, 3, or 4 dimensions")
            target_attention_mask = target_attention_mask & explicit_mask
        if tgt_padding_mask is not None:
            if tgt_padding_mask.shape != tgt.shape:
                raise ValueError("tgt_padding_mask must have the same shape as tgt")
            valid_target_keys = (~tgt_padding_mask.to(device=tgt.device, dtype=torch.bool))[
                :, None, None, :
            ]
            target_attention_mask = target_attention_mask & valid_target_keys

        source_attention_mask = None
        if src_padding_mask is not None:
            expected_shape = (batch_size, encoder_output.size(1))
            if tuple(src_padding_mask.shape) != expected_shape:
                raise ValueError(
                    f"src_padding_mask must have shape {expected_shape}"
                )
            valid_source_keys = (~src_padding_mask.to(device=tgt.device, dtype=torch.bool))
            source_attention_mask = valid_source_keys[:, None, None, :]

        hidden_states = self.embeddings(tgt)
        attention_maps = {"self": [], "cross": []}
        for layer in self.layers:
            hidden_states, self_weights, cross_weights = layer(
                hidden_states,
                encoder_output,
                tgt_mask=target_attention_mask,
                src_mask=source_attention_mask,
                need_weights=return_attention,
            )
            if return_attention:
                if self_weights is None or cross_weights is None:
                    raise RuntimeError("Attention weights were requested but not returned")
                attention_maps["self"].append(self_weights)
                attention_maps["cross"].append(cross_weights)

        if return_attention:
            return hidden_states, attention_maps
        return hidden_states
