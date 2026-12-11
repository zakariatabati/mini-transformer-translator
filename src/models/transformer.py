"""Complete encoder-decoder Transformer for English-to-Spanish translation."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from src.models.decoder import Decoder
from src.models.encoder import Encoder


class Transformer(nn.Module):
    """Combine source encoder, target decoder, and Spanish vocabulary projection."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 128,
        num_heads: int = 4,
        d_ff: int = 512,
        encoder_layers: int = 2,
        decoder_layers: int = 2,
        max_sequence_length: int = 64,
        dropout: float = 0.1,
        src_pad_id: int | None = None,
        tgt_pad_id: int | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.src_pad_id = src_pad_id
        self.tgt_pad_id = tgt_pad_id

        self.encoder = Encoder(
            vocab_size=src_vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_layers=encoder_layers,
            max_sequence_length=max_sequence_length,
            dropout=dropout,
            padding_idx=src_pad_id,
        )
        self.decoder = Decoder(
            vocab_size=tgt_vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_layers=decoder_layers,
            max_sequence_length=max_sequence_length,
            dropout=dropout,
            padding_idx=tgt_pad_id,
        )
        self.output_projection = nn.Linear(d_model, tgt_vocab_size)
        self.apply(self._initialize_parameters)

    def _initialize_parameters(self, module: nn.Module) -> None:
        """Initialize learnable parameters with Transformer-friendly scales."""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.d_model**-0.5)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        src: Tensor,
        tgt: Tensor,
        src_mask: Tensor | None = None,
        tgt_mask: Tensor | None = None,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, list[Tensor]]]:
        """Return Spanish vocabulary logits for each target position.

        ``src_mask`` is a source padding mask [batch, source_length], where True
        marks padding. ``tgt_mask`` is an optional allowed-position mask for
        target attention, shaped [target, target], [batch, target, target], or
        [batch, 1, target, target]; True means a position is allowed. Causality
        and target padding are enforced in addition to this mask.
        """
        if src.ndim != 2 or tgt.ndim != 2:
            raise ValueError("src and tgt must have shape [batch, sequence_length]")
        if src.size(0) != tgt.size(0):
            raise ValueError("src and tgt must have the same batch size")

        source_padding_mask = src_mask
        if source_padding_mask is None and self.src_pad_id is not None:
            source_padding_mask = src.eq(self.src_pad_id)
        target_padding_mask = (
            tgt.eq(self.tgt_pad_id) if self.tgt_pad_id is not None else None
        )

        if source_padding_mask is not None:
            if source_padding_mask.shape != src.shape:
                raise ValueError("src_mask must have the same shape as src")
            source_padding_mask = source_padding_mask.to(dtype=torch.bool)

        encoder_result = self.encoder(
            src,
            src_padding_mask=source_padding_mask,
            return_attention=return_attention,
        )
        if return_attention:
            encoder_output, encoder_attention = encoder_result
        else:
            encoder_output = encoder_result

        decoder_result = self.decoder(
            tgt,
            encoder_output,
            tgt_padding_mask=target_padding_mask,
            src_padding_mask=source_padding_mask,
            return_attention=return_attention,
            tgt_attention_mask=tgt_mask,
        )
        if return_attention:
            decoder_output, decoder_attention = decoder_result
        else:
            decoder_output = decoder_result

        logits = self.output_projection(decoder_output)
        if return_attention:
            return logits, {
                "encoder": encoder_attention,
                "decoder_self": decoder_attention["self"],
                "decoder_cross": decoder_attention["cross"],
            }
        return logits
