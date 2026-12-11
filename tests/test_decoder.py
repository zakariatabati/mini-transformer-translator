import pytest
import torch

from src.models.decoder import Decoder, DecoderLayer, create_causal_mask


def create_decoder(num_layers=2, max_sequence_length=32):
    return Decoder(
        vocab_size=120,
        d_model=16,
        num_heads=4,
        d_ff=32,
        num_layers=num_layers,
        max_sequence_length=max_sequence_length,
        dropout=0.0,
        padding_idx=0,
    )


def test_decoder_output_dimensions_and_attention_maps():
    decoder = create_decoder()
    targets = torch.tensor([[2, 5, 6, 3], [2, 7, 3, 0]])
    encoder_states = torch.randn(2, 6, 16)

    output, attention_maps = decoder(
        targets,
        encoder_states,
        tgt_padding_mask=targets.eq(0),
        return_attention=True,
    )

    assert output.shape == (2, 4, 16)
    assert len(attention_maps["self"]) == 2
    assert len(attention_maps["cross"]) == 2
    assert attention_maps["self"][0].shape == (2, 4, 4, 4)
    assert attention_maps["cross"][0].shape == (2, 4, 4, 6)
    assert torch.isfinite(output).all()


def test_causal_mask_blocks_future_target_positions():
    decoder = create_decoder(num_layers=1)
    targets = torch.tensor([[2, 5, 6, 3]])
    encoder_states = torch.randn(1, 3, 16)

    _, maps = decoder(targets, encoder_states, return_attention=True)
    weights = maps["self"][0]
    future_positions = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)

    assert torch.all(weights[..., future_positions] == 0)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(1, 4, 4))


def test_decoder_respects_target_and_source_padding_masks():
    decoder = create_decoder(num_layers=1)
    targets = torch.tensor([[2, 5, 0, 0]])
    encoder_states = torch.randn(1, 5, 16)
    source_padding_mask = torch.tensor([[False, False, False, True, True]])

    _, maps = decoder(
        targets,
        encoder_states,
        tgt_padding_mask=targets.eq(0),
        src_padding_mask=source_padding_mask,
        return_attention=True,
    )

    self_weights = maps["self"][0]
    cross_weights = maps["cross"][0]
    assert torch.all(self_weights[..., 2:] == 0)
    assert torch.all(cross_weights[..., 3:] == 0)
    assert torch.allclose(self_weights.sum(dim=-1), torch.ones(1, 4, 4))
    assert torch.allclose(cross_weights.sum(dim=-1), torch.ones(1, 4, 4))


def test_decoder_supports_different_target_and_source_lengths():
    decoder = create_decoder(num_layers=3, max_sequence_length=20)
    targets = torch.randint(1, 120, (2, 7))
    encoder_states = torch.randn(2, 11, 16)

    output = decoder(targets, encoder_states)

    assert len(decoder.layers) == 3
    assert output.shape == (2, 7, 16)


def test_decoder_layer_returns_both_attention_maps():
    layer = DecoderLayer(d_model=16, num_heads=4, d_ff=32, dropout=0.0)
    hidden_states = torch.randn(2, 3, 16)
    encoder_states = torch.randn(2, 5, 16)

    output, self_weights, cross_weights = layer(
        hidden_states,
        encoder_states,
        need_weights=True,
    )

    assert output.shape == (2, 3, 16)
    assert self_weights is not None and self_weights.shape == (2, 4, 3, 3)
    assert cross_weights is not None and cross_weights.shape == (2, 4, 3, 5)


@pytest.mark.parametrize("sequence_length", [1, 8, 32])
def test_decoder_supports_different_target_lengths(sequence_length):
    decoder = create_decoder(max_sequence_length=32)
    targets = torch.randint(1, 120, (1, sequence_length))
    encoder_states = torch.randn(1, 5, 16)

    output = decoder(targets, encoder_states)

    assert output.shape == (1, sequence_length, 16)
    assert torch.isfinite(output).all()


def test_create_causal_mask_only_allows_past_and_current_positions():
    mask = create_causal_mask(3, torch.device("cpu"))

    assert torch.equal(
        mask,
        torch.tensor(
            [[True, False, False], [True, True, False], [True, True, True]]
        ),
    )
