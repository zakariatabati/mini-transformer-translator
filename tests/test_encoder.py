import pytest
import torch

from src.models.encoder import Encoder, EncoderLayer


def create_encoder(num_layers=2, max_sequence_length=32):
    return Encoder(
        vocab_size=100,
        d_model=16,
        num_heads=4,
        d_ff=32,
        num_layers=num_layers,
        max_sequence_length=max_sequence_length,
        dropout=0.0,
        padding_idx=0,
    )


def test_encoder_returns_expected_dimensions():
    encoder = create_encoder()
    source_ids = torch.tensor([[2, 5, 6, 3], [2, 7, 3, 0]])
    padding_mask = source_ids.eq(0)

    output = encoder(source_ids, src_padding_mask=padding_mask)

    assert output.shape == (2, 4, 16)
    assert torch.isfinite(output).all()


def test_encoder_applies_multiple_layers_and_collects_attention():
    encoder = create_encoder(num_layers=3)
    source_ids = torch.tensor([[2, 5, 6, 3]])

    output, attention_maps = encoder(source_ids, return_attention=True)

    assert len(encoder.layers) == 3
    assert output.shape == (1, 4, 16)
    assert len(attention_maps) == 3
    assert all(weights.shape == (1, 4, 4, 4) for weights in attention_maps)


def test_encoder_masks_padding_keys_for_every_layer():
    encoder = create_encoder(num_layers=2)
    source_ids = torch.tensor([[2, 5, 0, 0]])
    padding_mask = source_ids.eq(0)

    _, attention_maps = encoder(
        source_ids,
        src_padding_mask=padding_mask,
        return_attention=True,
    )

    for weights in attention_maps:
        assert torch.all(weights[..., 2:] == 0)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(1, 4, 4))


@pytest.mark.parametrize("sequence_length", [1, 7, 32])
def test_encoder_supports_different_source_lengths(sequence_length):
    encoder = create_encoder(max_sequence_length=32)
    source_ids = torch.randint(1, 100, (2, sequence_length))

    output = encoder(source_ids)

    assert output.shape == (2, sequence_length, 16)
    assert torch.isfinite(output).all()


def test_encoder_layer_output_shape():
    layer = EncoderLayer(d_model=16, num_heads=4, d_ff=32, dropout=0.0)
    hidden_states = torch.randn(2, 5, 16)

    output, weights = layer(hidden_states, need_weights=True)

    assert output.shape == hidden_states.shape
    assert weights is not None
    assert weights.shape == (2, 4, 5, 5)
