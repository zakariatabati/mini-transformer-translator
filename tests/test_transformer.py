import pytest
import torch

from src.models.transformer import Transformer


def create_transformer():
    return Transformer(
        src_vocab_size=101,
        tgt_vocab_size=137,
        d_model=16,
        num_heads=4,
        d_ff=32,
        encoder_layers=2,
        decoder_layers=3,
        max_sequence_length=20,
        dropout=0.0,
        src_pad_id=0,
        tgt_pad_id=0,
    )


def test_transformer_forward_has_separate_target_vocabulary_logits():
    model = create_transformer()
    source = torch.tensor([[2, 5, 6, 3, 0], [2, 8, 3, 0, 0]])
    target = torch.tensor([[2, 9, 10, 3], [2, 11, 3, 0]])

    logits = model(source, target)

    assert logits.shape == (2, 4, 137)
    assert torch.isfinite(logits).all()


def test_transformer_returns_all_attention_maps():
    model = create_transformer()
    source = torch.randint(1, 101, (2, 6))
    target = torch.randint(1, 137, (2, 4))

    logits, attention = model(source, target, return_attention=True)

    assert logits.shape == (2, 4, 137)
    assert len(attention["encoder"]) == 2
    assert len(attention["decoder_self"]) == 3
    assert len(attention["decoder_cross"]) == 3
    assert attention["decoder_cross"][0].shape == (2, 4, 4, 6)


def test_transformer_combines_explicit_target_mask_with_causality():
    model = create_transformer()
    source = torch.randint(1, 101, (1, 5))
    target = torch.randint(1, 137, (1, 4))
    # Allow all positions explicitly; the decoder still applies causal masking.
    target_mask = torch.ones(4, 4, dtype=torch.bool)

    _, attention = model(
        source,
        target,
        tgt_mask=target_mask,
        return_attention=True,
    )
    weights = attention["decoder_self"][0]
    future = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)

    assert torch.all(weights[..., future] == 0)


def test_transformer_initializes_padding_embedding_to_zero():
    model = create_transformer()

    assert torch.count_nonzero(model.encoder.embeddings.token_embedding.embedding.weight[0]) == 0
    assert torch.count_nonzero(model.decoder.embeddings.token_embedding.embedding.weight[0]) == 0


def test_transformer_rejects_mismatched_batch_sizes():
    model = create_transformer()

    with pytest.raises(ValueError, match="same batch size"):
        model(torch.ones(2, 4, dtype=torch.long), torch.ones(1, 3, dtype=torch.long))
