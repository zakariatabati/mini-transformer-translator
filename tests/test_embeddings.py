import math

import torch

from src.models.embeddings import (
    PositionalEncoding,
    TokenEmbedding,
    TransformerEmbeddings,
)


def test_token_embedding_output_dimensions_and_scaling():
    embedding = TokenEmbedding(vocab_size=100, d_model=32)
    token_ids = torch.tensor([[1, 2, 3], [4, 5, 6]])

    output = embedding(token_ids)

    assert output.shape == (2, 3, 32)
    assert torch.isfinite(output).all()

    token_id = 1
    expected = embedding.embedding.weight[token_id] * math.sqrt(32)
    assert torch.allclose(output[0, 0], expected)


def test_positional_encoding_shape_and_formula():
    encoding = PositionalEncoding(d_model=8, max_sequence_length=20)

    embeddings = torch.zeros(2, 5, 8)
    output = encoding(embeddings)

    assert output.shape == (2, 5, 8)
    assert torch.isfinite(output).all()
    assert torch.allclose(output[:, 0, 0], torch.zeros(2))
    assert torch.allclose(output[:, 0, 1], torch.ones(2))


def test_positional_encoding_supports_different_sequence_lengths():
    encoding = PositionalEncoding(d_model=16, max_sequence_length=64)

    short_output = encoding(torch.zeros(3, 4, 16))
    long_output = encoding(torch.zeros(1, 32, 16))

    assert short_output.shape == (3, 4, 16)
    assert long_output.shape == (1, 32, 16)
    assert torch.isfinite(short_output).all()
    assert torch.isfinite(long_output).all()
    assert torch.allclose(short_output[:, :4, :], long_output[:, :4, :].expand(3, -1, -1))


def test_transformer_embeddings_combines_components_without_nan():
    embeddings = TransformerEmbeddings(
        vocab_size=200,
        d_model=128,
        max_sequence_length=64,
        dropout=0.1,
    )
    embeddings.eval()
    token_ids = torch.randint(0, 200, (4, 12))

    output = embeddings(token_ids)

    assert output.shape == (4, 12, 128)
    assert torch.isfinite(output).all()
