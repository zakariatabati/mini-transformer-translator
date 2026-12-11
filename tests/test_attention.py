import pytest
import torch

from src.models.attention import MultiHeadAttention, ScaledDotProductAttention


def test_scaled_attention_output_and_weights_shapes():
    attention = ScaledDotProductAttention()
    query = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    key = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
    value = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])

    output, weights = attention(query, key, value)

    assert output.shape == (1, 2, 2)
    assert weights.shape == (1, 2, 3)
    assert torch.isfinite(output).all()
    assert torch.isfinite(weights).all()


def test_attention_weights_sum_to_one_and_match_manual_computation():
    attention = ScaledDotProductAttention()
    query = torch.tensor([[[1.0, 0.0]]])
    key = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    value = torch.tensor([[[2.0], [4.0]]])

    output, weights = attention(query, key, value)

    expected = torch.softmax(torch.tensor([1.0, 0.0]) / (2.0**0.5), dim=0)
    assert torch.allclose(weights[0, 0], expected)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(1, 1))
    assert torch.allclose(output[0, 0, 0], (expected * torch.tensor([2.0, 4.0])).sum())


def test_attention_mask_gives_zero_probability_to_forbidden_keys():
    attention = ScaledDotProductAttention()
    query = torch.tensor([[[1.0, 0.0]]])
    key = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
    value = torch.tensor([[[2.0], [100.0], [4.0]]])
    mask = torch.tensor([[[True, False, True]]])

    output, weights = attention(query, key, value, mask)

    assert weights[0, 0, 1].item() == 0.0
    assert torch.allclose(weights.sum(dim=-1), torch.ones(1, 1))
    assert output.item() < 100.0


def test_attention_rejects_query_with_no_valid_keys():
    attention = ScaledDotProductAttention()
    query = torch.ones(1, 1, 2)
    key = torch.ones(1, 2, 2)
    value = torch.ones(1, 2, 3)
    mask = torch.zeros(1, 1, 2, dtype=torch.bool)

    with pytest.raises(ValueError, match="at least one valid key"):
        attention(query, key, value, mask)


def test_multi_head_attention_splits_heads_and_returns_expected_shape():
    attention = MultiHeadAttention(d_model=16, num_heads=4)
    inputs = torch.randn(2, 5, 16)

    output, weights = attention(inputs, inputs, inputs, need_weights=True)

    assert attention.d_k == 4
    assert attention._split_heads(torch.randn(2, 5, 16)).shape == (2, 4, 5, 4)
    assert output.shape == (2, 5, 16)
    assert weights is not None
    assert weights.shape == (2, 4, 5, 5)


def test_multi_head_self_attention_can_omit_weights():
    attention = MultiHeadAttention(d_model=128, num_heads=4)
    inputs = torch.randn(3, 7, 128)

    output, weights = attention(inputs, inputs, inputs)

    assert output.shape == (3, 7, 128)
    assert weights is None


def test_multi_head_cross_attention_supports_different_sequence_lengths():
    attention = MultiHeadAttention(d_model=32, num_heads=4)
    query = torch.randn(2, 3, 32)
    key_value = torch.randn(2, 6, 32)

    output, weights = attention(query, key_value, key_value, need_weights=True)

    assert output.shape == (2, 3, 32)
    assert weights is not None
    assert weights.shape == (2, 4, 3, 6)


def test_multi_head_attention_respects_batch_padding_mask():
    attention = MultiHeadAttention(d_model=16, num_heads=4)
    query = torch.randn(2, 3, 16)
    key_value = torch.randn(2, 4, 16)
    mask = torch.tensor(
        [
            [[True, True, False, False]] * 3,
            [[True, True, True, False]] * 3,
        ]
    )

    output, weights = attention(
        query,
        key_value,
        key_value,
        mask=mask,
        need_weights=True,
    )

    assert output.shape == (2, 3, 16)
    assert weights is not None
    assert torch.all(weights[0, :, :, 2:] == 0)
    assert torch.all(weights[1, :, :, 3:] == 0)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 4, 3))


def test_multi_head_attention_requires_divisible_model_dimension():
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadAttention(d_model=10, num_heads=4)
