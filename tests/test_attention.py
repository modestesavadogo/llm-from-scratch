"""Tests for src/llm/attention.py (chapter 3)."""
import torch

from llm.attention import CausalAttention, MultiHeadAttention, SelfAttention


def test_self_attention_output_shape():
    torch.manual_seed(123)
    x = torch.randn(6, 3)
    sa = SelfAttention(d_in=3, d_out=2)
    out = sa(x)
    assert out.shape == (6, 2)


def test_self_attention_matches_raw_parameter_equivalent():
    """SelfAttention (nn.Linear-based) must be mathematically identical to
    a raw nn.Parameter implementation with the same (transposed) weights —
    this is exactly Exercise 3.1 from the book."""
    torch.manual_seed(123)
    x = torch.randn(6, 3)
    sa = SelfAttention(d_in=3, d_out=2)

    class RawParamVersion(torch.nn.Module):
        def __init__(self, d_in, d_out):
            super().__init__()
            self.W_query = torch.nn.Parameter(torch.rand(d_in, d_out))
            self.W_key = torch.nn.Parameter(torch.rand(d_in, d_out))
            self.W_value = torch.nn.Parameter(torch.rand(d_in, d_out))

        def forward(self, x):
            q, k, v = x @ self.W_query, x @ self.W_key, x @ self.W_value
            scores = q @ k.T
            weights = torch.softmax(scores / k.shape[-1] ** 0.5, dim=-1)
            return weights @ v

    raw = RawParamVersion(3, 2)
    with torch.no_grad():
        raw.W_query.copy_(sa.W_query.weight.T)
        raw.W_key.copy_(sa.W_key.weight.T)
        raw.W_value.copy_(sa.W_value.weight.T)

    assert torch.allclose(sa(x), raw(x), atol=1e-6)


def test_causal_attention_masks_future_positions():
    """Verify the causal mask actually zeroes out attention to future tokens."""
    torch.manual_seed(123)
    batch = torch.randn(1, 4, 3)
    ca = CausalAttention(d_in=3, d_out=2, context_length=4, dropout=0.0)

    # Recompute attention weights manually to inspect them directly.
    queries = ca.W_query(batch)
    keys = ca.W_key(batch)
    attn_scores = queries @ keys.transpose(1, 2)
    mask = ca.mask.bool()[:4, :4]
    attn_scores.masked_fill_(mask, -torch.inf)
    attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)

    # Upper triangle (future positions) must carry exactly zero weight.
    upper_triangle = torch.triu(torch.ones(4, 4), diagonal=1).bool()
    assert torch.all(attn_weights[0][upper_triangle] == 0)

    # Each row must still sum to 1 (a valid probability distribution).
    assert torch.allclose(attn_weights[0].sum(dim=-1), torch.ones(4), atol=1e-5)


def test_causal_attention_batch_shape():
    torch.manual_seed(123)
    batch = torch.randn(2, 6, 3)
    ca = CausalAttention(d_in=3, d_out=2, context_length=6, dropout=0.0)
    out = ca(batch)
    assert out.shape == (2, 6, 2)


def test_multihead_attention_output_shape():
    torch.manual_seed(123)
    batch = torch.randn(2, 6, 4)
    mha = MultiHeadAttention(d_in=4, d_out=4, context_length=6, dropout=0.0, num_heads=2)
    out = mha(batch)
    assert out.shape == (2, 6, 4)


def test_multihead_attention_requires_divisible_dims():
    import pytest

    with pytest.raises(AssertionError):
        MultiHeadAttention(d_in=4, d_out=5, context_length=6, dropout=0.0, num_heads=2)


def test_multihead_attention_gpt2_small_dimensions():
    """Exercise 3.3: instantiate at GPT-2-small's actual scale."""
    mha = MultiHeadAttention(
        d_in=768, d_out=768, context_length=1024, dropout=0.0, num_heads=12
    )
    x = torch.randn(1, 10, 768)
    out = mha(x)
    assert out.shape == (1, 10, 768)
