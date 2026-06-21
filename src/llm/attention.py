"""
attention.py — self-attention, causal attention, and multi-head attention.

Source: chapter 3. Built in four deliberate stages, each fixing a
limitation of the last (§3.3-3.6); this module keeps the two that survive
into later chapters: `SelfAttention` (the trainable-weights version,
§3.4) and `MultiHeadAttention` (the efficient weight-split version used
inside every transformer block from chapter 4 onward, §3.6). The
intermediate `CausalAttention` (single-head, §3.5) is kept too since it's
the clearest place to see *why* the causal mask exists, isolated from the
multi-head bookkeeping.
"""

import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    """Scaled dot-product self-attention with trainable Wq, Wk, Wv.

    Source: chapter 3, §3.4. For each token, the query asks "what am I
    looking for?", the key answers "what do I offer?", and the value is
    "what do I actually pass on if attended to". Scores are divided by
    sqrt(d_k) before the softmax — without this, large embedding
    dimensions push the softmax into saturated regions where gradients
    vanish.
    """

    def __init__(self, d_in: int, d_out: int, qkv_bias: bool = False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.T
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        return attn_weights @ values


class CausalAttention(nn.Module):
    """Self-attention with a causal mask and attention dropout, batch-aware.

    Source: chapter 3, §3.5. The causal mask sets future-position scores to
    -inf *before* the softmax, so a token can never attend to positions
    after itself — essential for a model that will later generate text
    autoregressively, one token at a time, without "cheating" by seeing
    the answer it's supposed to predict.
    """

    def __init__(
        self, d_in: int, d_out: int, context_length: int, dropout: float,
        qkv_bias: bool = False,
    ):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2)
        attn_scores.masked_fill_(
            self.mask.bool()[:num_tokens, :num_tokens], -torch.inf
        )
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)
        return attn_weights @ values


class MultiHeadAttention(nn.Module):
    """Efficient multi-head causal attention via weight splitting.

    Source: chapter 3, §3.6 (the second, efficient implementation — the
    naive version stacks separate single-head modules in a loop; this one
    instead projects to the full `d_out` once and *reshapes* it into
    `num_heads` heads of `head_dim = d_out // num_heads`, doing the same
    math with far less Python-level overhead). This is the version used
    inside `TransformerBlock` from chapter 4 onward.
    """

    def __init__(
        self, d_in: int, d_out: int, context_length: int, dropout: float,
        num_heads: int, qkv_bias: bool = False,
    ):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # combines heads after concat
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # split the d_out dimension into (num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)

        # -> [b, num_heads, num_tokens, head_dim] so each head attends independently
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = (attn_weights @ values).transpose(1, 2)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context_vec)
