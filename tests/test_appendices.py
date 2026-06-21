"""Tests for src/llm/training_advanced.py (appendix D) and src/llm/lora.py (appendix E)."""
import math

import torch
import torch.nn as nn

from llm.config import GPT_CONFIG_124M
from llm.lora import LinearWithLoRA, LoRALayer, replace_linear_with_lora
from llm.model import GPTModel
from llm.training_advanced import find_highest_gradient

# --------------------------------------------------------------------------
# Appendix D
# --------------------------------------------------------------------------


def test_find_highest_gradient_returns_the_actual_max():
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    x = torch.randint(0, GPT_CONFIG_124M["vocab_size"], (1, 4))
    y = torch.randint(0, GPT_CONFIG_124M["vocab_size"], (1, 4))
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), y.flatten()
    )
    loss.backward()

    reported_max = find_highest_gradient(model)
    actual_max = max(
        p.grad.data.flatten().max().item()
        for p in model.parameters()
        if p.grad is not None
    )
    assert math.isclose(reported_max.item(), actual_max, rel_tol=1e-6)


def test_gradient_clipping_reduces_max_gradient():
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    x = torch.randint(0, GPT_CONFIG_124M["vocab_size"], (1, 4))
    y = torch.randint(0, GPT_CONFIG_124M["vocab_size"], (1, 4))
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())
    loss.backward()

    before = find_highest_gradient(model).item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    after = find_highest_gradient(model).item()

    assert after <= before


# --------------------------------------------------------------------------
# Appendix E
# --------------------------------------------------------------------------


def test_lora_layer_starts_at_zero_output():
    """B is initialized to all zeros, so A @ B (and hence the layer's
    forward output) must be exactly zero at initialization."""
    torch.manual_seed(123)
    lora = LoRALayer(in_dim=8, out_dim=4, rank=2, alpha=4)
    x = torch.randn(3, 8)
    out = lora(x)
    assert torch.allclose(out, torch.zeros_like(out))


def test_linear_with_lora_matches_plain_linear_at_init():
    torch.manual_seed(123)
    linear = nn.Linear(8, 4)
    wrapped = LinearWithLoRA(linear, rank=2, alpha=4)
    x = torch.randn(3, 8)
    assert torch.allclose(linear(x), wrapped(x), atol=1e-6)


def test_linear_with_lora_diverges_once_B_is_trained():
    """After B moves away from zero, the wrapped layer's output should
    differ from the plain linear layer's -- confirming the adapter actually
    has an effect once trained."""
    torch.manual_seed(123)
    linear = nn.Linear(8, 4)
    wrapped = LinearWithLoRA(linear, rank=2, alpha=4)
    x = torch.randn(3, 8)

    with torch.no_grad():
        wrapped.lora.B += 0.5  # simulate a training step having moved B

    assert not torch.allclose(linear(x), wrapped(x), atol=1e-6)


def test_replace_linear_with_lora_preserves_model_output_at_init():
    """The central LoRA guarantee: wrapping every Linear layer in a full
    GPTModel must not change its output at all, immediately after wrapping
    (since every new B matrix starts at zero). Dropout is disabled here
    (drop_rate=0.0) since dropout alone would make two forward passes
    differ for reasons unrelated to LoRA."""
    torch.manual_seed(123)
    cfg = dict(GPT_CONFIG_124M)
    cfg.update({"emb_dim": 32, "n_heads": 2, "n_layers": 2, "context_length": 16,
                "vocab_size": 100, "drop_rate": 0.0})
    model = GPTModel(cfg)
    model.eval()

    x = torch.randint(0, 100, (1, 5))
    with torch.no_grad():
        out_before = model(x)

    for p in model.parameters():
        p.requires_grad = False
    replace_linear_with_lora(model, rank=4, alpha=4)
    model.eval()

    with torch.no_grad():
        out_after = model(x)

    assert torch.allclose(out_before, out_after, atol=1e-6)


def test_replace_linear_with_lora_reduces_trainable_params_after_freeze():
    torch.manual_seed(123)
    cfg = dict(GPT_CONFIG_124M)
    cfg.update({"emb_dim": 32, "n_heads": 2, "n_layers": 2, "context_length": 16,
                "vocab_size": 100})
    model = GPTModel(cfg)

    for p in model.parameters():
        p.requires_grad = False
    trainable_before = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    replace_linear_with_lora(model, rank=4, alpha=4)
    trainable_after = sum(p.numel() for p in model.parameters() if p.requires_grad)

    assert trainable_before == 0
    assert trainable_after > 0
    assert trainable_after < total_params  # LoRA params are a small fraction of the total
