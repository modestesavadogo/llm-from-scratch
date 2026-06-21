"""Tests for src/llm/model.py (chapter 4)."""
import torch

from llm.config import GPT_CONFIG_124M
from llm.model import FeedForward, GELU, GPTModel, LayerNorm, TransformerBlock


def test_layernorm_normalizes_mean_and_variance():
    torch.manual_seed(123)
    ln = LayerNorm(emb_dim=5)
    x = torch.randn(2, 5) * 10 + 100  # arbitrary scale/shift to normalize away
    out = ln(x)
    mean = out.mean(dim=-1)
    var = out.var(dim=-1, unbiased=False)
    assert torch.allclose(mean, torch.zeros(2), atol=1e-5)
    assert torch.allclose(var, torch.ones(2), atol=1e-4)


def test_gelu_is_smooth_and_bounded_below():
    gelu = GELU()
    x = torch.linspace(-5, 5, 100)
    out = gelu(x)
    # GELU should be approximately 0 for very negative inputs and ~x for
    # large positive inputs.
    assert out[0].item() < 0.01
    assert torch.allclose(out[-1], x[-1], atol=0.1)


def test_feedforward_preserves_shape():
    ffn = FeedForward(GPT_CONFIG_124M)
    x = torch.rand(2, 3, GPT_CONFIG_124M["emb_dim"])
    out = ffn(x)
    assert out.shape == x.shape


def test_transformer_block_preserves_shape():
    torch.manual_seed(123)
    block = TransformerBlock(GPT_CONFIG_124M)
    x = torch.rand(2, 4, GPT_CONFIG_124M["emb_dim"])
    out = block(x)
    assert out.shape == x.shape


def test_shortcut_connections_improve_gradient_flow():
    """Mirrors the book's own demonstration: without shortcuts, gradients in
    earlier layers of a deep stack should be much smaller than with them."""
    import torch.nn as nn

    class TinyNet(nn.Module):
        def __init__(self, use_shortcut):
            super().__init__()
            self.use_shortcut = use_shortcut
            sizes = [3, 3, 3, 3, 3, 1]
            self.layers = nn.ModuleList(
                [
                    nn.Sequential(nn.Linear(sizes[i], sizes[i + 1]), GELU())
                    for i in range(len(sizes) - 1)
                ]
            )

        def forward(self, x):
            for layer in self.layers:
                out = layer(x)
                x = x + out if (self.use_shortcut and x.shape == out.shape) else out
            return x

    def first_layer_grad(use_shortcut):
        torch.manual_seed(123)
        net = TinyNet(use_shortcut)
        x = torch.tensor([[1.0, 0.0, -1.0]])
        out = net(x)
        loss = nn.MSELoss()(out, torch.tensor([[0.0]]))
        loss.backward()
        return net.layers[0][0].weight.grad.abs().mean().item()

    grad_without = first_layer_grad(use_shortcut=False)
    grad_with = first_layer_grad(use_shortcut=True)
    assert grad_with > grad_without


def test_gptmodel_output_shape():
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    x = torch.randint(0, GPT_CONFIG_124M["vocab_size"], (2, 8))
    logits = model(x)
    assert logits.shape == (2, 8, GPT_CONFIG_124M["vocab_size"])


def test_gptmodel_param_count_matches_book():
    """The book reports 163,009,536 untied parameters for GPT_CONFIG_124M,
    and 124,412,160 once the output head's weights are tied to the token
    embedding (the official GPT-2 convention)."""
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    total = sum(p.numel() for p in model.parameters())
    assert total == 163_009_536

    tied_equivalent = total - sum(p.numel() for p in model.out_head.parameters())
    assert tied_equivalent == 124_412_160


def test_feedforward_has_roughly_2x_attention_params():
    """Exercise 4.1: the FeedForward module (with its 4x expansion) should
    hold roughly twice the parameters of MultiHeadAttention in the same block."""
    model = GPTModel(GPT_CONFIG_124M)
    block = model.trf_blocks[0]
    ff_params = sum(p.numel() for p in block.ff.parameters())
    att_params = sum(p.numel() for p in block.att.parameters())
    ratio = ff_params / att_params
    assert 1.9 < ratio < 2.1
