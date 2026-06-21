"""
lora.py — parameter-efficient fine-tuning with Low-Rank Adaptation (LoRA).

Source: appendix E. LoRA approximates a weight update DeltaW with a
product of two much smaller matrices A and B (rank r), and adds that
product's output to the original (frozen) layer's output, instead of
updating the original weights directly.
"""

import math

import torch
import torch.nn as nn


class LoRALayer(nn.Module):
    """The A/B low-rank pair: output = alpha * (x @ A @ B).

    Source: appendix E, §E.4, Listing E.5. `A` is Kaiming-initialized (the
    same scheme PyTorch's own `nn.Linear` uses); `B` is initialized to all
    zeros, so at the start of training `A @ B` is exactly the zero matrix —
    meaning a freshly-wrapped layer's output is *unchanged* until training
    actually moves `B` away from zero. `rank` sets the inner dimension of
    A and B (and therefore how many trainable parameters LoRA introduces);
    `alpha` scales the adapter's contribution to the final output. A common
    default is rank=alpha=16, with alpha conventionally chosen as half,
    equal to, or double the rank.
    """

    def __init__(self, in_dim: int, out_dim: int, rank: int, alpha: float):
        super().__init__()
        self.A = nn.Parameter(torch.empty(in_dim, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(rank, out_dim))
        self.alpha = alpha

    def forward(self, x):
        return self.alpha * (x @ self.A @ self.B)


class LinearWithLoRA(nn.Module):
    """Wraps an existing nn.Linear with a parallel LoRA adapter.

    Source: appendix E, §E.4, Listing E.6. output = linear(x) + lora(x).
    The original `linear` layer is left untouched (and, in practice, frozen
    via `requires_grad = False` before wrapping) — only the much smaller
    `lora` parameters are trained.
    """

    def __init__(self, linear: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(linear.in_features, linear.out_features, rank, alpha)

    def forward(self, x):
        return self.linear(x) + self.lora(x)


def replace_linear_with_lora(model: nn.Module, rank: int, alpha: float) -> None:
    """Recursively swap every nn.Linear in `model` for a LinearWithLoRA.

    Source: appendix E, §E.4. Walks the module tree depth-first
    (`named_children`), wrapping `nn.Linear` instances in place and
    recursing into everything else (transformer blocks, attention modules,
    feed-forward modules, the output head) — so a single call upgrades the
    entire GPTModel for parameter-efficient fine-tuning.

    Typical usage (chapter 6's classification setup, with LoRA instead of
    selective unfreezing):

        for param in model.parameters():
            param.requires_grad = False        # freeze everything first
        replace_linear_with_lora(model, rank=16, alpha=16)
        # only the new LoRA A/B matrices are now trainable
    """
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            setattr(model, name, LinearWithLoRA(module, rank, alpha))
        else:
            replace_linear_with_lora(module, rank, alpha)
