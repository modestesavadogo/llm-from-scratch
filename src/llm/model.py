"""
model.py — the full GPT architecture.

Source: chapter 4. Assembles LayerNorm (§4.2), GELU + FeedForward (§4.3),
the residual/shortcut pattern (§4.4), the TransformerBlock (§4.5), and
finally GPTModel (§4.6) — embeddings in, logits out.
"""

import torch
import torch.nn as nn

from .attention import MultiHeadAttention


class LayerNorm(nn.Module):
    """Normalizes each token's hidden vector to mean 0, variance 1.

    Source: chapter 4, §4.2. Rescaling happens across the feature
    dimension, followed by a learned `scale` and `shift` so the network can
    undo the normalization if that helps. `unbiased=False` matches GPT-2's
    convention (divide variance by n, not n-1); `eps` avoids division by
    zero. GPT applies this *before* each sub-layer (pre-norm), which trains
    more stably than the original post-norm transformer.
    """

    def __init__(self, emb_dim: int):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    """Gaussian Error Linear Unit (tanh approximation).

    Source: chapter 4, §4.3. A smooth alternative to ReLU: instead of
    hard-zeroing negative inputs, GELU scales them by a smooth gate, which
    empirically trains transformers better.
    """

    def forward(self, x):
        return 0.5 * x * (
            1.0
            + torch.tanh(
                torch.sqrt(torch.tensor(2.0 / torch.pi))
                * (x + 0.044715 * torch.pow(x, 3))
            )
        )


class FeedForward(nn.Module):
    """Per-token nonlinear processing: emb_dim -> 4*emb_dim -> emb_dim.

    Source: chapter 4, §4.3. Where attention mixes information *across*
    tokens, this mixes *within* each token's own representation, adding
    nonlinear capacity. The 4x expansion in the middle is GPT-2's choice.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    """One GPT block: pre-norm -> attention -> shortcut, pre-norm -> FFN -> shortcut.

    Source: chapter 4, §4.5. The shortcut (residual) connections (§4.4) give
    gradients a direct path back through the network, which is what makes
    stacking this block 12x (for GPT-2 small) trainable at all — without
    them, gradients vanish in a network this deep. Input and output shapes
    are identical ([b, tokens, emb_dim]), which is exactly what permits the
    stacking.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x


class GPTModel(nn.Module):
    """The complete GPT: embeddings -> n_layers transformer blocks -> output head.

    Source: chapter 4, §4.6. `out_head` projects each token's final hidden
    vector to `vocab_size` logits — one score per possible next token. GPT-2
    ties this layer's weights to the input token embedding; this
    implementation keeps them separate for clarity (see chapter 5, §5.5 for
    the weight-tying note when loading official GPT-2 checkpoints).
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        return self.out_head(x)  # logits: [batch, seq_len, vocab_size]
