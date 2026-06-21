"""
config.py — model configuration dictionaries.

Source: chapter 4 (the base 124M config) and chapter 5, section 5.5
(the four official GPT-2 size variants OpenAI released).
"""

GPT_CONFIG_124M = {
    "vocab_size": 50257,     # BPE vocabulary size (ch. 2)
    "context_length": 1024,  # max sequence length the model can attend over
    "emb_dim": 768,          # embedding / hidden dimension
    "n_heads": 12,           # attention heads per transformer block (ch. 3)
    "n_layers": 12,          # number of transformer blocks (ch. 4)
    "drop_rate": 0.1,        # dropout probability
    "qkv_bias": False,       # no bias on the q/k/v projections
}

# The four official GPT-2 sizes (ch. 5, §5.5). Same architecture, different
# scale. Merge one of these into a BASE_CONFIG dict to switch model size:
#   BASE_CONFIG = {"vocab_size": 50257, "context_length": 1024,
#                  "drop_rate": 0.0, "qkv_bias": True}
#   BASE_CONFIG.update(MODEL_CONFIGS["gpt2-medium (355M)"])
MODEL_CONFIGS = {
    "gpt2-small (124M)":  {"emb_dim": 768,  "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)":  {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)":    {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}
