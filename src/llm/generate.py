"""
generate.py — autoregressive text generation.

Source: chapter 4, §4.7 (greedy generation) and chapter 5, §5.3
(temperature + top-k sampling for controllable randomness).
"""

import torch


def generate_text_simple(model, idx, max_new_tokens: int, context_size: int):
    """Greedy autoregressive generation: always append the argmax token.

    Source: chapter 4, §4.7. Deterministic and repetitive by construction —
    useful for verifying the model's plumbing works, but `generate` below
    is what's actually used once decoding strategies matter (chapter 5).
    """
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]
        probas = torch.softmax(logits, dim=-1)
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


def generate(
    model,
    idx,
    max_new_tokens: int,
    context_size: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    eos_id: int | None = None,
):
    """Generation with optional top-k filtering and temperature sampling.

    Source: chapter 5, §5.3.

    - `top_k`: before sampling, zero out everything except the k
      highest-scoring tokens, so the long tail of implausible continuations
      never gets chosen.
    - `temperature`: T<1 sharpens the distribution (more confident, more
      repetitive); T=1 leaves it unchanged; T>1 flattens it (more diverse,
      more error-prone). `temperature=0.0` falls back to greedy argmax.
    - `eos_id`: if the sampled token matches this ID, generation stops
      early (used to detect <|endoftext|> during instruction fine-tuning,
      chapter 7).
    """
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)[:, -1, :]

        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(
                logits < min_val,
                torch.tensor(float("-inf")).to(logits.device),
                logits,
            )

        if temperature > 0.0:
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        if eos_id is not None and idx_next.item() == eos_id:
            break

        idx = torch.cat((idx, idx_next), dim=1)
    return idx
