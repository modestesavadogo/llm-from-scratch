"""Tests for src/llm/generate.py (chapter 4 SS4.7, chapter 5 SS5.3)."""
import torch

from llm.config import GPT_CONFIG_124M
from llm.generate import generate, generate_text_simple
from llm.model import GPTModel


def test_generate_text_simple_appends_correct_number_of_tokens():
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    idx = torch.randint(0, GPT_CONFIG_124M["vocab_size"], (1, 5))
    out = generate_text_simple(
        model, idx, max_new_tokens=4, context_size=GPT_CONFIG_124M["context_length"]
    )
    assert out.shape == (1, 9)
    assert torch.equal(out[:, :5], idx)  # original tokens are preserved


def test_generate_text_simple_is_deterministic():
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    model.eval()
    idx = torch.randint(0, GPT_CONFIG_124M["vocab_size"], (1, 5))

    out1 = generate_text_simple(model, idx.clone(), 4, GPT_CONFIG_124M["context_length"])
    out2 = generate_text_simple(model, idx.clone(), 4, GPT_CONFIG_124M["context_length"])
    assert torch.equal(out1, out2)


def test_generate_with_temperature_zero_matches_greedy():
    """Exercise 5.3: generate(temperature=0.0) should exactly reproduce
    generate_text_simple's greedy argmax behavior."""
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    model.eval()
    idx = torch.randint(0, GPT_CONFIG_124M["vocab_size"], (1, 5))

    out_greedy = generate_text_simple(
        model, idx.clone(), max_new_tokens=4, context_size=GPT_CONFIG_124M["context_length"]
    )
    out_generate = generate(
        model, idx.clone(), max_new_tokens=4,
        context_size=GPT_CONFIG_124M["context_length"], temperature=0.0,
    )
    assert torch.equal(out_greedy, out_generate)


def test_generate_respects_eos_id():
    """If the very first sampled token equals eos_id, generation should
    stop immediately and not append it."""
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    model.eval()
    idx = torch.randint(0, GPT_CONFIG_124M["vocab_size"], (1, 3))

    # Use greedy decoding and find out what the first predicted token is,
    # then use that exact ID as eos_id to force an immediate stop.
    with torch.no_grad():
        logits = model(idx)[:, -1, :]
    first_token = torch.argmax(logits, dim=-1).item()

    out = generate(
        model, idx.clone(), max_new_tokens=10,
        context_size=GPT_CONFIG_124M["context_length"],
        temperature=0.0, eos_id=first_token,
    )
    assert out.shape == idx.shape  # nothing appended -- stopped immediately


def test_generate_top_k_restricts_candidate_set():
    """With top_k=1, sampling should degenerate to greedy argmax regardless
    of temperature, since only one candidate token survives the filter."""
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    model.eval()
    idx = torch.randint(0, GPT_CONFIG_124M["vocab_size"], (1, 5))

    out_greedy = generate_text_simple(
        model, idx.clone(), max_new_tokens=4, context_size=GPT_CONFIG_124M["context_length"]
    )
    out_topk1 = generate(
        model, idx.clone(), max_new_tokens=4,
        context_size=GPT_CONFIG_124M["context_length"], temperature=1.0, top_k=1,
    )
    assert torch.equal(out_greedy, out_topk1)
