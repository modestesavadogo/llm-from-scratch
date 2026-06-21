"""
tokenizer_utils.py — tokenization helpers.

Source: chapter 2 (the toy regex tokenizer, sections 2.2-2.4) and chapter 5
(text <-> token-id tensor helpers used throughout training/generation, §5.1).

The real tokenizer used everywhere from chapter 2 onward is GPT-2's BPE,
accessed directly via `tiktoken.get_encoding("gpt2")` — there's no wrapper
class for it since tiktoken's interface is already exactly what's needed.
SimpleTokenizerV2 below is kept only as the pedagogical "why BPE is better"
reference point from chapter 2.
"""

import re

import torch


class SimpleTokenizerV2:
    """A from-scratch whitespace/punctuation tokenizer with <|unk|> fallback.

    This is the toy tokenizer built in chapter 2 (§2.2-2.4) before BPE is
    introduced. It exists to make the *limitations* of a fixed, closed
    vocabulary concrete (every unseen word collapses to <|unk|>, destroying
    information) — motivating byte pair encoding in §2.5. It is not used
    anywhere past chapter 2; GPT-2's BPE tokenizer (via tiktoken) replaces
    it for all real work.
    """

    def __init__(self, vocab: dict):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text: str) -> list:
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed = [t.strip() for t in preprocessed if t.strip()]
        preprocessed = [
            t if t in self.str_to_int else "<|unk|>" for t in preprocessed
        ]
        return [self.str_to_int[t] for t in preprocessed]

    def decode(self, ids: list) -> str:
        text = " ".join(self.int_to_str[i] for i in ids)
        # remove the space the join inserted before punctuation
        text = re.sub(r'\s+([,.:;?_!"()\'])', r'\1', text)
        return text


def text_to_token_ids(text: str, tokenizer) -> torch.Tensor:
    """Encode a string into a [1, seq_len] token-ID tensor (adds batch dim).

    Source: chapter 5, §5.1.
    """
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(encoded).unsqueeze(0)


def token_ids_to_text(token_ids: torch.Tensor, tokenizer) -> str:
    """Decode a [1, seq_len] (or [seq_len]) token-ID tensor back to a string.

    Source: chapter 5, §5.1.
    """
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())
