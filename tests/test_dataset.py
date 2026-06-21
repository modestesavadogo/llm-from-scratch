"""Tests for src/llm/dataset.py (chapter 2 SS2.6, chapter 7 SS7.2-7.3)."""
import torch

from llm.dataset import custom_collate_fn, format_input
from llm.tokenizer_utils import SimpleTokenizerV2


def test_simple_tokenizer_v2_unknown_word_fallback():
    vocab = {"Hello": 0, "world": 1, ",": 2, ".": 3, "<|unk|>": 4, "<|endoftext|>": 5}
    tok = SimpleTokenizerV2(vocab)
    ids = tok.encode("Hello, unknownword world.")
    assert ids == [0, 2, 4, 1, 3]
    assert tok.decode(ids) == "Hello, <|unk|> world."


def test_format_input_includes_input_section_when_present():
    entry = {"instruction": "Do X.", "input": "some context", "output": "Done."}
    result = format_input(entry)
    assert "### Instruction:\nDo X." in result
    assert "### Input:\nsome context" in result


def test_format_input_omits_input_section_when_empty():
    entry = {"instruction": "Do X.", "input": "", "output": "Done."}
    result = format_input(entry)
    assert "### Input:" not in result
    assert "### Instruction:\nDo X." in result


def test_custom_collate_fn_pads_to_batch_max_length():
    batch = ([0, 1, 2, 3, 4], [5, 6], [7, 8, 9])
    inputs, targets = custom_collate_fn(batch)
    # longest item has 5 tokens -> +1 pad token appended before truncation -> 5 cols after slicing
    assert inputs.shape == (3, 5)
    assert targets.shape == (3, 5)


def test_custom_collate_fn_shifts_targets_by_one():
    batch = ([0, 1, 2, 3, 4],)
    inputs, targets = custom_collate_fn(batch)
    # targets should equal inputs shifted left by one, with one new token appended
    assert torch.equal(inputs[0][1:], targets[0][:-1])


def test_custom_collate_fn_masks_all_but_first_padding_token():
    """This is the exact example from the book's Listing 7.5: only the first
    padding token (50256) in each target row should survive; the rest become
    -100 so cross_entropy ignores them."""
    batch = ([0, 1, 2, 3, 4], [5, 6], [7, 8, 9])
    inputs, targets = custom_collate_fn(batch, pad_token_id=50256, ignore_index=-100)

    expected_inputs = torch.tensor(
        [[0, 1, 2, 3, 4], [5, 6, 50256, 50256, 50256], [7, 8, 9, 50256, 50256]]
    )
    expected_targets = torch.tensor(
        [[1, 2, 3, 4, 50256], [6, 50256, -100, -100, -100], [8, 9, 50256, -100, -100]]
    )
    assert torch.equal(inputs, expected_inputs)
    assert torch.equal(targets, expected_targets)


def test_custom_collate_fn_ignore_index_truly_ignored_by_cross_entropy():
    """Directly verifies the book's worked example: a target of -100
    contributes exactly zero to the cross-entropy loss."""
    logits_two_tokens = torch.tensor([[-1.0, 1.0], [-0.5, 1.5]])
    targets_two_tokens = torch.tensor([0, 1])
    loss_two = torch.nn.functional.cross_entropy(logits_two_tokens, targets_two_tokens)

    logits_three_tokens = torch.tensor([[-1.0, 1.0], [-0.5, 1.5], [-0.5, 1.5]])
    targets_three_masked = torch.tensor([0, 1, -100])
    loss_three_masked = torch.nn.functional.cross_entropy(
        logits_three_tokens, targets_three_masked
    )

    assert torch.allclose(loss_two, loss_three_masked)


def test_custom_collate_fn_respects_allowed_max_length():
    batch = ([0, 1, 2, 3, 4, 5, 6, 7],)
    inputs, targets = custom_collate_fn(batch, allowed_max_length=3)
    assert inputs.shape[1] == 3
    assert targets.shape[1] == 3
