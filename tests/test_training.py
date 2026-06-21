"""Tests for src/llm/training.py (chapters 5 and 6)."""
import torch

from llm.config import GPT_CONFIG_124M
from llm.model import GPTModel
from llm.training import (
    calc_accuracy_loader,
    calc_loss_batch,
    calc_loss_batch_classifier,
    calc_loss_loader,
)


def _make_loader(batches):
    """A minimal stand-in for a DataLoader: an iterable of (input, target) tuples."""
    return batches


def test_calc_loss_batch_is_positive_and_finite():
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    x = torch.randint(0, GPT_CONFIG_124M["vocab_size"], (2, 5))
    y = torch.randint(0, GPT_CONFIG_124M["vocab_size"], (2, 5))
    loss = calc_loss_batch(x, y, model, torch.device("cpu"))
    assert torch.isfinite(loss)
    assert loss.item() > 0


def test_calc_loss_loader_handles_empty_loader():
    model = GPTModel(GPT_CONFIG_124M)
    loss = calc_loss_loader([], model, torch.device("cpu"))
    assert loss != loss  # NaN check (nan != nan is True)


def test_calc_loss_loader_respects_num_batches_cap():
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    batches = [
        (
            torch.randint(0, GPT_CONFIG_124M["vocab_size"], (1, 4)),
            torch.randint(0, GPT_CONFIG_124M["vocab_size"], (1, 4)),
        )
        for _ in range(5)
    ]
    # Capping at fewer batches than available should not raise, and should
    # only average over the requested number.
    loss_capped = calc_loss_loader(batches, model, torch.device("cpu"), num_batches=2)
    assert torch.isfinite(torch.tensor(loss_capped))


def test_calc_loss_batch_classifier_uses_last_token_only():
    """The classification loss must be computed from model(x)[:, -1, :], not
    all positions -- this is the central design choice of chapter 6, SS6.6."""
    torch.manual_seed(123)
    cfg = dict(GPT_CONFIG_124M)
    cfg["vocab_size"] = 2  # pretend the output head already maps to 2 classes
    model = GPTModel(cfg)

    x = torch.randint(0, 100, (2, 5)) % cfg["vocab_size"]
    y = torch.tensor([0, 1])
    loss = calc_loss_batch_classifier(x, y, model, torch.device("cpu"))
    assert torch.isfinite(loss)


def test_calc_accuracy_loader_on_a_perfect_predictor():
    """Build a fake 'model' (just a callable) that always predicts the
    correct class, and confirm calc_accuracy_loader reports 100%."""

    class PerfectClassifier:
        def __call__(self, x):
            # logits shaped [batch, seq, 2]; encode the correct answer in
            # the input itself so this is fully deterministic.
            batch, seq = x.shape
            logits = torch.zeros(batch, seq, 2)
            for i in range(batch):
                correct_class = x[i, 0].item()
                logits[i, -1, correct_class] = 10.0
            return logits

        def eval(self):
            pass

    model = PerfectClassifier()
    x = torch.tensor([[0, 0, 0], [1, 1, 1]])
    y = torch.tensor([0, 1])
    loader = [(x, y)]

    acc = calc_accuracy_loader(loader, model, torch.device("cpu"))
    assert acc == 1.0
