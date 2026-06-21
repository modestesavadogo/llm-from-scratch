"""
training.py — loss functions, evaluation utilities, and training loops.

Source:
  - chapter 5 (§5.1, §5.2) — cross-entropy loss/perplexity, the pretraining
    loop (`train_model_simple`), and sample-generation-as-you-go.
  - chapter 6 (§6.6, §6.7) — classification accuracy/loss (last-token-only)
    and the classification training loop (`train_classifier_simple`).
  - chapter 7 reuses the chapter 5 loss/training functions unchanged for
    instruction fine-tuning (the differences are entirely in the data
    pipeline — see dataset.py — not in these functions).
"""

import matplotlib.pyplot as plt
import torch

from .generate import generate_text_simple
from .tokenizer_utils import text_to_token_ids, token_ids_to_text

# --------------------------------------------------------------------------
# Chapter 5 — pretraining loss + loop
# --------------------------------------------------------------------------


def calc_loss_batch(input_batch, target_batch, model, device):
    """Cross-entropy loss for one batch, flattened across batch and sequence.

    Source: chapter 5, §5.1. `cross_entropy` does softmax + log + gather +
    average in one numerically-stable call, given raw logits.
    """
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)
    return torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), target_batch.flatten()
    )


def calc_loss_loader(data_loader, model, device, num_batches: int | None = None):
    """Average cross-entropy loss over (up to) num_batches of a loader.

    Source: chapter 5, §5.1.
    """
    total_loss = 0.0
    if len(data_loader) == 0:
        return float("nan")
    num_batches = (
        len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    )
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        total_loss += calc_loss_batch(input_batch, target_batch, model, device).item()
    return total_loss / num_batches


def evaluate_model(model, train_loader, val_loader, device, eval_iter: int):
    """Train/val loss snapshot, with the model temporarily in eval mode.

    Source: chapter 5, §5.2 (reused unchanged in chapter 6, §6.7).
    """
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def generate_and_print_sample(model, tokenizer, device, start_context: str):
    """Generate and print a short greedy continuation, for eyeballing progress.

    Source: chapter 5, §5.2.
    """
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
            model, encoded, max_new_tokens=50, context_size=context_size
        )
    print(token_ids_to_text(token_ids, tokenizer).replace("\n", " "))
    model.train()


def train_model_simple(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_epochs: int,
    eval_freq: int,
    eval_iter: int,
    start_context: str,
    tokenizer,
):
    """The pretraining loop: AdamW + periodic eval + a sample generation per epoch.

    Source: chapter 5, §5.2. Tracks tokens seen (not steps) on the x-axis,
    which is the more meaningful unit when comparing runs with different
    batch sizes or sequence lengths.
    """
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(
                    f"Ep {epoch+1} (Step {global_step:06d}): "
                    f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}"
                )

        generate_and_print_sample(model, tokenizer, device, start_context)

    return train_losses, val_losses, track_tokens_seen


def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):
    """Loss-vs-epoch plot with a secondary tokens-seen x-axis.

    Source: chapter 5, §5.2 / Listing 5.6 region (used again, relabeled, by
    chapter 6's `plot_values` below).
    """
    fig, ax1 = plt.subplots(figsize=(5, 3))
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend()

    ax2 = ax1.twiny()
    ax2.plot(tokens_seen, train_losses, alpha=0)  # invisible, aligns ticks
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Chapter 6 — classification fine-tuning loss/accuracy + loop
# --------------------------------------------------------------------------


def calc_accuracy_loader(data_loader, model, device, num_batches: int | None = None):
    """Fraction of correct last-token class predictions over a loader.

    Source: chapter 6, Listing 6.8. Only the *last* token's logits are used
    (see §6.5 — under causal masking it's the only position that has
    attended to the whole input).
    """
    model.eval()
    correct_predictions, num_examples = 0, 0
    num_batches = (
        len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    )
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        input_batch = input_batch.to(device)
        target_batch = target_batch.to(device)
        with torch.no_grad():
            logits = model(input_batch)[:, -1, :]
        predicted_labels = torch.argmax(logits, dim=-1)
        num_examples += predicted_labels.shape[0]
        correct_predictions += (predicted_labels == target_batch).sum().item()
    return correct_predictions / num_examples


def calc_loss_batch_classifier(input_batch, target_batch, model, device):
    """Cross-entropy loss on the last token's logits only (classification head).

    Source: chapter 6, §6.6. Identical in spirit to `calc_loss_batch` above;
    the only change is `model(input_batch)[:, -1, :]` instead of all
    positions, since classification fine-tuning optimizes one decision per
    sequence, not one per token.
    """
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)[:, -1, :]
    return torch.nn.functional.cross_entropy(logits, target_batch)


def calc_loss_loader_classifier(data_loader, model, device, num_batches: int | None = None):
    """Average classification loss over (up to) num_batches of a loader.

    Source: chapter 6, Listing 6.9.
    """
    total_loss = 0.0
    if len(data_loader) == 0:
        return float("nan")
    num_batches = (
        len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    )
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        loss = calc_loss_batch_classifier(input_batch, target_batch, model, device)
        total_loss += loss.item()
    return total_loss / num_batches


def train_classifier_simple(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_epochs: int,
    eval_freq: int,
    eval_iter: int,
):
    """The classification fine-tuning loop.

    Source: chapter 6, Listing 6.10. Nearly identical to
    `train_model_simple`; the two differences are tracking *examples seen*
    (not tokens) and computing classification *accuracy* once per epoch
    instead of printing a sample generation.
    """
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch_classifier(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            examples_seen += input_batch.shape[0]
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model_classifier(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(
                    f"Ep {epoch+1} (Step {global_step:06d}): "
                    f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}"
                )

        train_accuracy = calc_accuracy_loader(
            train_loader, model, device, num_batches=eval_iter
        )
        val_accuracy = calc_accuracy_loader(
            val_loader, model, device, num_batches=eval_iter
        )
        print(
            f"Training accuracy: {train_accuracy*100:.2f}% | "
            f"Validation accuracy: {val_accuracy*100:.2f}%"
        )
        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)

    return train_losses, val_losses, train_accs, val_accs, examples_seen


def evaluate_model_classifier(model, train_loader, val_loader, device, eval_iter: int):
    """Train/val classification-loss snapshot. Source: chapter 6, §6.7."""
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader_classifier(
            train_loader, model, device, num_batches=eval_iter
        )
        val_loss = calc_loss_loader_classifier(
            val_loader, model, device, num_batches=eval_iter
        )
    model.train()
    return train_loss, val_loss


def plot_values(epochs_seen, examples_seen, train_values, val_values, label: str = "loss"):
    """Generic train/val curve plot (used for both loss and accuracy in ch. 6).

    Source: chapter 6, Listing 6.11.
    """
    fig, ax1 = plt.subplots(figsize=(5, 3))
    ax1.plot(epochs_seen, train_values, label=f"Training {label}")
    ax1.plot(epochs_seen, val_values, linestyle="-.", label=f"Validation {label}")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel(label.capitalize())
    ax1.legend()

    ax2 = ax1.twiny()
    ax2.plot(examples_seen, train_values, alpha=0)
    ax2.set_xlabel("Examples seen")

    fig.tight_layout()
    return fig


def classify_review(
    text: str, model, tokenizer, device, max_length: int | None = None,
    pad_token_id: int = 50256,
):
    """Classify a single text as 'spam' or 'not spam' using the fine-tuned model.

    Source: chapter 6, Listing 6.12.
    """
    model.eval()
    input_ids = tokenizer.encode(text)
    supported_context_length = model.pos_emb.weight.shape[1]
    input_ids = input_ids[: min(max_length, supported_context_length)]
    input_ids += [pad_token_id] * (max_length - len(input_ids))
    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)

    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]
    predicted_label = torch.argmax(logits, dim=-1).item()
    return "spam" if predicted_label == 1 else "not spam"
