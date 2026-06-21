"""
training_advanced.py — warmup, cosine decay, and gradient clipping.

Source: appendix D. Three stability techniques bolted onto the chapter-5
pretraining loop, then combined into `train_model` (§D.4).
"""

import math

import torch

from .training import calc_loss_batch, evaluate_model, generate_and_print_sample


def find_highest_gradient(model):
    """Scan all .grad tensors and return the single largest gradient value.

    Source: appendix D, §D.3. A diagnostic used to show gradient clipping's
    effect concretely — call before and after `clip_grad_norm_` to see the
    magnitude actually drop.
    """
    max_grad = None
    for param in model.parameters():
        if param.grad is not None:
            grad_values = param.grad.data.flatten()
            max_grad_param = grad_values.max()
            if max_grad is None or max_grad_param > max_grad:
                max_grad = max_grad_param
    return max_grad


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    n_epochs: int,
    eval_freq: int,
    eval_iter: int,
    start_context: str,
    tokenizer,
    warmup_steps: int,
    initial_lr: float = 3e-05,
    min_lr: float = 1e-6,
):
    """`train_model_simple` (chapter 5) + linear warmup + cosine decay + grad clipping.

    Source: appendix D, §D.4 (Listing D.1, paraphrased). Differences from
    the chapter-5 version are annotated inline below; everything else
    (eval cadence, sample generation) is unchanged.

    - **Warmup** (§D.1): for the first `warmup_steps` steps, the learning
      rate increases linearly from `initial_lr` to the optimizer's
      configured peak LR. This avoids large, destabilizing weight updates
      right at the start of training, before the model has any sense of
      scale.
    - **Cosine decay** (§D.2): after warmup, the LR follows a half-cosine
      curve down to `min_lr`, decelerating updates as training
      progresses — this reduces the risk of overshooting a loss minimum
      late in training.
    - **Gradient clipping** (§D.3): once warmup ends, gradients are
      rescaled (via `clip_grad_norm_`, L2 norm, max_norm=1.0) so no single
      batch can push the weights too far in one step.
    """
    train_losses, val_losses, track_tokens_seen, track_lrs = [], [], [], []
    tokens_seen, global_step = 0, -1
    peak_lr = optimizer.param_groups[0]["lr"]
    total_training_steps = len(train_loader) * n_epochs
    lr_increment = (peak_lr - initial_lr) / warmup_steps

    for epoch in range(n_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            global_step += 1

            # --- learning-rate schedule: linear warmup, then cosine decay ---
            if global_step < warmup_steps:
                lr = initial_lr + global_step * lr_increment
            else:
                progress = (global_step - warmup_steps) / (
                    total_training_steps - warmup_steps
                )
                lr = min_lr + (peak_lr - min_lr) * 0.5 * (
                    1 + math.cos(math.pi * progress)
                )
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            track_lrs.append(lr)

            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()

            # --- gradient clipping, only after warmup ---
            if global_step > warmup_steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            tokens_seen += input_batch.numel()

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(
                    f"Ep {epoch+1} (Iter {global_step:06d}): "
                    f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}"
                )

        generate_and_print_sample(model, tokenizer, device, start_context)

    return train_losses, val_losses, track_tokens_seen, track_lrs
