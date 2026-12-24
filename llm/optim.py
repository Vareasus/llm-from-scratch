"""Optimizer setup and learning-rate schedule."""

import math

import torch
import torch.nn as nn


def lr_at(step: int, max_lr: float, warmup_steps: int, total_steps: int, min_lr: float = 0.0) -> float:
    """Linear warmup to max_lr, then cosine decay to min_lr at total_steps.

    Warmup: at step 0 the Adam second-moment estimates are still empty, so its
    per-parameter step sizes are unreliable; ramping the LR up from ~0 avoids
    a large, badly-scaled first update. Step s of warmup uses (s + 1) / warmup
    so the very first update is not exactly zero.

    Cosine: decays smoothly and spends the last part of training at a low LR,
    where the loss settles into the basin it found. Past total_steps the LR
    stays at min_lr.
    """
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Split parameters into decayed (matrices) and non-decayed (vectors).

    Weight decay pulls weights toward zero. That is a useful regularizer for
    the matrices that mix features (linear layers, embeddings), but not for
    the RMSNorm gains: decaying them toward 0 would just shrink every
    activation. Rule: decay tensors with dim >= 2, never 1-D ones.
    A tied embedding is one tensor, so model.parameters() yields it once.
    """
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.dim() >= 2 else no_decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def make_optimizer(
    model: nn.Module, lr: float, weight_decay: float = 0.1, betas: tuple[float, float] = (0.9, 0.95)
) -> torch.optim.AdamW:
    """AdamW (Loshchilov & Hutter, 2019): Adam with weight decay applied
    directly to the weights instead of added to the gradient, so the decay is
    not rescaled by Adam's per-parameter step size. beta2 = 0.95 (instead of
    the default 0.999) makes the second-moment estimate react faster, which
    is the usual choice for Transformer pretraining (GPT-3, Llama).
    """
    fused = all(p.is_cuda for p in model.parameters())
    return torch.optim.AdamW(param_groups(model, weight_decay), lr=lr, betas=betas, fused=fused or None)
