"""A Llama-style decoder-only Transformer, written from basic tensor ops.

Only nn.Linear, nn.Embedding and nn.Parameter are used as building blocks.
Attention, normalization, positional encoding and the feed-forward network
are implemented here explicitly.

Shape notation: B batch, T sequence length, D d_model, H query heads,
K key/value heads, d head dimension (d_k), F SwiGLU hidden size, V vocab.
"""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root-mean-square layer norm (Zhang & Sennrich, 2019).

        y = x / sqrt(mean(x^2) + eps) * g

    Unlike LayerNorm there is no mean subtraction and no bias: it only fixes
    the scale of each token vector. The statistic is computed in float32 so
    it stays accurate under bf16/fp16 mixed precision.
    """

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x32.type_as(x) * self.weight


def rope_cache(head_dim: int, max_seq_len: int, theta: float = 10_000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos/sin tables for rotary position embeddings (Su et al., 2021).

    Dimension pair i rotates with frequency w_i = theta^(-2i/d), so position m
    turns it by the angle m * w_i. Low i rotate fast (fine position), high i
    rotate slowly (coarse position). Returns two (max_seq_len, d) tensors.
    """
    inv_freq = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)  # (d/2,)
    angles = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv_freq)  # (T, d/2)
    angles = torch.cat([angles, angles], dim=-1)  # (T, d): same angle for dims i and i + d/2
    return angles.cos(), angles.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """(x1, x2) -> (-x2, x1), where x1 / x2 are the first / second half of the last dim."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate each (x_i, x_{i+d/2}) pair of x (..., T, d) by its position's angle.

    This is the "half-split" layout used by Hugging Face Llama checkpoints
    (rather than rotating adjacent pairs (x_0, x_1), (x_2, x_3), ...), so
    pretrained weights can be loaded without permuting W_q and W_k.
    cos / sin are the rows for the positions of x, shape (T, d).
    """
    return (x.float() * cos + rotate_half(x.float()) * sin).type_as(x)
