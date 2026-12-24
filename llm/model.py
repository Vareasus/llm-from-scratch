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
