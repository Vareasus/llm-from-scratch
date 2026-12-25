"""A Llama-style decoder-only Transformer, written from basic tensor ops.

Only nn.Linear, nn.Embedding and nn.Parameter are used as building blocks.
Attention, normalization, positional encoding and the feed-forward network
are implemented here explicitly.

Shape notation: B batch, T sequence length, D d_model, H query heads,
K key/value heads, d head dimension (d_k), F SwiGLU hidden size, V vocab.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm.config import ModelConfig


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


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """(B, K, T, d) -> (B, K * n_rep, T, d): each KV head serves n_rep consecutive query heads."""
    return x if n_rep == 1 else x.repeat_interleave(n_rep, dim=1)


class KVCache:
    """Keys and values of all past positions, for every layer, so that
    generating token t only computes q, k, v for token t itself.

    Without it, each new token reruns the whole prefix: the keys and values of
    positions 0..t-1 do not change when token t is appended (causal mask), so
    recomputing them is pure waste. With it, a forward pass over T new tokens
    writes their k, v at positions pos..pos+T-1 and attends over 0..pos+T-1.

    Buffers are allocated once at full size, (n_layers, B, K, max_len, d) for
    keys and the same for values. They hold the K key/value heads before
    repeat_kv, so GQA makes the cache H / K times smaller than multi-head
    attention would.
    """

    def __init__(self, cfg: ModelConfig, batch_size: int, max_len: int | None = None,
                 device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32):
        self.max_len = max_len or cfg.max_seq_len
        if self.max_len > cfg.max_seq_len:
            raise ValueError(f"max_len {self.max_len} exceeds max_seq_len {cfg.max_seq_len}")
        shape = (cfg.n_layers, batch_size, cfg.n_kv_heads, self.max_len, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.pos = 0  # number of positions filled

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Store k, v (B, K, T, d) for the next T positions; return keys and values of all positions so far."""
        end = self.pos + k.size(2)
        self.k[layer, :, :, self.pos:end] = k
        self.v[layer, :, :, self.pos:end] = v
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]

    def reset(self) -> None:
        self.pos = 0

    @property
    def nbytes(self) -> int:
        return self.k.nbytes + self.v.nbytes


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with grouped-query attention (GQA).

    H query heads share K key/value heads (H / K query heads per group).
    K = H is standard multi-head attention, K = 1 is multi-query attention.
    Fewer KV heads means smaller W_k / W_v and a K-times smaller KV cache,
    at little quality cost (Ainslie et al., 2023).

        Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + M) V

    M is the causal mask (-inf above the diagonal), so token t only attends
    to tokens 0..t. Dividing by sqrt(d_k) keeps the logits at unit variance
    when q and k have unit-variance entries; without it the softmax saturates
    as d_k grows and its gradients vanish.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)
        self.scale = 1 / math.sqrt(cfg.head_dim) if cfg.scale_attn else 1.0
        self.use_rope = cfg.use_rope
        self.keep_attn = False  # set True to store the attention probabilities (for plotting)
        self.attn: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                cache: KVCache | None = None, layer: int = 0) -> torch.Tensor:
        B, T, _ = x.shape
        H, K, d = self.n_heads, self.n_kv_heads, self.head_dim
        start = 0 if cache is None else cache.pos  # absolute position of x[:, 0]

        # Project and split into heads: (B, T, H*d) -> (B, H, T, d).
        q = self.wq(x).view(B, T, H, d).transpose(1, 2)
        k = self.wk(x).view(B, T, K, d).transpose(1, 2)
        v = self.wv(x).view(B, T, K, d).transpose(1, 2)

        # Position enters only through q and k, as a rotation; v is untouched.
        # Keys are cached after the rotation, so a cached key keeps the
        # position it was computed at.
        if self.use_rope:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            k, v = cache.update(layer, k, v)  # (B, K, S, d) with S = start + T
        S = k.size(2)
        k, v = repeat_kv(k, H // K), repeat_kv(v, H // K)

        scores = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, T, S)
        # Query i sits at absolute position start + i and may see keys 0..start + i.
        # A single query (T = 1, one decoding step) is the newest position and
        # sees every key, so it needs no mask.
        if T > 1:
            mask = torch.ones(T, S, dtype=torch.bool, device=x.device).triu(start + 1)
            scores = scores.masked_fill(mask, float("-inf"))
        probs = torch.softmax(scores.float(), dim=-1).type_as(q)
        if self.keep_attn:
            self.attn = probs.detach()

        out = probs @ v  # (B, H, T, S) @ (B, H, S, d) -> (B, H, T, d)
        out = out.transpose(1, 2).reshape(B, T, H * d)  # concatenate heads
        return self.wo(out)


class SwiGLU(nn.Module):
    """Gated feed-forward network (Shazeer, 2020).

        FFN(x) = W_down( silu(W_gate x) * (W_up x) )

    The gate decides, per hidden unit, how much of W_up x passes through.
    It has three matrices instead of two, so the hidden size is about 8/3 * D
    instead of 4 * D to keep the parameter count comparable to a GELU MLP.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w_down = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    """Pre-norm Transformer block.

        h = x + Attention(RMSNorm(x))
        y = h + FFN(RMSNorm(h))

    Normalizing the input of each sublayer (not its output, as in the
    original Transformer) leaves an un-normalized identity path from the
    embeddings to the last layer. Gradients flow through it directly, which
    is why deep pre-norm models train without learning-rate warmup tricks.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)
        self.use_residual = cfg.use_residual

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                cache: KVCache | None = None, layer: int = 0) -> torch.Tensor:
        if not self.use_residual:  # ablation: each sublayer's output replaces its input
            x = self.attn(self.attn_norm(x), cos, sin, cache, layer)
            return self.ffn(self.ffn_norm(x))
        x = x + self.attn(self.attn_norm(x), cos, sin, cache, layer)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class Transformer(nn.Module):
    """Token ids (B, T) -> next-token logits (B, T, V)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            # Weight tying (Press & Wolf, 2017): the output layer scores token v
            # by the dot product of the final hidden state with v's input
            # embedding. One V x D matrix serves both ends of the network.
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = rope_cache(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """GPT-2 style init: N(0, 0.02), with the two projections that write
        into the residual stream (W_o, W_down) scaled by 1/sqrt(2 * n_layers).
        Each block adds two such terms to the residual, so without the scaling
        the variance of the residual stream grows with depth at init.
        """
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)
        for block in self.blocks:
            std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
            nn.init.normal_(block.attn.wo.weight, mean=0.0, std=std)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=std)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())  # parameters() counts a tied weight once

    def forward(self, idx: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        """With a cache, idx holds the next T tokens after the cache.pos already
        stored, and the cache is advanced by T."""
        B, T = idx.shape
        start = 0 if cache is None else cache.pos
        limit = self.cfg.max_seq_len if cache is None else cache.max_len
        if start + T > limit:
            raise ValueError(f"sequence length {start + T} exceeds {limit}")
        cos, sin = self.rope_cos[start:start + T], self.rope_sin[start:start + T]
        x = self.tok_emb(idx)  # (B, T, D); no position embedding, RoPE handles position
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, cache, i)
        if cache is not None:
            cache.pos += T
        return self.lm_head(self.norm(x))  # (B, T, V)
