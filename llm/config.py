"""Model hyperparameters."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6  # query heads
    n_kv_heads: int = 2  # key/value heads (grouped-query attention)
    ffn_hidden: int = 1024  # SwiGLU hidden size
    max_seq_len: int = 512
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    # Ablation switches for step 7. The defaults are the real architecture;
    # turning one off removes that component and nothing else.
    scale_attn: bool = True  # divide q.k by sqrt(d_k)
    use_rope: bool = True  # rotate q and k by position; off = no position information at all
    use_residual: bool = True  # x + sublayer(x); off = sublayer(x)

    def __post_init__(self):
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be a multiple of n_kv_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def param_count(self) -> dict[str, int]:
        """Parameter count derived by hand from the architecture (no biases)."""
        d, h, k, dk, f, v = self.d_model, self.n_heads, self.n_kv_heads, self.head_dim, self.ffn_hidden, self.vocab_size
        attn = d * h * dk + 2 * d * k * dk + h * dk * d  # W_q, W_k + W_v, W_o
        ffn = 3 * d * f  # W_gate, W_up, W_down
        norms = 2 * d  # attention and FFN RMSNorm gains
        block = attn + ffn + norms
        embed = v * d
        head = 0 if self.tie_embeddings else v * d
        total = self.n_layers * block + embed + head + d  # + final RMSNorm
        return {"attention": attn, "ffn": ffn, "block": block, "embedding": embed, "lm_head": head, "total": total}
