"""Autoregressive sampling, the simple way: rerun the whole context for every token.

This is O(T^2) work per generated sequence because the keys and values of the
prefix are recomputed at every step. Step 6 replaces it with a KV cache; this
version stays as the reference that the cached one must reproduce.
"""

from pathlib import Path

import torch

from .config import ModelConfig
from .model import Transformer


def sample_next(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None,
                generator: torch.Generator | None = None) -> torch.Tensor:
    """Pick one token per row from (B, V) logits. temperature 0 means greedy (argmax)."""
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be at least 1")
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if temperature == 0:
        return logits.argmax(dim=-1)
    logits = logits.float() / temperature
    if top_k is not None and top_k < logits.size(-1):
        # Keep the k largest logits; everything below the k-th becomes -inf and gets probability 0.
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


@torch.no_grad()
def generate(model: Transformer, ids: list[int], max_new_tokens: int, temperature: float = 1.0,
             top_k: int | None = None, stop_id: int | None = None,
             generator: torch.Generator | None = None) -> list[int]:
    """Extend `ids` by up to `max_new_tokens` tokens; stop early after emitting `stop_id`.

    Returns only the new tokens (the stop token included, if it was produced).
    The context is cropped to the last max_seq_len tokens once it gets longer.
    """
    model.eval()
    device = next(model.parameters()).device
    ctx = torch.tensor([ids], dtype=torch.long, device=device)
    out: list[int] = []
    for _ in range(max_new_tokens):
        logits = model(ctx[:, -model.cfg.max_seq_len:])[:, -1, :]  # only the last position predicts the next token
        nxt = sample_next(logits, temperature, top_k, generator)
        out.append(int(nxt))
        if stop_id is not None and out[-1] == stop_id:
            break
        ctx = torch.cat([ctx, nxt.view(1, 1)], dim=1)
    return out


def load_checkpoint(path: str | Path, device: str = "cpu") -> Transformer:
    """Build a Transformer from a training checkpoint (best.pt / last.pt)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = Transformer(ModelConfig(**ckpt["model_cfg"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model
