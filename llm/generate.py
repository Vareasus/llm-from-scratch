"""Autoregressive sampling: temperature, top-k and top-p, with or without a KV cache.

Without the cache every new token reruns the whole context, so the keys and
values of the prefix are recomputed at every step. That version stays as the
reference: with the cache, greedy decoding must give the same tokens.
"""

from pathlib import Path

import torch

from .config import ModelConfig
from .model import KVCache, Transformer


def sample_next(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None,
                generator: torch.Generator | None = None, top_p: float | None = None) -> torch.Tensor:
    """Pick one token per row from (B, V) logits.

    temperature 0 means greedy (argmax). Otherwise the logits are divided by
    the temperature, cut to the top_k largest and then to the top_p nucleus,
    and a token is drawn from the softmax of what is left.
    """
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be at least 1")
    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if temperature == 0:
        return logits.argmax(dim=-1)
    logits = logits.float() / temperature
    if top_k is not None and top_k < logits.size(-1):
        # Keep the k largest logits; everything below the k-th becomes -inf and gets probability 0.
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and top_p < 1:
        logits = top_p_filter(logits, top_p)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus filtering (Holtzman et al., 2020): keep the smallest set of most
    likely tokens whose probabilities sum to at least top_p; set the rest to -inf.

    Unlike top-k, the number of candidates adapts to the model's confidence:
    one or two tokens after "Once upon a", hundreds at the start of a sentence.
    """
    sorted_logits, order = torch.sort(logits, dim=-1, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    # Probability mass of all tokens strictly before each one. A token is
    # dropped once that mass already reaches top_p; the most likely token,
    # with 0 before it, always stays.
    mass_before = probs.cumsum(dim=-1) - probs
    sorted_logits = sorted_logits.masked_fill(mass_before >= top_p, float("-inf"))
    return torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)


@torch.no_grad()
def generate(model: Transformer, ids: list[int], max_new_tokens: int, temperature: float = 1.0,
             top_k: int | None = None, stop_id: int | None = None,
             generator: torch.Generator | None = None, top_p: float | None = None,
             use_cache: bool = True) -> list[int]:
    """Extend `ids` by up to `max_new_tokens` tokens; stop early after emitting `stop_id`.

    Returns only the new tokens (the stop token included, if it was produced).

    Once the context is longer than max_seq_len, the reference path keeps the
    last max_seq_len tokens and reruns them for every token. The cached path
    instead keeps the last max_seq_len // 2 tokens, refills the cache with
    them in one forward pass and continues. RoPE positions are absolute, so
    cached keys cannot simply be shifted left. The two paths agree as long as
    the context fits in max_seq_len.
    """
    model.eval()
    if use_cache:
        return _generate_cached(model, ids, max_new_tokens, temperature, top_k, stop_id, generator, top_p)
    device = next(model.parameters()).device
    ctx = torch.tensor([ids], dtype=torch.long, device=device)
    out: list[int] = []
    for _ in range(max_new_tokens):
        logits = model(ctx[:, -model.cfg.max_seq_len:])[:, -1, :]  # only the last position predicts the next token
        nxt = sample_next(logits, temperature, top_k, generator, top_p)
        out.append(int(nxt))
        if stop_id is not None and out[-1] == stop_id:
            break
        ctx = torch.cat([ctx, nxt.view(1, 1)], dim=1)
    return out


def _generate_cached(model, ids, max_new_tokens, temperature, top_k, stop_id, generator, top_p) -> list[int]:
    p = next(model.parameters())
    max_len = model.cfg.max_seq_len
    cache = KVCache(model.cfg, batch_size=1, device=p.device, dtype=p.dtype)

    def prefill(tokens: list[int]) -> torch.Tensor:
        cache.reset()
        return model(torch.tensor([tokens], dtype=torch.long, device=p.device), cache)[:, -1, :]

    logits = prefill(ids[-max_len:])  # the whole prompt in one forward pass
    out: list[int] = []
    for i in range(max_new_tokens):
        nxt = sample_next(logits, temperature, top_k, generator, top_p)
        out.append(int(nxt))
        if (stop_id is not None and out[-1] == stop_id) or i == max_new_tokens - 1:
            break
        if cache.pos == max_len:  # full: keep the newest half and refill
            logits = prefill((ids + out)[-(max_len // 2):])
        else:  # one new token: q, k, v for one position, attention over all cached ones
            logits = model(nxt.view(1, 1), cache)[:, -1, :]
    return out


def load_checkpoint(path: str | Path, device: str = "cpu") -> Transformer:
    """Build a Transformer from a training checkpoint (best.pt / last.pt)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = Transformer(ModelConfig(**ckpt["model_cfg"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model
