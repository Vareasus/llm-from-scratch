import pytest
import torch

from llm.config import ModelConfig
from llm.generate import generate
from llm.model import KVCache, Transformer


def tiny_model(max_seq_len=32, n_kv_heads=2):
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=n_kv_heads,
                      ffn_hidden=64, max_seq_len=max_seq_len)
    return Transformer(cfg).eval()


@pytest.mark.parametrize("chunks", [[20], [1] * 20, [5] + [1] * 15, [7, 6, 4, 3]])
@pytest.mark.parametrize("n_kv_heads", [1, 2, 4])
def test_cached_forward_matches_full_forward(chunks, n_kv_heads):
    model = tiny_model(n_kv_heads=n_kv_heads)
    idx = torch.randint(0, 64, (2, sum(chunks)))
    with torch.no_grad():
        full = model(idx)
        cache = KVCache(model.cfg, batch_size=2)
        parts, start = [], 0
        for n in chunks:
            parts.append(model(idx[:, start:start + n], cache))
            start += n
    assert cache.pos == sum(chunks)
    torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=1e-5, rtol=1e-5)


def test_cache_shape_and_size():
    model = tiny_model(n_kv_heads=2)
    cache = KVCache(model.cfg, batch_size=3)
    cfg = model.cfg
    assert cache.k.shape == (cfg.n_layers, 3, cfg.n_kv_heads, cfg.max_seq_len, cfg.head_dim)
    # keys + values, float32: 2 * layers * batch * kv_heads * positions * head_dim * 4 bytes
    assert cache.nbytes == 2 * 2 * 3 * 2 * 32 * 8 * 4


def test_cache_overflow_and_oversized_cache_are_rejected():
    model = tiny_model(max_seq_len=8)
    cache = KVCache(model.cfg, batch_size=1, max_len=6)
    with torch.no_grad():
        model(torch.zeros(1, 4, dtype=torch.long), cache)
        with pytest.raises(ValueError):
            model(torch.zeros(1, 3, dtype=torch.long), cache)
    with pytest.raises(ValueError):
        KVCache(model.cfg, batch_size=1, max_len=9)


def test_reset_starts_over():
    model = tiny_model()
    idx = torch.randint(0, 64, (1, 10))
    cache = KVCache(model.cfg, batch_size=1)
    with torch.no_grad():
        first = model(idx, cache)
        cache.reset()
        again = model(idx, cache)
    assert torch.equal(first, again)


def test_cached_greedy_generation_matches_reference():
    model = tiny_model(max_seq_len=32)
    prompt = [3, 1, 4, 1, 5]
    ref = generate(model, prompt, 27, temperature=0, use_cache=False)  # fills the context exactly
    assert generate(model, prompt, 27, temperature=0, use_cache=True) == ref


def test_cached_sampling_matches_reference_with_the_same_seed():
    model = tiny_model(max_seq_len=32)
    kw = dict(temperature=0.9, top_k=20, top_p=0.95)
    ref = generate(model, [1, 2], 25, generator=torch.Generator().manual_seed(3), use_cache=False, **kw)
    out = generate(model, [1, 2], 25, generator=torch.Generator().manual_seed(3), use_cache=True, **kw)
    assert out == ref


def test_cached_generation_past_the_context_window():
    model = tiny_model(max_seq_len=16)
    prompt = [1, 2, 3, 4]
    out = generate(model, prompt, 40, temperature=0)
    ref = generate(model, prompt, 40, temperature=0, use_cache=False)
    assert len(out) == 40
    assert out[:12] == ref[:12]  # identical while prompt + output fits in 16 tokens


def test_cached_generation_with_a_prompt_longer_than_the_context():
    model = tiny_model(max_seq_len=16)
    prompt = list(range(20))
    out = generate(model, prompt, 5, temperature=0)
    assert out == generate(model, prompt[-16:], 5, temperature=0)


def test_stop_token_and_zero_tokens():
    model = tiny_model()
    first = generate(model, [1, 2], 1, temperature=0)[0]
    assert generate(model, [1, 2], 10, temperature=0, stop_id=first) == [first]
    assert generate(model, [1, 2], 0, temperature=0) == []
