import pytest
import torch

from llm.config import ModelConfig
from llm.generate import generate, load_checkpoint, sample_next
from llm.model import Transformer


def tiny_model(max_seq_len=16):
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                      ffn_hidden=64, max_seq_len=max_seq_len)
    return Transformer(cfg)


def test_temperature_zero_is_argmax():
    logits = torch.randn(3, 50)
    assert torch.equal(sample_next(logits, temperature=0), logits.argmax(-1))


def test_top_k_1_is_argmax():
    logits = torch.randn(4, 50)
    g = torch.Generator().manual_seed(0)
    assert torch.equal(sample_next(logits, temperature=1.0, top_k=1, generator=g), logits.argmax(-1))


def test_top_k_never_samples_outside_the_k_largest():
    logits = torch.randn(1, 50)
    allowed = set(torch.topk(logits, 5).indices[0].tolist())
    g = torch.Generator().manual_seed(0)
    picks = {int(sample_next(logits, 1.0, top_k=5, generator=g)) for _ in range(300)}
    assert picks <= allowed and len(picks) > 1


def test_sampling_follows_the_softmax():
    logits = torch.tensor([[0.0, 1.0, 2.0]])
    g = torch.Generator().manual_seed(0)
    draws = torch.cat([sample_next(logits, generator=g) for _ in range(20000)])
    freq = torch.bincount(draws, minlength=3).float() / len(draws)
    assert torch.allclose(freq, torch.softmax(logits[0], -1), atol=0.015)


def test_greedy_generation_matches_step_by_step_argmax():
    model = tiny_model()
    prompt = [1, 2, 3]
    out = generate(model, prompt, max_new_tokens=5, temperature=0)
    ctx = list(prompt)
    with torch.no_grad():
        for tok in out:
            assert tok == int(model(torch.tensor([ctx]))[0, -1].argmax())
            ctx.append(tok)


def test_generation_is_reproducible_with_a_seed():
    model = tiny_model()
    a = generate(model, [1], 10, generator=torch.Generator().manual_seed(7))
    b = generate(model, [1], 10, generator=torch.Generator().manual_seed(7))
    assert a == b and len(a) == 10


def test_stops_after_the_stop_token():
    model = tiny_model()
    first = generate(model, [1, 2], 1, temperature=0)[0]
    assert generate(model, [1, 2], 10, temperature=0, stop_id=first) == [first]


def test_context_longer_than_max_seq_len_is_cropped():
    model = tiny_model(max_seq_len=8)
    out = generate(model, list(range(8)), max_new_tokens=6, temperature=0)  # would reach 14 > 8
    assert len(out) == 6


def test_load_checkpoint_roundtrip(tmp_path):
    from dataclasses import asdict

    model = tiny_model()
    torch.save({"model": model.state_dict(), "model_cfg": asdict(model.cfg)}, tmp_path / "m.pt")
    loaded = load_checkpoint(tmp_path / "m.pt")
    x = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        assert torch.equal(model(x), loaded(x))


@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"temperature": -1.0}])
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        sample_next(torch.randn(1, 10), **kwargs)
