import math
from dataclasses import asdict

import pytest
import torch

from llm.config import ModelConfig
from llm.model import KVCache, Transformer

BASE = dict(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=64, max_seq_len=32)


def pair(**flags):
    """A default model and an ablated one with identical weights."""
    torch.manual_seed(0)
    ref = Transformer(ModelConfig(**BASE)).eval()
    abl = Transformer(ModelConfig(**BASE, **flags)).eval()
    abl.load_state_dict(ref.state_dict())
    return ref, abl


def test_defaults_are_the_real_architecture_and_old_configs_still_load():
    cfg = ModelConfig()
    assert cfg.scale_attn and cfg.use_rope and cfg.use_residual
    old = {k: v for k, v in asdict(cfg).items() if k not in ("scale_attn", "use_rope", "use_residual")}
    assert ModelConfig(**old) == cfg  # checkpoints saved before step 7 have no switch fields


def test_no_scale_equals_scaling_queries_by_sqrt_dk():
    ref, abl = pair(scale_attn=False)
    # Without the 1/sqrt(d_k) factor, scores are q.k. The same scores come out of the
    # scaled model if W_q is multiplied by sqrt(d_k) (RoPE is linear in q).
    with torch.no_grad():
        for b in ref.blocks:
            b.attn.wq.weight *= math.sqrt(ref.cfg.head_dim)
    x = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        torch.testing.assert_close(abl(x), ref(x), atol=1e-5, rtol=1e-5)


def test_no_rope_ignores_the_rotation_tables():
    ref, abl = pair(use_rope=False)
    x = torch.randint(0, 64, (1, 12))
    with torch.no_grad():
        before_ref, before_abl = ref(x), abl(x)
        for m in (ref, abl):
            m.rope_cos.normal_()
            m.rope_sin.normal_()
        assert not torch.allclose(ref(x), before_ref)
        assert torch.equal(abl(x), before_abl)


def test_no_rope_first_token_sees_no_position():
    # With no position signal, a token attending only to itself gives the same
    # output wherever it sits, so a repeated token gets identical logits.
    _, abl = pair(use_rope=False)
    x = torch.full((1, 6), 7)
    with torch.no_grad():
        out = abl(x)
    torch.testing.assert_close(out[0, 0].expand_as(out[0]), out[0], atol=1e-5, rtol=1e-5)


def test_no_residual_drops_the_identity_path():
    ref, abl = pair(use_residual=False)
    with torch.no_grad():
        for m in (ref, abl):
            for b in m.blocks:
                b.attn.wo.weight.zero_()
                b.ffn.w_down.weight.zero_()
        x = torch.randint(0, 64, (1, 8))
        # Every sublayer now outputs 0. With residuals the embeddings still reach
        # the head; without them nothing does.
        assert ref(x).abs().max() > 0
        assert abl(x).abs().max() == 0


@pytest.mark.parametrize("flags", [{"scale_attn": False}, {"use_rope": False}, {"use_residual": False}])
def test_ablated_models_still_match_with_the_kv_cache(flags):
    _, abl = pair(**flags)
    x = torch.randint(0, 64, (1, 10))
    cache = KVCache(abl.cfg, 1)
    with torch.no_grad():
        full = abl(x)
        stepped = torch.cat([abl(x[:, :4], cache)] + [abl(x[:, i:i + 1], cache) for i in range(4, 10)], dim=1)
    torch.testing.assert_close(stepped, full, atol=1e-5, rtol=1e-5)
