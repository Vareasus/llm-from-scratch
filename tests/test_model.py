import math

import pytest
import torch
import torch.nn.functional as F

from llm.config import ModelConfig
from llm.model import Block, CausalSelfAttention, RMSNorm, SwiGLU, Transformer, apply_rope, repeat_kv, rope_cache

torch.manual_seed(0)


def test_rmsnorm_matches_formula():
    norm = RMSNorm(8, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.5, 2.0, 8))
    x = torch.randn(3, 5, 8)
    expected = x / torch.sqrt((x**2).mean(-1, keepdim=True) + 1e-6) * norm.weight
    torch.testing.assert_close(norm(x), expected)


def test_rmsnorm_output_has_unit_rms_and_is_scale_invariant():
    norm = RMSNorm(64)
    x = torch.randn(4, 64)
    y = norm(x)
    torch.testing.assert_close(y.pow(2).mean(-1), torch.ones(4), atol=1e-4, rtol=0)
    torch.testing.assert_close(norm(10 * x), y, atol=1e-5, rtol=1e-5)


def test_rmsnorm_in_bf16_stays_bf16():
    norm = RMSNorm(16).to(torch.bfloat16)
    assert norm(torch.randn(2, 16, dtype=torch.bfloat16)).dtype == torch.bfloat16


def test_rope_position_zero_is_identity():
    cos, sin = rope_cache(16, 8)
    x = torch.randn(2, 1, 16)
    torch.testing.assert_close(apply_rope(x, cos[:1], sin[:1]), x)


def test_rope_preserves_vector_norm():
    cos, sin = rope_cache(32, 50)
    x = torch.randn(3, 50, 32)
    torch.testing.assert_close(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1))


def test_rope_matches_complex_rotation():
    """Pair (x_i, x_{i+d/2}) as a complex number; RoPE multiplies it by e^{i m w_i}."""
    d, T, theta = 8, 6, 10_000.0
    cos, sin = rope_cache(d, T, theta)
    x = torch.randn(T, d, dtype=torch.float64)
    z = torch.complex(x[:, : d // 2], x[:, d // 2 :])
    w = theta ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
    z = z * torch.exp(1j * torch.outer(torch.arange(T, dtype=torch.float64), w))
    expected = torch.cat([z.real, z.imag], dim=-1)
    torch.testing.assert_close(apply_rope(x, cos.double(), sin.double()), expected)


def test_rope_dot_product_depends_only_on_relative_position():
    """<R_m q, R_n k> is a function of m - n: the core property of RoPE."""
    cos, sin = rope_cache(16, 64)
    q, k = torch.randn(16), torch.randn(16)

    def score(m, n):
        qm = apply_rope(q, cos[m], sin[m])
        kn = apply_rope(k, cos[n], sin[n])
        return (qm * kn).sum()

    torch.testing.assert_close(score(5, 2), score(40, 37), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(score(10, 10), score(0, 0), atol=1e-5, rtol=1e-5)


SMALL = ModelConfig(vocab_size=97, d_model=48, n_layers=2, n_heads=6, n_kv_heads=2, ffn_hidden=64, max_seq_len=32)


def _attn_inputs(cfg, T=10, B=2):
    cos, sin = rope_cache(cfg.head_dim, cfg.max_seq_len)
    return torch.randn(B, T, cfg.d_model), cos[:T], sin[:T]


def test_repeat_kv_maps_query_head_to_its_group():
    x = torch.arange(2).view(1, 2, 1, 1).float()  # kv head 0, kv head 1
    assert repeat_kv(x, 3).flatten().tolist() == [0, 0, 0, 1, 1, 1]


@pytest.mark.parametrize("n_kv_heads", [1, 2, 3, 6])
def test_attention_matches_pytorch_sdpa(n_kv_heads):
    cfg = ModelConfig(**{**SMALL.__dict__, "n_kv_heads": n_kv_heads})
    attn = CausalSelfAttention(cfg)
    x, cos, sin = _attn_inputs(cfg)
    B, T, _ = x.shape
    H, K, d = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    q = apply_rope(attn.wq(x).view(B, T, H, d).transpose(1, 2), cos, sin)
    k = apply_rope(attn.wk(x).view(B, T, K, d).transpose(1, 2), cos, sin)
    v = attn.wv(x).view(B, T, K, d).transpose(1, 2)
    ref = F.scaled_dot_product_attention(q, repeat_kv(k, H // K), repeat_kv(v, H // K), is_causal=True)
    ref = attn.wo(ref.transpose(1, 2).reshape(B, T, H * d))
    torch.testing.assert_close(attn(x, cos, sin), ref, atol=1e-5, rtol=1e-5)


def test_attention_is_causal():
    attn = CausalSelfAttention(SMALL)
    x, cos, sin = _attn_inputs(SMALL)
    y = attn(x, cos, sin)
    x2 = x.clone()
    x2[:, 6:] = torch.randn_like(x2[:, 6:])  # change the future
    y2 = attn(x2, cos, sin)
    torch.testing.assert_close(y[:, :6], y2[:, :6])
    assert not torch.allclose(y[:, 6:], y2[:, 6:])


def test_attention_probabilities_are_lower_triangular_rows_summing_to_one():
    attn = CausalSelfAttention(SMALL)
    attn.keep_attn = True
    x, cos, sin = _attn_inputs(SMALL, T=7)
    attn(x, cos, sin)
    p = attn.attn
    assert p.shape == (2, SMALL.n_heads, 7, 7)
    torch.testing.assert_close(p.sum(-1), torch.ones(2, SMALL.n_heads, 7))
    assert torch.all(p.triu(1) == 0)


def test_gqa_shrinks_kv_projections():
    mha = CausalSelfAttention(ModelConfig(n_kv_heads=6))
    gqa = CausalSelfAttention(ModelConfig(n_kv_heads=2))
    assert mha.wk.weight.shape == (384, 384)
    assert gqa.wk.weight.shape == (128, 384)
    assert sum(p.numel() for p in gqa.parameters()) == ModelConfig().param_count()["attention"]


def test_swiglu_matches_formula():
    ffn = SwiGLU(SMALL)
    x = torch.randn(2, 5, SMALL.d_model)
    g, u = x @ ffn.w_gate.weight.T, x @ ffn.w_up.weight.T
    expected = (g * torch.sigmoid(g) * u) @ ffn.w_down.weight.T
    torch.testing.assert_close(ffn(x), expected)
    assert sum(p.numel() for p in SwiGLU(ModelConfig()).parameters()) == ModelConfig().param_count()["ffn"]


def test_block_is_identity_when_sublayer_outputs_are_zeroed():
    """With W_o = W_down = 0 only the residual path is left."""
    block = Block(SMALL)
    with torch.no_grad():
        block.attn.wo.weight.zero_()
        block.ffn.w_down.weight.zero_()
    x, cos, sin = _attn_inputs(SMALL)
    torch.testing.assert_close(block(x, cos, sin), x)
    assert sum(p.numel() for p in Block(ModelConfig()).parameters()) == ModelConfig().param_count()["block"]


def test_full_model_parameter_count_matches_hand_derivation():
    model = Transformer(ModelConfig())
    assert model.num_params() == ModelConfig().param_count()["total"] == 15_735_168


def test_embeddings_are_tied():
    model = Transformer(SMALL)
    assert model.lm_head.weight is model.tok_emb.weight
    untied = Transformer(ModelConfig(**{**SMALL.__dict__, "tie_embeddings": False}))
    assert untied.num_params() == model.num_params() + SMALL.vocab_size * SMALL.d_model
    assert untied.num_params() == untied.cfg.param_count()["total"]


def test_model_is_causal():
    model = Transformer(SMALL).eval()
    idx = torch.randint(0, SMALL.vocab_size, (2, 12))
    idx2 = idx.clone()
    idx2[:, 8:] = (idx2[:, 8:] + 1) % SMALL.vocab_size
    torch.testing.assert_close(model(idx)[:, :8], model(idx2)[:, :8])


def test_initial_loss_is_close_to_uniform():
    """At init the loss is close to the uniform-prediction loss ln(V).

    Not exactly: the final RMSNorm gives h unit RMS (|h|^2 = D), and the tied
    output weights are N(0, 0.02^2), so each logit h . e_v is ~N(0, s^2) with
    s^2 = D * 0.02^2 = 0.154. For a random target, E[logsumexp] - E[z_target]
    = ln V + s^2 / 2, i.e. 9.011 + 0.077 = 9.088.
    """
    torch.manual_seed(0)  # independent of which tests ran before
    cfg = ModelConfig()
    model = Transformer(cfg)
    idx = torch.randint(0, cfg.vocab_size, (4, 128))
    with torch.no_grad():
        logits = model(idx)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), idx[:, 1:].reshape(-1))
    expected = math.log(cfg.vocab_size) + cfg.d_model * 0.02**2 / 2
    assert abs(loss.item() - expected) < 0.05


def test_every_parameter_gets_a_gradient():
    model = Transformer(SMALL)
    idx = torch.randint(0, SMALL.vocab_size, (2, 12))
    model(idx).sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_model_can_memorize_one_sequence():
    torch.manual_seed(0)
    model = Transformer(SMALL)
    idx = torch.randint(0, SMALL.vocab_size, (1, 24))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(150):
        logits = model(idx[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, SMALL.vocab_size), idx[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05


def test_sequence_longer_than_max_is_rejected():
    with pytest.raises(ValueError):
        Transformer(SMALL)(torch.zeros(1, SMALL.max_seq_len + 1, dtype=torch.long))
