import torch

from llm.model import RMSNorm, apply_rope, rope_cache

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
