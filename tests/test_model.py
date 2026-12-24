import torch

from llm.model import RMSNorm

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
