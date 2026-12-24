import pytest

from llm.config import ModelConfig


def test_default_param_count_by_hand():
    c = ModelConfig().param_count()
    assert c["attention"] == 393_216
    assert c["ffn"] == 1_179_648
    assert c["block"] == 1_573_632
    assert c["total"] == 15_735_168


@pytest.mark.parametrize("kw", [dict(d_model=100, n_heads=6), dict(n_heads=6, n_kv_heads=4)])
def test_invalid_shapes_are_rejected(kw):
    with pytest.raises(ValueError):
        ModelConfig(**kw)
