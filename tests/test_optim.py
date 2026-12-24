import math

import pytest
import torch

from llm.config import ModelConfig
from llm.model import Transformer
from llm.optim import lr_at, make_optimizer, param_groups

MAX, MIN, WARM, TOTAL = 1e-3, 1e-4, 10, 110


def test_warmup_is_linear_and_starts_above_zero():
    lrs = [lr_at(s, MAX, WARM, TOTAL, MIN) for s in range(WARM)]
    assert lrs[0] == pytest.approx(MAX / WARM)
    assert lrs[-1] == pytest.approx(MAX)
    diffs = [b - a for a, b in zip(lrs, lrs[1:])]
    assert all(d == pytest.approx(MAX / WARM) for d in diffs)


def test_cosine_peak_midpoint_and_floor():
    assert lr_at(WARM, MAX, WARM, TOTAL, MIN) == pytest.approx(MAX)
    mid = WARM + (TOTAL - WARM) // 2
    assert lr_at(mid, MAX, WARM, TOTAL, MIN) == pytest.approx((MAX + MIN) / 2)
    assert lr_at(TOTAL, MAX, WARM, TOTAL, MIN) == pytest.approx(MIN)
    assert lr_at(TOTAL + 50, MAX, WARM, TOTAL, MIN) == pytest.approx(MIN)


def test_decay_is_monotonic():
    lrs = [lr_at(s, MAX, WARM, TOTAL, MIN) for s in range(WARM, TOTAL + 1)]
    assert all(b <= a for a, b in zip(lrs, lrs[1:]))


def test_no_warmup():
    assert lr_at(0, MAX, 0, 100) == pytest.approx(MAX)
    assert lr_at(50, MAX, 0, 100) == pytest.approx(MAX * 0.5 * (1 + math.cos(math.pi * 0.5)))


def tiny_model() -> Transformer:
    return Transformer(ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=64, max_seq_len=16))


def test_param_groups_decay_matrices_only():
    model = tiny_model()
    decay, no_decay = param_groups(model, 0.1)
    assert all(p.dim() >= 2 for p in decay["params"])
    assert all(p.dim() == 1 for p in no_decay["params"])
    # 2 RMSNorms per block + the final one are the only vectors.
    assert len(no_decay["params"]) == 2 * model.cfg.n_layers + 1
    n = sum(p.numel() for g in (decay, no_decay) for p in g["params"])
    assert n == model.num_params()  # every parameter exactly once, tied embedding included


def test_make_optimizer_settings():
    opt = make_optimizer(tiny_model(), lr=3e-4, weight_decay=0.1)
    assert isinstance(opt, torch.optim.AdamW)
    assert [g["weight_decay"] for g in opt.param_groups] == [0.1, 0.0]
    assert opt.defaults["betas"] == (0.9, 0.95)
