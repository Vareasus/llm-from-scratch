import json
import math

import pytest
import torch

from llm.config import ModelConfig
from llm.data import TokenDataset, write_tokens
from llm.model import Transformer
from llm.train import TrainConfig, evaluate, lm_loss, train

V = 32
MODEL = ModelConfig(vocab_size=V, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=64, max_seq_len=16)


def cyclic_data(tmp_path, n=4000):
    """0, 1, ..., V-1, 0, 1, ...: every next token is determined by the current one."""
    write_tokens(tmp_path / "tr.bin", [i % V for i in range(n)])
    write_tokens(tmp_path / "va.bin", [i % V for i in range(n // 4)])
    return TokenDataset(tmp_path / "tr.bin", 16), TokenDataset(tmp_path / "va.bin", 16)


def quick_cfg(**kw) -> TrainConfig:
    base = dict(batch_size=8, grad_accum=1, seq_len=16, max_steps=60, warmup_steps=5, max_lr=1e-2, min_lr=1e-3,
                eval_interval=30, eval_batches=4, log_interval=10, ckpt_interval=30, dtype="fp32")
    return TrainConfig(**(base | kw))


def test_lm_loss_of_uniform_logits_is_log_vocab():
    assert lm_loss(torch.zeros(2, 5, V), torch.randint(0, V, (2, 5))).item() == pytest.approx(math.log(V))


def test_training_learns_a_deterministic_sequence(tmp_path):
    tr, va = cyclic_data(tmp_path)
    lines = []
    hist = train(MODEL, quick_cfg(max_steps=150, eval_interval=75), tr, va, tmp_path / "run", log=lines.append)
    losses = [h["loss"] for h in hist if "loss" in h]
    vals = [h["val_loss"] for h in hist if "val_loss" in h]
    assert losses[0] > 1.0 and losses[-1] < 0.1
    assert vals[-1] < 0.1
    # The terminal output shows step, epoch, loss and lr on every log line.
    step_lines = [l for l in lines if l.startswith("step")]
    assert len(step_lines) == 15
    assert all(k in step_lines[-1] for k in ("150/150", "epoch", "loss", "lr", "tok/s", "ETA"))
    assert (tmp_path / "run" / "last.pt").exists() and (tmp_path / "run" / "best.pt").exists()
    logged = [json.loads(l) for l in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    assert logged == hist


def test_epoch_counts_tokens_seen_over_dataset_size(tmp_path):
    tr, va = cyclic_data(tmp_path)
    hist = train(MODEL, quick_cfg(max_steps=10), tr, None, tmp_path / "run", log=lambda s: None)
    assert hist[-1]["epoch"] == pytest.approx(10 * 8 * 16 / len(tr))


def test_grad_accumulation_matches_one_big_batch():
    """grad_accum micro-batches of size b give the same gradient as one batch of size accum * b."""
    torch.manual_seed(0)
    model = Transformer(MODEL)
    x = torch.randint(0, V, (8, 16))
    y = torch.randint(0, V, (8, 16))

    lm_loss(model(x), y).backward()
    full = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    for xs, ys in zip(x.chunk(4), y.chunk(4)):
        (lm_loss(model(xs), ys) / 4).backward()
    for a, p in zip(full, model.parameters()):
        torch.testing.assert_close(p.grad, a, atol=1e-6, rtol=1e-4)


def test_grad_norm_is_reported_before_clipping(tmp_path):
    tr, va = cyclic_data(tmp_path)
    hist = train(MODEL, quick_cfg(max_steps=5, log_interval=1, grad_clip=1e-3), tr, None, tmp_path / "r", log=lambda s: None)
    assert all(math.isfinite(h["grad_norm"]) and h["grad_norm"] > 1e-3 for h in hist)


def test_ctrl_c_then_resume_reproduces_an_uninterrupted_run(tmp_path):
    tr, _ = cyclic_data(tmp_path)
    cfg = quick_cfg(max_steps=40, ckpt_interval=1000)
    full = train(MODEL, cfg, tr, None, tmp_path / "a", log=lambda s: None)

    def interrupt_at_20(line: str) -> None:
        if line.startswith("step     20/"):
            raise KeyboardInterrupt  # what Ctrl+C does in the terminal

    train(MODEL, cfg, tr, None, tmp_path / "b", log=interrupt_at_20)  # catches it and saves last.pt
    lines = []
    resumed = train(MODEL, cfg, tr, None, tmp_path / "b", resume=True, log=lines.append)

    assert lines[0].startswith("resumed from") and "step 20" in lines[0]
    assert [h["step"] for h in resumed] == [30, 40]
    for r, f in zip(resumed, full[2:]):
        assert r["step"] == f["step"]
        assert r["loss"] == pytest.approx(f["loss"], rel=1e-5)


def test_second_ctrl_c_during_save_is_ignored(tmp_path, monkeypatch):
    """While the checkpoint is written after Ctrl+C, SIGINT is ignored, then restored."""
    import signal

    import llm.train as train_mod

    tr, _ = cyclic_data(tmp_path)
    seen = []
    real_save = train_mod.save_checkpoint

    def save_and_record(*args, **kwargs):
        seen.append(signal.getsignal(signal.SIGINT))
        real_save(*args, **kwargs)

    monkeypatch.setattr(train_mod, "save_checkpoint", save_and_record)
    before = signal.getsignal(signal.SIGINT)

    def interrupt_at_10(line: str) -> None:
        if line.startswith("step     10/"):
            raise KeyboardInterrupt

    lines = []
    train(MODEL, quick_cfg(max_steps=40, ckpt_interval=1000), tr, None, tmp_path / "r",
          log=lambda s: (lines.append(s), interrupt_at_10(s)))
    assert seen == [signal.SIG_IGN]
    assert signal.getsignal(signal.SIGINT) is before
    assert any("saved" in l and "step 10" in l for l in lines)
    assert (tmp_path / "r" / "last.pt").exists() and not (tmp_path / "r" / "last.tmp").exists()


def test_evaluate_is_deterministic(tmp_path):
    tr, va = cyclic_data(tmp_path)
    model = Transformer(MODEL)
    a = evaluate(model, va, 3, 4, torch.device("cpu"), "fp32")
    b = evaluate(model, va, 3, 4, torch.device("cpu"), "fp32")
    assert a == b
    assert model.training


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_resume_on_gpu(tmp_path):
    """torch.load(map_location='cuda') moves the saved CPU RNG state to the GPU; resume must still work."""
    tr, _ = cyclic_data(tmp_path)
    cfg = quick_cfg(max_steps=20, ckpt_interval=10)
    train(MODEL, cfg, tr, None, tmp_path / "g", device="cuda", log=lambda s: None)
    lines = []
    train(MODEL, quick_cfg(max_steps=30, ckpt_interval=10), tr, None, tmp_path / "g", device="cuda", resume=True, log=lines.append)
    assert lines[0].startswith("resumed from") and "step 20" in lines[0]
    assert any(l.startswith("step     30/30") for l in lines)
