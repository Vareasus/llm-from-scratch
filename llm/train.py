"""Training loop: AdamW, warmup + cosine LR, gradient clipping,
mixed precision, gradient accumulation, periodic evaluation and checkpoints.

One optimizer step consumes batch_size * grad_accum * seq_len tokens. Progress
is reported in steps and in epochs, where an epoch is one pass over the
number of tokens in the train file (batches are random windows, so an epoch
is "as many tokens as the dataset has", not a strict permutation).
"""

import contextlib
import json
import math
import signal
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from llm.config import ModelConfig
from llm.data import TokenDataset
from llm.model import Transformer
from llm.optim import lr_at, make_optimizer


@dataclass
class TrainConfig:
    batch_size: int = 8  # sequences per micro-batch (8 x 512 fits a 6 GB GPU with room to spare)
    grad_accum: int = 16  # micro-batches per optimizer step: 8 x 16 x 512 = 65,536 tokens
    seq_len: int = 512
    max_steps: int = 10_000
    warmup_steps: int = 500
    max_lr: float = 1e-3
    min_lr: float = 1e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_batches: int = 50
    log_interval: int = 10
    ckpt_interval: int = 1000
    dtype: str = "bf16"  # bf16 | fp16 | fp32 (bf16/fp16 only take effect on CUDA)
    compile: bool = False
    seed: int = 1337

    @property
    def tokens_per_step(self) -> int:
        return self.batch_size * self.grad_accum * self.seq_len


def lm_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean next-token cross-entropy over all B*T positions, computed in float32."""
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1))


def autocast(device: torch.device, dtype: str):
    """Mixed precision: matmuls run in bf16/fp16, while autocast keeps
    reductions such as softmax and the loss in float32. Weights and the
    optimizer state stay float32 ("master weights"), so small updates are
    not rounded away. bf16 has the exponent range of fp32 and needs no loss
    scaling; fp16 does (see GradScaler in train()).
    """
    if device.type != "cuda" or dtype == "fp32":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype={"bf16": torch.bfloat16, "fp16": torch.float16}[dtype])


@torch.no_grad()
def evaluate(model, ds: TokenDataset, n_batches: int, batch_size: int, device, dtype: str, seed: int = 0) -> float:
    """Mean loss over a fixed set of batches (same seed every call), so that
    successive evaluations are comparable rather than noisy."""
    was_training = model.training
    model.eval()
    g = torch.Generator().manual_seed(seed)
    total = 0.0
    for _ in range(n_batches):
        x, y = ds.batch(batch_size, g, device)
        with autocast(device, dtype):
            total += lm_loss(model(x), y).item()
    model.train(was_training)
    return total / n_batches


def save_checkpoint(path: Path, model, optimizer, scaler, step: int, model_cfg, train_cfg, gen, best_val: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step,
            "model_cfg": asdict(model_cfg),
            "train_cfg": asdict(train_cfg),
            "rng": gen.get_state(),
            "best_val": best_val,
        },
        tmp,
    )
    tmp.replace(path)  # never leave a half-written checkpoint behind


@contextlib.contextmanager
def _ignore_sigint():
    """Ignore Ctrl+C inside the block (only possible from the main thread)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _fmt_time(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def train(
    model_cfg: ModelConfig,
    cfg: TrainConfig,
    train_ds: TokenDataset,
    val_ds: TokenDataset | None,
    out_dir: str | Path,
    device: str | torch.device = "cpu",
    resume: bool = False,
    log: Callable[[str], None] = print,
) -> list[dict]:
    """Run training and return the logged metrics (one dict per log line).

    Writes out_dir/last.pt every ckpt_interval steps and at the end,
    out_dir/best.pt whenever the validation loss improves, and appends every
    metric line to out_dir/log.jsonl.
    """
    device = torch.device(device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True  # fp32 matmuls on tensor cores
        torch.backends.cudnn.allow_tf32 = True

    model = Transformer(model_cfg).to(device)
    optimizer = make_optimizer(model, cfg.max_lr, cfg.weight_decay)
    # Loss scaling for fp16: multiply the loss so small gradients do not
    # underflow to zero in fp16, then divide them back before the step.
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and cfg.dtype == "fp16")
    gen = torch.Generator().manual_seed(cfg.seed)
    step, best_val = 0, float("inf")

    ckpt_path = out_dir / "last.pt"
    if resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        gen.set_state(ckpt["rng"].cpu())  # map_location moved it to the GPU; the sampler runs on the CPU
        step, best_val = ckpt["step"], ckpt["best_val"]
        log(f"resumed from {ckpt_path} at step {step}")

    fwd = torch.compile(model) if cfg.compile else model
    n_params = model.num_params()
    log(
        f"model {n_params / 1e6:.2f}M params | device {device} | dtype {cfg.dtype} | "
        f"{cfg.tokens_per_step:,} tokens/step ({cfg.batch_size} x {cfg.grad_accum} x {cfg.seq_len}) | "
        f"train {len(train_ds) / 1e6:.1f}M tokens = {len(train_ds) / cfg.tokens_per_step:,.0f} steps/epoch"
    )

    history: list[dict] = []
    log_file = open(out_dir / "log.jsonl", "a", encoding="utf-8")

    def record(entry: dict) -> None:
        history.append(entry)
        log_file.write(json.dumps(entry) + "\n")
        log_file.flush()

    model.train()
    t_start = t_last = time.perf_counter()
    start_step, tokens_since = step, 0
    try:
        while step < cfg.max_steps:
            lr = lr_at(step, cfg.max_lr, cfg.warmup_steps, cfg.max_steps, cfg.min_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr

            # Gradient accumulation: gradients from grad_accum micro-batches
            # add up in .grad. Dividing each loss by grad_accum makes the sum
            # equal to the gradient of the mean loss over the full batch.
            loss_sum = 0.0
            for _ in range(cfg.grad_accum):
                x, y = train_ds.batch(cfg.batch_size, gen, device)
                with autocast(device, cfg.dtype):
                    loss = lm_loss(fwd(x), y)
                scaler.scale(loss / cfg.grad_accum).backward()
                loss_sum += loss.item()

            # Gradient clipping: rescale the whole gradient vector if its L2
            # norm exceeds grad_clip, so one bad batch cannot throw the
            # weights far away. Returns the norm before clipping.
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            tokens_since += cfg.tokens_per_step

            train_loss = loss_sum / cfg.grad_accum
            if not math.isfinite(train_loss):
                raise FloatingPointError(f"loss became {train_loss} at step {step}")

            epoch = step * cfg.tokens_per_step / len(train_ds)
            if step % cfg.log_interval == 0 or step == cfg.max_steps:
                now = time.perf_counter()
                tok_s = tokens_since / (now - t_last)
                eta = (now - t_start) / (step - start_step) * (cfg.max_steps - step)
                log(
                    f"step {step:>6}/{cfg.max_steps} | epoch {epoch:5.2f} | loss {train_loss:.4f} | "
                    f"lr {lr:.2e} | grad {grad_norm:5.2f} | {tok_s / 1e3:6.1f}k tok/s | ETA {_fmt_time(eta)}"
                )
                record({"step": step, "epoch": epoch, "loss": train_loss, "lr": lr, "grad_norm": grad_norm, "tok_s": tok_s})
                t_last, tokens_since = now, 0

            if val_ds is not None and (step % cfg.eval_interval == 0 or step == cfg.max_steps):
                val = evaluate(fwd, val_ds, cfg.eval_batches, cfg.batch_size, device, cfg.dtype)
                improved = val < best_val
                best_val = min(best_val, val)
                log(f"  eval  step {step} | val loss {val:.4f} | ppl {math.exp(val):.2f}" + ("  (best, saved)" if improved else ""))
                record({"step": step, "epoch": epoch, "val_loss": val})
                if improved:
                    save_checkpoint(out_dir / "best.pt", model, optimizer, scaler, step, model_cfg, cfg, gen, best_val)

            if step % cfg.ckpt_interval == 0 or step == cfg.max_steps:
                save_checkpoint(ckpt_path, model, optimizer, scaler, step, model_cfg, cfg, gen, best_val)
    except KeyboardInterrupt:
        # Ctrl+C in the terminal: keep the progress so --resume can continue.
        # A second Ctrl+C while the ~190 MB checkpoint is being written would
        # abort the save halfway, so ignore it until the file is complete.
        log(f"\ninterrupted at step {step}, saving checkpoint (do not press Ctrl+C again)...")
        with _ignore_sigint():
            save_checkpoint(ckpt_path, model, optimizer, scaler, step, model_cfg, cfg, gen, best_val)
        log(f"saved {ckpt_path} at step {step}; continue with --resume")
    finally:
        log_file.close()
    log(f"done in {_fmt_time(time.perf_counter() - t_start)}")
    return history
