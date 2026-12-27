"""Ablations: train the same model with one component removed at a time.

    python -m scripts.ablate                 # all variants, one after another (~45 min on an RTX 4050)
    python -m scripts.ablate --resume        # after Ctrl+C: finished variants are skipped, the current one resumes
    python -m scripts.ablate --plot-only     # redraw docs/ablations.png from runs/ablations/

Every variant uses the same seed, so it sees exactly the same batches in the
same order, the same initial weights (the switches add no parameters) and
the same short budget. Only the architecture differs.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from llm.config import ModelConfig
from llm.data import TokenDataset
from llm.train import TrainConfig, train

VARIANTS = {
    "baseline": {},
    "no_sqrt_dk": {"scale_attn": False},
    "no_rope": {"use_rope": False},
    "no_residual": {"use_residual": False},
}
LABELS = {
    "baseline": "baseline",
    "no_sqrt_dk": "no 1/sqrt(d_k) scaling",  # ASCII: Windows consoles may not print √
    "no_rope": "no RoPE (no position info)",
    "no_residual": "no residual connections",
}
# 1,500 steps x 16,384 tokens = 24.6M tokens per variant, about 5% of the main run.
BUDGET = dict(batch_size=8, grad_accum=4, seq_len=512, max_steps=1500, warmup_steps=150,
              max_lr=1e-3, min_lr=1e-4, eval_interval=100, eval_batches=20, log_interval=10,
              ckpt_interval=500)


def read_log(path: Path) -> tuple[list[dict], list[dict]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    return [r for r in rows if "loss" in r], [r for r in rows if "val_loss" in r]


def summarize(root: Path) -> dict:
    out = {}
    for name in VARIANTS:
        status_file = root / name / "status.json"
        if not status_file.exists():
            continue
        train_rows, val_rows = read_log(root / name / "log.jsonl")
        status = json.loads(status_file.read_text())
        out[name] = {
            **status,
            "final_val": val_rows[-1]["val_loss"] if val_rows else None,
            "best_val": min((r["val_loss"] for r in val_rows), default=None),
            "final_train_avg100": (sum(r["loss"] for r in train_rows[-10:]) / len(train_rows[-10:])
                                   if train_rows else None),
            "max_grad_norm_after_warmup": max((r["grad_norm"] for r in train_rows
                                               if r["step"] > BUDGET["warmup_steps"]), default=None),
            "median_tok_s": sorted(r["tok_s"] for r in train_rows)[len(train_rows) // 2] if train_rows else None,
        }
    return out


def plot(root: Path, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    colors = {"baseline": "#257de0", "no_sqrt_dk": "#f47230", "no_rope": "#00b894", "no_residual": "#f2a600"}
    text, text_2, grid = "#191919", "#666666", "#e6e6e6"
    fig, (ax, ax_g) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [3, 2], "wspace": 0.28})
    ends = []
    for name in VARIANTS:
        train_rows, val_rows = read_log(root / name / "log.jsonl")
        if not val_rows:
            continue
        c = colors[name]
        ax.plot([r["step"] for r in val_rows], [r["val_loss"] for r in val_rows], color=c, linewidth=2,
                marker="o", markersize=4, markeredgecolor="white", markeredgewidth=1,
                label=LABELS[name].replace("1/sqrt(d_k)", "1/√d_k"))
        ends.append((val_rows[-1]["val_loss"], name, val_rows[-1]["step"]))
        # grad norm, smoothed over 5 log points (50 steps) so the curves are readable
        g = [r["grad_norm"] for r in train_rows]
        sm = [sum(g[max(0, i - 4):i + 1]) / len(g[max(0, i - 4):i + 1]) for i in range(len(g))]
        ax_g.plot([r["step"] for r in train_rows], sm, color=c, linewidth=1.6, label=LABELS[name])
    # direct labels at the line ends, nudged apart so they do not overlap
    ends.sort()
    placed = []
    for v, name, step in ends:
        y = math.log(v)
        while any(abs(y - p) < 0.035 for p in placed):
            y += 0.035
        placed.append(y)
        ax.annotate(f"{v:.3f}", xy=(step, v), xytext=(step + 25, math.exp(y)), fontsize=8.5,
                    color=text, va="center")
    for a in (ax, ax_g):
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(grid)
        a.tick_params(colors=text_2, labelsize=8.5, length=0)
        a.grid(axis="y", color=grid, linewidth=0.8)
        a.set_axisbelow(True)
        a.set_xlabel("step (16,384 tokens each)", color=text_2, fontsize=9)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([2, 2.5, 3, 4, 5, 6, 8]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylabel("validation loss (log scale)", color=text_2, fontsize=9)
    ax.set_title("Validation loss, same data, seed and budget", loc="left", fontsize=10, color=text)
    analysis = Path("docs/ablations.json")  # written by --analyze
    if analysis.exists():
        u = json.loads(analysis.read_text())["unigram_val_loss"]
        ax.text(110, u * 0.965, f"unigram model, which ignores context: {u:.3f}", color=text_2, fontsize=8,
                va="top")
    # below the no-residual line, which runs along the top of the panel
    ax.legend(frameon=False, fontsize=9, labelcolor=text, loc="upper right", bbox_to_anchor=(1.0, 0.86))
    ax.set_xlim(0, BUDGET["max_steps"] + 160)
    ax_g.set_yscale("log")
    ax_g.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_g.set_ylabel("gradient norm before clipping (log)", color=text_2, fontsize=9)
    ax_g.axhline(1.0, color=text_2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax_g.text(BUDGET["max_steps"], 1.04, "clip at 1.0", color=text_2, fontsize=8, ha="right", va="bottom")
    ax_g.set_title("Gradient norm (50-step mean)", loc="left", fontsize=10, color=text)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def unigram_loss(data: Path, vocab_size: int) -> float:
    """Validation loss of a model that ignores context: it always predicts the
    token frequencies of the training set (add-one smoothed)."""
    import numpy as np

    train = TokenDataset(data / "train.bin", 1).tokens
    counts = np.zeros(vocab_size, dtype=np.int64)
    for i in range(0, len(train), 50_000_000):  # chunks: bincount would copy all 526M ids to int64
        counts += np.bincount(train[i:i + 50_000_000], minlength=vocab_size)
    logp = np.log((counts + 1) / (counts.sum() + vocab_size))
    val = TokenDataset(data / "valid.bin", 1).tokens
    return float(-logp[np.asarray(val)].mean())


@torch.no_grad()
def attention_stats(model, x: torch.Tensor) -> dict:
    """Per-layer statistics of the attention logits (after the 1/sqrt(d_k)
    scale, if any) and of the softmax over them, for one batch x."""
    from llm.model import apply_rope, repeat_kv

    captured = []
    hooks = [b.attn.register_forward_hook(lambda m, args, out: captured.append((m, args[0], args[1], args[2])))
             for b in model.blocks]
    model(x)
    for h in hooks:
        h.remove()
    T = x.size(1)
    causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
    layers = []
    for m, h, cos, sin in captured:
        B, H, K, d = h.size(0), m.n_heads, m.n_kv_heads, m.head_dim
        q = m.wq(h).view(B, T, H, d).transpose(1, 2)
        k = m.wk(h).view(B, T, K, d).transpose(1, 2)
        if m.use_rope:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        scores = (q @ repeat_kv(k, H // K).transpose(-2, -1)).float() * m.scale
        probs = torch.softmax(scores.masked_fill(~causal, float("-inf")), dim=-1)
        entropy = -(probs * probs.clamp_min(1e-30).log()).sum(-1)  # (B, H, T)
        valid = scores[:, :, causal]  # visible (query, key) pairs only
        layers.append({
            "logit_std": valid.std().item(),
            "logit_absmax": valid.abs().max().item(),
            # query t sees t+1 keys; normalize by log(t+1), the entropy of uniform attention
            "entropy_frac_of_uniform": (entropy[..., 1:] / torch.arange(2, T + 1, device=x.device).log()).mean().item(),
            "max_prob": probs.max(-1).values.mean().item(),
        })
    return {"layers": layers, **{f"mean_{key}": sum(l[key] for l in layers) / len(layers) for key in layers[0]}}


@torch.no_grad()
def analyze(root: Path, data: Path, device: str, n_batches: int = 200) -> dict:
    """Numbers that explain the ablation curves (written to docs/ablations.json):

    - a long evaluation (n_batches x 8 x 512 tokens, the same batches for every
      variant), with the paired difference to the baseline and its standard
      error over batches. This measures evaluation noise only: each variant
      was trained once, with one seed.
    - context gain: the loss of the model's average prediction (the same
      distribution at every position) minus the loss of its real predictions.
      Zero means the model ignores its input.
    - attention statistics at init and after training.
    """
    from llm.generate import load_checkpoint
    from llm.model import Transformer
    from llm.train import autocast

    val = TokenDataset(data / "valid.bin", BUDGET["seq_len"])
    g = torch.Generator().manual_seed(1)  # not seed 0, which the training-time evaluation used
    batches = [val.batch(BUDGET["batch_size"], g) for _ in range(n_batches)]
    dev = torch.device(device)
    out = {"unigram_val_loss": unigram_loss(data, ModelConfig().vocab_size), "eval_tokens": n_batches * BUDGET["batch_size"] * BUDGET["seq_len"], "variants": {}}
    per_batch = {}
    for name in VARIANTS:
        ckpt = root / name / "last.pt"
        if not ckpt.exists():
            continue
        model = load_checkpoint(ckpt, device).eval()
        losses, mean_probs, n = [], 0, 0
        for x, y in batches:
            x, y = x.to(dev), y.to(dev)
            with autocast(dev, "bf16"):
                logits = model(x)
            logp = torch.log_softmax(logits.float(), -1)
            losses.append(-logp.gather(-1, y.unsqueeze(-1)).mean().item())
            mean_probs = mean_probs + logp.exp().sum((0, 1))
            n += y.numel()
        mean_logp = (mean_probs / n).log()
        avg_pred_loss = sum(-mean_logp[y.to(dev)].mean().item() for _, y in batches) / n_batches
        per_batch[name] = torch.tensor(losses)
        x0 = batches[0][0].to(dev)
        torch.manual_seed(0)
        fresh = Transformer(model.cfg).to(dev).eval()
        out["variants"][name] = {
            "val_loss": per_batch[name].mean().item(),
            "avg_prediction_loss": avg_pred_loss,
            "context_gain": avg_pred_loss - per_batch[name].mean().item(),
            "attention_trained": attention_stats(model, x0),
            "attention_init": attention_stats(fresh, x0),
        }
        if "baseline" in per_batch and name != "baseline":
            diff = per_batch[name] - per_batch["baseline"]
            out["variants"][name]["diff_vs_baseline"] = diff.mean().item()
            out["variants"][name]["diff_se"] = (diff.std() / math.sqrt(n_batches)).item()
        del model, fresh
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", default="data/tinystories")
    p.add_argument("--root", default="runs/ablations")
    p.add_argument("--only", nargs="*", choices=list(VARIANTS), help="run only these variants")
    p.add_argument("--max-steps", type=int, default=BUDGET["max_steps"])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--plot", default="docs/ablations.png")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--analyze", action="store_true",
                   help="evaluate the trained variants further and write docs/ablations.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    root = Path(args.root)

    if args.analyze:
        result = {"budget": BUDGET, "summary": summarize(root), **analyze(root, Path(args.data), args.device)}
        out = Path("docs/ablations.json")
        out.write_text(json.dumps(result, indent=2))
        print(f"unigram val loss: {result['unigram_val_loss']:.3f}")
        print("variant        val loss  diff vs base       context gain  logit std init->trained  entropy/uniform")
        for name, v in result["variants"].items():
            diff = f"{v['diff_vs_baseline']:+.4f} +/- {v['diff_se']:.4f}" if "diff_vs_baseline" in v else "-"
            a0, a1 = v["attention_init"], v["attention_trained"]
            print(f"{name:<14} {v['val_loss']:.4f}    {diff:<18} {v['context_gain']:.3f}         "
                  f"{a0['mean_logit_std']:.2f} -> {a1['mean_logit_std']:.2f}             {a1['mean_entropy_frac_of_uniform']:.2f}")
        print(f"wrote {out}")
        return

    if not args.plot_only:
        cfg = TrainConfig(**{**BUDGET, "max_steps": args.max_steps})
        data = Path(args.data)
        train_ds = TokenDataset(data / "train.bin", cfg.seq_len)
        val_ds = TokenDataset(data / "valid.bin", cfg.seq_len)
        names = args.only or list(VARIANTS)
        for i, name in enumerate(names, 1):
            out_dir = root / name
            status_file = out_dir / "status.json"
            if status_file.exists() and json.loads(status_file.read_text()).get("max_steps") == cfg.max_steps:
                print(f"[{i}/{len(names)}] {name}: already done, skipping")
                continue
            if out_dir.exists() and not args.resume:
                (out_dir / "log.jsonl").unlink(missing_ok=True)  # a fresh run must not append to an old log
            print(f"\n[{i}/{len(names)}] {name}: {LABELS[name]}  ({cfg.max_steps} steps x {cfg.tokens_per_step:,} tokens)")
            model_cfg = ModelConfig(max_seq_len=cfg.seq_len, **VARIANTS[name])
            try:
                train(model_cfg, cfg, train_ds, val_ds, out_dir, args.device, resume=args.resume)
                train_rows, _ = read_log(out_dir / "log.jsonl")
                if not train_rows or train_rows[-1]["step"] < cfg.max_steps:
                    # train() returns normally after Ctrl+C (it saves last.pt first)
                    print("stopped before the end; run `python -m scripts.ablate --resume` to continue")
                    return
                status = {"status": "finished", "max_steps": cfg.max_steps}
            except FloatingPointError as e:  # train() raises this on a NaN/inf loss
                print(f"{name} diverged: {e}")
                status = {"status": "diverged", "max_steps": cfg.max_steps, "error": str(e)}
            status_file.write_text(json.dumps(status))

    summary = summarize(root)
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nvariant        status     final val  best val   max grad (after warmup)")
    for name, s in summary.items():
        fv = f"{s['final_val']:.4f}" if s["final_val"] is not None else "-"
        bv = f"{s['best_val']:.4f}" if s["best_val"] is not None else "-"
        mg = f"{s['max_grad_norm_after_warmup']:.2f}" if s["max_grad_norm_after_warmup"] is not None else "-"
        print(f"{name:<14} {s['status']:<10} {fv:<10} {bv:<10} {mg}")
    plot(root, Path(args.plot))
    print(f"wrote {root / 'summary.json'} and {args.plot}")


if __name__ == "__main__":
    main()
