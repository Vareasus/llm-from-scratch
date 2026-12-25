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
    ax.legend(frameon=False, fontsize=9, labelcolor=text, loc="upper right")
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", default="data/tinystories")
    p.add_argument("--root", default="runs/ablations")
    p.add_argument("--only", nargs="*", choices=list(VARIANTS), help="run only these variants")
    p.add_argument("--max-steps", type=int, default=BUDGET["max_steps"])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--plot", default="docs/ablations.png")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    root = Path(args.root)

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
