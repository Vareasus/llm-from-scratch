"""Plot the train/val loss curve and the learning-rate schedule from a run's log.jsonl.

    python -m scripts.plot_loss --run runs/tinystories-15m --out docs/loss_curve.png
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

# Categorical slots 1 and 2 of the reference palette, plus recessive text and grid inks.
TRAIN = "#257de0"
VAL = "#f47230"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def read_log(path: Path) -> tuple[list[dict], list[dict]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    train = [r for r in rows if "loss" in r]
    val = [r for r in rows if "val_loss" in r]
    return train, val


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot(train: list[dict], val: list[dict], out: Path, resumed_at: int | None) -> None:
    steps = [r["step"] for r in train]
    fig, (ax, ax_lr) = plt.subplots(
        2, 1, figsize=(9, 6.4), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12}
    )
    fig.patch.set_facecolor("white")

    # Loss on a log axis: it falls from ln(8192) ~ 9 to ~1.25, and the late
    # improvements would be invisible on a linear scale.
    ax.plot(steps, [r["loss"] for r in train], color=TRAIN, linewidth=1.2, alpha=0.85,
            label="train loss (current batch, logged every 10 steps)")
    ax.plot([r["step"] for r in val], [r["val_loss"] for r in val], color=VAL, linewidth=2,
            marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1.2,
            label="val loss (50 fixed batches, every 250 steps)")
    ax.set_yscale("log")
    ticks = [1.25, 1.5, 2, 3, 4, 6, 9]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylim(1.1, 9.5)
    ax.set_ylabel("cross-entropy loss (nats, log scale)", color=TEXT_2, fontsize=9)
    style(ax)

    ax.axhline(math.log(8192), color=TEXT_2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(steps[-1], math.log(8192) * 0.97, "uniform guess, ln 8192 = 9.01",
            color=TEXT_2, fontsize=8, ha="right", va="top")

    final = val[-1]
    ax.annotate(f"val {final['val_loss']:.3f}  (ppl {math.exp(final['val_loss']):.2f})",
                xy=(final["step"], final["val_loss"]), xytext=(-8, 26), textcoords="offset points",
                ha="right", fontsize=9, color=TEXT,
                arrowprops={"arrowstyle": "-", "color": TEXT_2, "linewidth": 0.8})
    first = val[0]
    ax.annotate(f"val {first['val_loss']:.2f}", xy=(first["step"], first["val_loss"]),
                xytext=(10, 4), textcoords="offset points", fontsize=9, color=TEXT)

    if resumed_at is not None:
        for a in (ax, ax_lr):
            a.axvline(resumed_at, color=TEXT_2, linewidth=0.8, linestyle=":")
        ax.text(resumed_at + 80, 6.0, f"stopped and resumed\nat step {resumed_at}",
                color=TEXT_2, fontsize=8, va="center")

    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9), frameon=False, fontsize=9,
              labelcolor=TEXT)
    ax.set_title("TinyStories, 15.7M-parameter Llama-style model: 8,000 steps, 524M tokens",
                 loc="left", fontsize=11, color=TEXT, pad=10)

    ax_lr.plot(steps, [r["lr"] for r in train], color=TRAIN, linewidth=2)
    ax_lr.set_ylabel("learning rate", color=TEXT_2, fontsize=9)
    ax_lr.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:.0e}".replace("e-0", "e-")))
    ax_lr.set_ylim(0, max(r["lr"] for r in train) * 1.15)
    ax_lr.set_xlabel("optimizer step (65,536 tokens each)", color=TEXT_2, fontsize=9)
    ax_lr.set_xlim(0, steps[-1] + 50)
    style(ax_lr)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default="runs/tinystories-15m")
    p.add_argument("--out", default="docs/loss_curve.png")
    p.add_argument("--resumed-at", type=int, default=None,
                   help="mark the step where the run was stopped and resumed")
    args = p.parse_args()

    train, val = read_log(Path(args.run) / "log.jsonl")
    plot(train, val, Path(args.out), args.resumed_at)
    best = min(val, key=lambda r: r["val_loss"])
    print(f"{len(train)} train points, {len(val)} evals; "
          f"best val {best['val_loss']:.4f} at step {best['step']} -> {args.out}")


if __name__ == "__main__":
    main()
