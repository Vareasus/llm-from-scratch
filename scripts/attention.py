"""Attention maps and per-head statistics of the trained model.

    python -m scripts.attention     # -> docs/attention_maps.png, docs/attention_heads.png, docs/attention_stats.json

Per head, over 8 random 512-token windows of validation text:
  prev_token     mean attention from each token to the one right before it
  prev_stories   share of attention that goes to earlier stories, i.e. to keys before
                 the <|endoftext|> that starts the query's own story
  story_start    attention to that <|endoftext|> token itself
  entropy        entropy of the attention distribution in nats (0 = one key, ln(t+1) = uniform)
Copying test: a 100-token validation passage is fed twice in a row. A model
with induction heads predicts the second copy almost perfectly; the
induction score of a head is its attention from token i of the second copy
to the token right after token i's first occurrence.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from llm.data import TokenDataset
from llm.generate import load_checkpoint
from llm.tokenizer import BPETokenizer

EOT = "<|endoftext|>"
MAP_TEXT = (EOT + "Lily and her mom went home. They were very happy." + EOT
            + 'Tom had a red ball. He threw the ball to his dog, Max. Max ran fast and got the ball. '
              'Tom smiled and said, "Good dog, Max!"')


def attention(model, x: torch.Tensor) -> list[torch.Tensor]:
    """Run x (B, T) and return each layer's attention probabilities (B, H, T, T)."""
    for b in model.blocks:
        b.attn.keep_attn = True
    with torch.no_grad():
        logits = model(x)
    maps = [b.attn.attn for b in model.blocks]
    for b in model.blocks:
        b.attn.keep_attn, b.attn.attn = False, None
    return logits, maps


def head_stats(model, ds: TokenDataset, eot: int, n_windows: int = 8) -> dict:
    x, _ = ds.batch(n_windows, torch.Generator().manual_seed(0))
    B, T = x.shape
    _, maps = attention(model, x)
    pos = torch.arange(T).expand(B, T)
    last_eot = torch.where(x == eot, pos, torch.full_like(pos, -1)).cummax(1).values  # start of each query's story
    in_story = (last_eot >= 0) & (pos > last_eot)  # queries whose story start is inside the window
    earlier = pos[:, None, :] < last_eot[:, :, None]  # (B, Tq, Tk) keys from earlier stories
    start = pos[:, None, :] == last_eot[:, :, None]
    q_idx = torch.arange(1, T)
    out = {k: [] for k in ("prev_token", "prev_stories", "story_start", "entropy")}
    for a in maps:  # (B, H, T, T)
        w = in_story[:, None].float()
        out["prev_token"].append(a[:, :, q_idx, q_idx - 1].mean((0, 2)).tolist())
        out["prev_stories"].append(((a * earlier[:, None]).sum(-1) * w).sum((0, 2)).div(w.sum((0, 2))).tolist())
        out["story_start"].append(((a * start[:, None]).sum(-1) * w).sum((0, 2)).div(w.sum((0, 2))).tolist())
        ent = -(a * a.clamp_min(1e-12).log()).sum(-1)[:, :, 16:]  # skip the first tokens, where few keys exist
        out["entropy"].append(ent.mean((0, 2)).tolist())
    visible_earlier = earlier.float().sum(-1) / (pos + 1).float()
    out["share_of_visible_keys_in_earlier_stories"] = float((visible_earlier * in_story).sum() / in_story.sum())
    return out


def copy_test(model, ds: TokenDataset, eot: int, n: int = 100, batch: int = 16) -> dict:
    seg, _ = ds.batch(batch, torch.Generator().manual_seed(1))
    seg = seg[:, :n]
    x = torch.cat([torch.full((batch, 1), eot), seg, seg], dim=1)
    logits, maps = attention(model, x)
    loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), x[:, 1:].flatten(), reduction="none").view(batch, -1)
    qs = torch.arange(n + 1, 2 * n)  # second-copy tokens that have a "next token" in the first copy
    ks = qs - n + 1
    scores = [a[:, :, qs, ks].mean((0, 2)).tolist() for a in maps]
    return {"loss_first_copy": loss[:, 1:n].mean().item(), "loss_second_copy": loss[:, n + 1:].mean().item(),
            "induction_score": scores}


def pick_heads(stats: dict) -> list[tuple[str, int, int]]:
    """One head per criterion: the best-scoring head not already chosen."""
    criteria = [("previous-token head", "prev_token", 1, 0),
                ("story-start head", "story_start", 1, 0),
                ("head that reaches into earlier stories", "prev_stories", 1, 1),
                ("broad head (highest entropy)", "entropy", 1, 1)]
    seen, out = set(), []
    for name, key, sign, min_layer in criteria:
        ranked = sorted(((sign * v, l, h) for l, row in enumerate(stats[key]) for h, v in enumerate(row)
                         if l >= min_layer), reverse=True)
        _, l, h = next(c for c in ranked if (c[1], c[2]) not in seen)
        seen.add((l, h))
        out.append((name, l, h))
    return out


def plot_maps(model, tok: BPETokenizer, heads, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
    ids = tok.encode(MAP_TEXT)
    labels = ["<eot>" if i == tok.special_tokens[EOT] else tok.decode([i]) for i in ids]
    _, maps = attention(model, torch.tensor([ids]))
    cols = 2
    rows = (len(heads) + 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7.2 * cols, 7.0 * rows))
    for ax, (name, l, h) in zip(axes.flat, heads):
        a = maps[l][0, h].numpy()
        ax.imshow(a, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks(range(len(ids)), labels, rotation=90, fontsize=6.5, color="#191919")
        ax.set_yticks(range(len(ids)), labels, fontsize=6.5, color="#191919")
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f"layer {l}, head {h}: {name}", loc="left", fontsize=10, color="#191919")
    for ax in list(axes.flat)[len(heads):]:
        ax.axis("off")
    fig.suptitle("Attention probabilities (row = query token, column = key token; white 0, dark blue 1)",
                 x=0.01, ha="left", fontsize=11, color="#191919")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_stats(stats: dict, copy: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
    # The three probability panels share one color scale, so equal shades mean equal attention.
    panels = [("prev_token", stats["prev_token"], "attention to the previous token", "{:.2f}", 0.5),
              ("prev_stories", stats["prev_stories"], "attention to earlier stories", "{:.2f}", 0.5),
              ("induction", copy["induction_score"], "induction score (repeated passage)", "{:.2f}", 0.5),
              ("entropy", stats["entropy"], "attention entropy (nats)", "{:.1f}", 4.0)]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 4.4))
    for ax, (_, data, title, fmt, vmax) in zip(axes, panels):
        t = torch.tensor(data)
        ax.imshow(t.numpy(), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        for l in range(t.shape[0]):
            for h in range(t.shape[1]):
                v = float(t[l, h])
                ax.text(h, l, fmt.format(v), ha="center", va="center", fontsize=7.5,
                        color="white" if v > 0.6 * vmax else "#191919")
        ax.set_xticks(range(t.shape[1]))
        ax.set_yticks(range(t.shape[0]))
        ax.set_xlabel("head", color="#666666", fontsize=9)
        ax.tick_params(length=0, colors="#666666", labelsize=8.5)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(title, loc="left", fontsize=9.5, color="#191919")
    axes[0].set_ylabel("layer", color="#666666", fontsize=9)
    fig.suptitle("Per-head statistics on validation text (8 windows of 512 tokens); "
                 "the first three panels share the color scale 0 to 0.5", x=0.01, ha="left",
                 fontsize=11, color="#191919")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", default="runs/tinystories-15m/best.pt")
    p.add_argument("--tokenizer", default="tokenizers/tinystories-8k.json")
    p.add_argument("--data", default="data/tinystories/valid.bin")
    p.add_argument("--out-dir", default="docs")
    args = p.parse_args()

    torch.manual_seed(0)
    model = load_checkpoint(args.ckpt, "cpu")  # CPU: float32 maps, and the GPU stays free for training
    tok = BPETokenizer.load(args.tokenizer)
    eot = tok.special_tokens[EOT]
    ds = TokenDataset(args.data, model.cfg.max_seq_len)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    stats = head_stats(model, ds, eot)
    copy = copy_test(model, ds, eot)
    heads = pick_heads(stats)
    plot_maps(model, tok, heads, out / "attention_maps.png")
    plot_stats(stats, copy, out / "attention_heads.png")
    (out / "attention_stats.json").write_text(json.dumps(
        {"heads_shown": [{"name": n, "layer": l, "head": h} for n, l, h in heads], **stats, "copy_test": copy},
        indent=2))
    print("heads shown:", ", ".join(f"L{l}H{h} ({n})" for n, l, h in heads))
    print(f"share of visible keys in earlier stories: {stats['share_of_visible_keys_in_earlier_stories']:.2f}")
    print(f"copy test: loss {copy['loss_first_copy']:.2f} on the first copy, {copy['loss_second_copy']:.2f} on the second")
    print(f"wrote {out / 'attention_maps.png'}, {out / 'attention_heads.png'}, {out / 'attention_stats.json'}")


if __name__ == "__main__":
    main()
