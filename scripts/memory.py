"""Where the GPU memory of a training step goes, predicted and measured.

    python -m scripts.memory     # -> docs/memory.json, docs/memory.png (needs CUDA)

For a few context lengths at batch 8 it runs one bf16 training step and
splits the peak memory into:
  weights + AdamW      fp32 weights (4 B/param) and the two Adam moments (8 B/param), alive all the time
  gradients            fp32, 4 B/param, alive from backward to optimizer.step()
  saved activations    every tensor autograd keeps for backward, recorded with
                       saved_tensors_hooks and grouped into per-token activations,
                       attention matrices (B, H, T, T), logits (B, T, V) and bf16 weight copies
  transient            the rest of the measured peak: temporaries alive during backward
The attention and logits groups are also predicted by formula and compared.
"""

import argparse
import gc
import json
from pathlib import Path

import torch

from llm.config import ModelConfig
from llm.model import Transformer
from llm.optim import make_optimizer
from llm.train import lm_loss

MB = 2**20


def saved_tensor_breakdown(model, x: torch.Tensor) -> dict:
    """Bytes of the tensors autograd saves for backward, by group (each storage counted once)."""
    B, T = x.shape
    H, V = model.cfg.n_heads, model.cfg.vocab_size
    param_ptrs = {p.untyped_storage().data_ptr() for p in model.parameters()}
    seen: dict[int, tuple[int, tuple, bool]] = {}

    def is_weight_copy(t) -> bool:
        # autocast's bf16 cast of a parameter: ToCopy whose input is a leaf (AccumulateGrad).
        # Linear layers save a transposed view of it, so look at the view's base.
        fn = (t._base if t._base is not None else t).grad_fn
        return (fn is not None and type(fn).__name__ == "ToCopyBackward0"
                and any(n is not None and type(n).__name__ == "AccumulateGrad" for n, _ in fn.next_functions))

    def pack(t):
        st = t.untyped_storage()
        seen.setdefault(st.data_ptr(), (st.nbytes(), tuple(t.shape), is_weight_copy(t)))
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lm_loss(model(x), x)  # the graph is dropped right away; only the hook's record is kept
    groups = {"per_token": 0, "attention": 0, "logits": 0, "weight_copies": 0}
    for ptr, (nbytes, shape, weight_copy) in seen.items():
        if ptr in param_ptrs or not shape:
            continue  # fp32 parameters themselves (counted with the weights), scalars
        if weight_copy:
            groups["weight_copies"] += nbytes  # bf16 casts made by autocast
        elif shape in ((B, H, T, T), (B * H, T, T)):
            groups["attention"] += nbytes
        elif shape in ((B, T, V), (B * T, V)):
            groups["logits"] += nbytes
        else:
            groups["per_token"] += nbytes
    return groups


def measure(cfg: ModelConfig, batch: int, seq_len: int) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()  # whatever an earlier measurement left behind
    torch.manual_seed(0)
    model = Transformer(cfg).cuda()
    opt = make_optimizer(model, 1e-3)
    n_params = model.num_params()

    def step(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = lm_loss(model(x), x)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    step(torch.randint(0, cfg.vocab_size, (1, 16), device="cuda"))  # allocates the Adam moments
    torch.cuda.synchronize()
    static = torch.cuda.memory_allocated() - base
    x = torch.randint(0, cfg.vocab_size, (batch, seq_len), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    step(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    saved = saved_tensor_breakdown(model, x)
    del model, opt, x, step

    H, L, V = cfg.n_heads, cfg.n_layers, cfg.vocab_size
    grads = 4 * n_params
    return {
        "batch": batch, "seq_len": seq_len, "params": n_params,
        "weights_adam": static, "weights_adam_predicted": 12 * n_params,
        "gradients": grads,
        **{f"saved_{k}": v for k, v in saved.items()},
        # softmax keeps its fp32 output (4 B) and the matmul with V keeps the bf16 copy (2 B)
        "saved_attention_predicted": 6 * batch * H * seq_len**2 * L,
        # cross-entropy keeps its fp32 log-softmax output; the bf16 logits are not kept,
        # because the .float() cast needs nothing for backward
        "saved_logits_predicted": 4 * batch * seq_len * V,
        "transient": peak - static - grads - sum(saved.values()),
        "peak": peak,
    }


def plot(rows: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # reference palette slots 1-7, in order
    parts = [("weights_adam", "weights + AdamW moments (fp32)", "#257de0"),
             ("gradients", "gradients (fp32)", "#f47230"),
             ("saved_weight_copies", "bf16 weight copies (autocast)", "#00b894"),
             ("saved_per_token", "saved activations, per token", "#f2a600"),
             ("saved_attention", "saved attention matrices (B·H·T²)", "#ee7fac"),
             ("saved_logits", "saved log-softmax of the logits (B·T·V)", "#008a17"),
             ("transient", "transient (during backward)", "#6a4ce2")]
    text, text_2, grid = "#191919", "#666666", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(9, 4.8))
    xs = range(len(rows))
    bottom = [0.0] * len(rows)
    for key, name, color in parts:
        vals = [max(r[key], 0) / MB for r in rows]
        ax.bar(xs, vals, bottom=bottom, color=color, width=0.62, label=name, edgecolor="white", linewidth=0.8)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for i, r in enumerate(rows):
        share = r["saved_attention"] / r["peak"]
        ax.text(i, r["peak"] / MB + 60, f"{r['peak'] / MB:,.0f} MB\nattention {share:.0%}",
                ha="center", va="bottom", fontsize=8.5, color=text)
    ax.set_xticks(list(xs), [f"T = {r['seq_len']}" for r in rows], color=text)
    ax.set_ylabel("peak GPU memory of one training step (MB)", color=text_2, fontsize=9)
    ax.set_ylim(0, max(r["peak"] for r in rows) / MB * 1.22)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grid)
    ax.tick_params(colors=text_2, labelsize=8.5, length=0)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], frameon=False, fontsize=8.5, labelcolor=text, loc="upper left")
    ax.set_title(f"Training-step memory at batch {rows[0]['batch']}, bf16 autocast, explicit attention",
                 loc="left", fontsize=10.5, color=text)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq-lens", type=int, nargs="+", default=[128, 256, 512, 1024])
    p.add_argument("--json", default="docs/memory.json")
    p.add_argument("--plot", default="docs/memory.png")
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")
    torch.backends.cuda.matmul.allow_tf32 = True

    rows = []
    for T in args.seq_lens:
        r = measure(ModelConfig(max_seq_len=max(T, 512)), args.batch, T)
        rows.append(r)
        print(f"B={r['batch']} T={T:>5}: peak {r['peak'] / MB:7.0f} MB | weights+Adam {r['weights_adam'] / MB:.0f} "
              f"(12P = {r['weights_adam_predicted'] / MB:.0f}) | grads {r['gradients'] / MB:.0f} | "
              f"per-token {r['saved_per_token'] / MB:.0f} | attention {r['saved_attention'] / MB:.0f} "
              f"(formula {r['saved_attention_predicted'] / MB:.0f}) | logits {r['saved_logits'] / MB:.0f} "
              f"(formula {r['saved_logits_predicted'] / MB:.0f}) | weight copies {r['saved_weight_copies'] / MB:.0f} | "
              f"transient {r['transient'] / MB:.0f}")
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                                           "rows": rows}, indent=2))
    plot(rows, Path(args.plot))
    print(f"wrote {args.json} and {args.plot}")


if __name__ == "__main__":
    main()
