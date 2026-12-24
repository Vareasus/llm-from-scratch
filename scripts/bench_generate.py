"""Benchmark generation with and without the KV cache.

    python -m scripts.bench_generate                       # -> docs/bench_generate.json + docs/kv_cache_latency.png
    python -m scripts.bench_generate --plot-only           # redraw the figure from the JSON

1. Latency of one decoding step as a function of context length S: without
   the cache the model reruns all S tokens, with it only the newest one
   (attending over S - 1 cached positions). Measured on CPU (batch 1) and on
   the GPU (batch 1 and batch 32).
2. End-to-end generate(): greedy, 511 new tokens (fills the 512 context),
   with and without the cache; the two outputs must be identical.
3. Size of the cache.
"""

import argparse
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import torch

from llm.generate import generate, load_checkpoint
from llm.model import KVCache

CONTEXTS = [16, 32, 64, 128, 256, 384, 512]


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def timeit(fn, device: str, min_time: float = 1.0, min_reps: int = 10, warmup: int = 5) -> float:
    """Median seconds per call."""
    for _ in range(warmup):
        fn()
    sync(device)
    times, start = [], time.perf_counter()
    while len(times) < min_reps or time.perf_counter() - start < min_time:
        t = time.perf_counter()
        fn()
        sync(device)
        times.append(time.perf_counter() - t)
        if len(times) >= 500:
            break
    return statistics.median(times)


def gpu_state() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,clocks.sm,clocks_throttle_reasons.active", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


@torch.no_grad()
def step_latency(model, device: str, batch: int) -> list[dict]:
    cfg = model.cfg
    idx = torch.randint(0, cfg.vocab_size, (batch, cfg.max_seq_len), device=device)
    cache = KVCache(cfg, batch, device=device)
    model(idx, cache)  # fill every position once; each timed step then rewinds cache.pos
    new = idx[:, :1]
    rows = []
    for S in CONTEXTS:
        def uncached():
            return model(idx[:, :S])[:, -1]

        def cached():
            cache.pos = S - 1
            return model(new, cache)[:, -1]

        rows.append({"context": S, "no_cache_ms": timeit(uncached, device) * 1e3,
                     "cache_ms": timeit(cached, device) * 1e3})
        r = rows[-1]
        print(f"  {device} B={batch:<3} S={S:>4}: no cache {r['no_cache_ms']:8.2f} ms   "
              f"cache {r['cache_ms']:6.2f} ms   ({r['no_cache_ms'] / r['cache_ms']:.1f}x)")
    return rows


def end_to_end(model, device: str, eot: int, n: int, reps: int = 3) -> dict:
    """Median of `reps` runs per mode, alternating the modes so that slow drifts
    in clock speed (a laptop under changing load) hit both equally."""
    outs, rates = {}, {False: [], True: []}
    for use_cache in (False, True):
        generate(model, [eot], 20, temperature=0, use_cache=use_cache)  # warm-up
    for _ in range(reps):
        for use_cache in (False, True):
            sync(device)
            t = time.perf_counter()
            outs[use_cache] = generate(model, [eot], n, temperature=0, use_cache=use_cache)
            sync(device)
            rates[use_cache].append(len(outs[use_cache]) / (time.perf_counter() - t))
    res = {("cache" if k else "no_cache"): {"tokens": len(outs[k]), "tok_s": statistics.median(v),
                                            "tok_s_runs": v} for k, v in rates.items()}
    res["identical"] = outs[True] == outs[False]
    res["speedup"] = res["cache"]["tok_s"] / res["no_cache"]["tok_s"]
    print(f"  {device} generate {n} tokens: no cache {res['no_cache']['tok_s']:.0f} tok/s, "
          f"cache {res['cache']['tok_s']:.0f} tok/s ({res['speedup']:.1f}x), identical: {res['identical']}")
    return res


def cache_sizes(cfg) -> dict:
    per_token = 2 * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * 4  # keys + values, float32
    return {
        "bytes_per_token": per_token,
        "bytes_full_context_b1": per_token * cfg.max_seq_len,
        "mha_bytes_full_context_b1": per_token * cfg.max_seq_len * cfg.n_heads // cfg.n_kv_heads,
    }


def plot(results: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    no_cache, cache = "#f47230", "#257de0"  # reference palette slots 2 and 1
    text, text_2, grid = "#191919", "#666666", "#e6e6e6"
    panels = [p for p in results["latency"]]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.2), sharey=True)
    axes = [axes] if len(panels) == 1 else axes
    for ax, panel in zip(axes, panels):
        rows = panel["rows"]
        S = [r["context"] for r in rows]
        for key, color, name in (("no_cache_ms", no_cache, "no cache"), ("cache_ms", cache, "KV cache")):
            y = [r[key] for r in rows]
            ax.plot(S, y, color=color, linewidth=2, marker="o", markersize=5,
                    markeredgecolor="white", markeredgewidth=1.2, label=name)
        last = rows[-1]
        ax.text(0.97, 0.45, f"at S = {last['context']}: cache is\n{last['no_cache_ms'] / last['cache_ms']:.1f}× faster",
                transform=ax.transAxes, ha="right", va="center", fontsize=8.5, color=text)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100, 200]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_ylim(5, 320)
        ax.set_xticks([16, 128, 256, 384, 512])
        ax.set_title(panel["label"], loc="left", fontsize=10, color=text)
        ax.set_xlabel("context length S (tokens)", color=text_2, fontsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=text_2, labelsize=8.5, length=0)
        ax.grid(axis="y", which="major", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("time per generated token (ms, log scale)", color=text_2, fontsize=9)
    axes[0].legend(loc="upper left", frameon=False, fontsize=9, labelcolor=text)
    fig.suptitle("One decoding step of the 15.7M model: rerun all S tokens vs. one token with a KV cache",
                 x=0.01, ha="left", fontsize=11, color=text)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", default="runs/tinystories-15m/best.pt")
    p.add_argument("--json", default="docs/bench_generate.json")
    p.add_argument("--plot", default="docs/kv_cache_latency.png")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: PyTorch's choice)")
    args = p.parse_args()

    if args.plot_only:
        plot(json.loads(Path(args.json).read_text()), Path(args.plot))
        return
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    setups = [("cpu", 1)]
    if torch.cuda.is_available():
        setups += [("cuda", 1), ("cuda", 32)]
    results = {
        "torch": torch.__version__, "cpu": platform.processor(), "cpu_threads": torch.get_num_threads(),
        "gpu_before": gpu_state(), "dtype": "float32", "latency": [], "generate": {},
    }
    for device in dict.fromkeys(d for d, _ in setups):
        model = load_checkpoint(args.ckpt, device)
        results["cache_size"] = cache_sizes(model.cfg)
        for d, batch in setups:
            if d == device:
                name = "CPU" if device == "cpu" else "GPU"
                results["latency"].append({"device": device, "batch": batch, "label": f"{name}, batch {batch}",
                                           "rows": step_latency(model, device, batch)})
        eot = model.cfg.vocab_size - 1  # <|endoftext|> is the last id of the 8k tokenizer
        results["generate"][device] = end_to_end(model, device, eot, model.cfg.max_seq_len - 1)
        del model
    results["gpu_after"] = gpu_state()

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(results, indent=2))
    plot(results, Path(args.plot))
    print(f"GPU before: {results['gpu_before']}\nGPU after:  {results['gpu_after']}")
    print(f"wrote {args.json} and {args.plot}")


if __name__ == "__main__":
    main()
