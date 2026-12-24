"""Generate stories from a trained checkpoint.

    python -m scripts.sample --prompt "Once upon a time" --n 3
    python -m scripts.sample --out docs/samples.md      # the fixed prompt set used in the README

Every story is started after an <|endoftext|> token, because that is what
precedes a story in the training data.
"""

import argparse
import time
from pathlib import Path

import torch

from llm.generate import generate, load_checkpoint
from llm.tokenizer import BPETokenizer

EOT = "<|endoftext|>"
DEFAULT_PROMPTS = [
    "",  # unconditional: the model picks the opening itself
    "Once upon a time",
    "Tom and Lily were playing in the park when",
    "The little dog was sad because",
    "One day, a girl named Mia found a strange key",
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", default="runs/tinystories-15m/best.pt")
    p.add_argument("--tokenizer", default="tokenizers/tinystories-8k.json")
    p.add_argument("--prompt", action="append", help="repeatable; default: the README prompt set")
    p.add_argument("--n", type=int, default=1, help="samples per prompt")
    p.add_argument("--max-new-tokens", type=int, default=400)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50, help="0 disables top-k")
    p.add_argument("--top-p", type=float, default=None, help="nucleus sampling, e.g. 0.9")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", help="also write the samples to this Markdown file")
    args = p.parse_args()

    tok = BPETokenizer.load(args.tokenizer)
    eot = tok.special_tokens[EOT]
    model = load_checkpoint(args.ckpt, args.device)
    step = torch.load(args.ckpt, map_location="cpu", weights_only=False)["step"]
    gen = torch.Generator(device=args.device).manual_seed(args.seed)

    prompts = args.prompt or DEFAULT_PROMPTS
    md = [
        f"# Samples from `{args.ckpt}` (step {step})\n",
        f"temperature {args.temperature}, top-k {args.top_k or 'off'}, top-p {args.top_p or 'off'}, seed {args.seed}, "
        f"at most {args.max_new_tokens} new tokens. **Bold** text is the prompt.\n",
    ]
    for prompt in prompts:
        for i in range(args.n):
            t0 = time.perf_counter()
            new = generate(model, [eot] + tok.encode_ordinary(prompt), args.max_new_tokens,
                           args.temperature, args.top_k or None, stop_id=eot, generator=gen,
                           top_p=args.top_p)
            dt = time.perf_counter() - t0
            ended = bool(new) and new[-1] == eot
            text = tok.decode(new[:-1] if ended else new)
            note = f"{len(new)} tokens, {len(new) / dt:.0f} tok/s, " + \
                ("ended with <|endoftext|>" if ended else "hit the token limit")
            title = f'"{prompt}"' if prompt else "(no prompt)"
            print(f"=== {title} #{i + 1} ({note})\n{prompt}{text}\n")
            body = (f"**{prompt}**" if prompt else "") + text.replace("\n", "\n\n")
            md.append(f"## {title}" + (f" #{i + 1}" if args.n > 1 else "") + f"\n\n{body.strip()}\n\n*{note}*\n")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text("\n".join(md), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
