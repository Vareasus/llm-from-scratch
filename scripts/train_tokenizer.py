"""Train the BPE tokenizer on TinyStories and report compression.

    python -m scripts.train_tokenizer --vocab-size 8192 --max-mb 100

Trains on the first --max-mb megabytes of the train split (the vocabulary
saturates long before the full 2.2 GB), then measures bytes per token on the
validation split, which the tokenizer has never seen.
"""

import argparse
import json
import time
from pathlib import Path

from llm.tokenizer import BPETokenizer

EOT = "<|endoftext|>"


def read_stories(path: Path, max_bytes: int | None = None) -> list[str]:
    text = path.read_bytes()[:max_bytes].decode("utf-8", errors="ignore") if max_bytes else path.read_text("utf-8")
    return [s for s in text.split(EOT) if s.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/tinystories")
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--max-mb", type=float, default=100)
    p.add_argument("--out", default="tokenizers/tinystories-8k.json")
    args = p.parse_args()

    data = Path(args.data)
    # The vocab includes the special token, so BPE learns vocab_size - 1 ids.
    train = read_stories(data / "TinyStoriesV2-GPT4-train.txt", int(args.max_mb * 1e6))
    print(f"training on {len(train):,} stories ({sum(map(len, train)) / 1e6:.1f}M chars)")

    tok = BPETokenizer()
    t0 = time.perf_counter()
    tok.train(train, vocab_size=args.vocab_size - 1, verbose=True)
    tok.add_special_tokens([EOT])
    train_s = time.perf_counter() - t0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(out)

    valid = (data / "TinyStoriesV2-GPT4-valid.txt").read_text("utf-8")
    t0 = time.perf_counter()
    ids = tok.encode(valid)
    enc_s = time.perf_counter() - t0
    n_bytes = len(valid.encode("utf-8"))
    stats = {
        "vocab_size": tok.vocab_size,
        "train_mb": args.max_mb,
        "train_seconds": round(train_s, 1),
        "valid_bytes": n_bytes,
        "valid_tokens": len(ids),
        "bytes_per_token": round(n_bytes / len(ids), 3),
        "encode_mb_per_s": round(n_bytes / 1e6 / enc_s, 2),
        "longest_tokens": sorted((tok.vocab[i].decode("utf-8", "replace") for i in tok.vocab), key=len)[-10:],
    }
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
