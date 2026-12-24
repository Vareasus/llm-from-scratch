"""Tokenize TinyStories into flat uint16 token files for training.

    python -m scripts.prepare_data
    python -m scripts.prepare_data --max-mb 50     # quick run on a prefix of train

Writes data/tinystories/{train,valid}.bin. Every story is followed by
<|endoftext|>, so the model learns where stories end and generation can stop
there. The file is read in blocks and encoded by a process pool, so the 2.2 GB
train split never has to be held in memory as one string.
"""

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from llm.data import DTYPE
from llm.tokenizer import BPETokenizer

EOT = "<|endoftext|>"
_tok: BPETokenizer | None = None


def _init(tokenizer_path: str) -> None:
    global _tok
    _tok = BPETokenizer.load(tokenizer_path)


def _encode(stories: list[str]) -> np.ndarray:
    eot = _tok.special_tokens[EOT]
    out: list[int] = []
    for s in stories:
        out.extend(_tok.encode_ordinary(s.strip()))
        out.append(eot)
    return np.asarray(out, dtype=DTYPE)


def story_batches(path: Path, max_bytes: int | None, block_bytes: int = 4 << 20):
    """Yield lists of stories, reading the file block by block.

    A block can end mid-story, so the text after the last separator is
    carried over into the next block. The file is split as bytes: the
    separator is ASCII, so a split never lands inside a multi-byte UTF-8
    character, and only complete stories are decoded.
    """
    sep, carry, read = EOT.encode(), b"", 0
    with open(path, "rb") as f:
        while True:
            n = block_bytes if max_bytes is None else min(block_bytes, max_bytes - read)
            block = f.read(n) if n > 0 else b""
            read += len(block)
            if not block:
                break
            parts = (carry + block).split(sep)
            carry = parts.pop()
            stories = [s.decode("utf-8", errors="ignore") for s in parts if s.strip()]
            if stories:
                yield stories
    if carry.strip():
        yield [carry.decode("utf-8", errors="ignore")]


def tokenize_split(src: Path, dst: Path, tokenizer: str, max_bytes: int | None, workers: int) -> int:
    t0, n_tokens = time.perf_counter(), 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".bin.part")
    with Pool(workers, initializer=_init, initargs=(tokenizer,)) as pool, open(tmp, "wb") as out:
        for arr in pool.imap(_encode, story_batches(src, max_bytes)):  # imap keeps story order
            arr.tofile(out)
            n_tokens += len(arr)
            print(f"\r  {dst.name}: {n_tokens / 1e6:8.1f}M tokens  ({time.perf_counter() - t0:6.0f} s)", end="", flush=True)
    print()
    tmp.replace(dst)
    return n_tokens


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/tinystories")
    p.add_argument("--tokenizer", default="tokenizers/tinystories-8k.json")
    p.add_argument("--max-mb", type=float, default=None, help="only tokenize this many MB of the train split")
    p.add_argument("--workers", type=int, default=None, help="processes (default: all CPU cores)")
    args = p.parse_args()

    data = Path(args.data)
    splits = {"valid": ("TinyStoriesV2-GPT4-valid.txt", None), "train": ("TinyStoriesV2-GPT4-train.txt", args.max_mb)}
    for split, (fname, max_mb) in splits.items():
        src = data / fname
        n_bytes = src.stat().st_size if max_mb is None else min(src.stat().st_size, int(max_mb * 1e6))
        n = tokenize_split(src, data / f"{split}.bin", args.tokenizer, None if max_mb is None else n_bytes, args.workers)
        print(f"{split}: {n:,} tokens, {n_bytes / n:.2f} bytes/token -> {data / f'{split}.bin'}")


if __name__ == "__main__":
    main()
