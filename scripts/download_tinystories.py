"""Download the TinyStories V2 (GPT-4 generated) text files from Hugging Face.

    python -m scripts.download_tinystories            # train (~2.2 GB) + valid (~22 MB)
    python -m scripts.download_tinystories --valid-only

Files go to data/tinystories/. Stories are separated by "<|endoftext|>".
Dataset: Eldan & Li, "TinyStories: How Small Can Language Models Be and Still
Speak Coherent English?" (2023), https://huggingface.co/datasets/roneneldan/TinyStories
"""

import argparse
import shutil
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
FILES = {"valid": "TinyStoriesV2-GPT4-valid.txt", "train": "TinyStoriesV2-GPT4-train.txt"}


def download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"{dest} already exists, skipping")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:8.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    shutil.move(tmp, dest)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/tinystories")
    p.add_argument("--valid-only", action="store_true")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in ["valid"] if args.valid_only else ["valid", "train"]:
        download(BASE + FILES[split], out / FILES[split])


if __name__ == "__main__":
    main()
