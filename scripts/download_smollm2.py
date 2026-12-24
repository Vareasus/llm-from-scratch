"""Download SmolLM2-135M (config, weights, tokenizer) from Hugging Face.

    python -m scripts.download_smollm2

Files go to checkpoints/SmolLM2-135M/ (~270 MB). Model card:
https://huggingface.co/HuggingFaceTB/SmolLM2-135M
"""

import argparse
from pathlib import Path

from scripts.download_tinystories import download

BASE = "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/"
FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="checkpoints/SmolLM2-135M")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download(BASE + name, out / name)


if __name__ == "__main__":
    main()
