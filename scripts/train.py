"""Train the model on tokenized TinyStories.

    python -m scripts.train                                 # defaults from TrainConfig
    python -m scripts.train --max-steps 200 --eval-interval 50   # short smoke run
    python -m scripts.train --resume                         # continue from runs/<name>/last.pt

Needs data/tinystories/{train,valid}.bin from scripts.prepare_data. Progress
is printed to the terminal every --log-interval steps and appended to
runs/<name>/log.jsonl. Ctrl+C saves a checkpoint before exiting.
"""

import argparse
from dataclasses import fields
from pathlib import Path

import torch

from llm.config import ModelConfig
from llm.data import TokenDataset
from llm.train import TrainConfig, train


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/tinystories")
    p.add_argument("--run", default="tinystories-15m", help="run name; outputs go to runs/<run>/")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume", action="store_true")
    for f in fields(TrainConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.type is bool or f.type == "bool":
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            p.add_argument(flag, type=type(f.default), default=f.default)
    args = p.parse_args()

    cfg = TrainConfig(**{f.name: getattr(args, f.name) for f in fields(TrainConfig)})
    model_cfg = ModelConfig(max_seq_len=cfg.seq_len)
    if args.device == "cpu":
        print("warning: training on CPU; install a CUDA build of PyTorch to use the GPU")
    elif cfg.dtype == "bf16" and not torch.cuda.is_bf16_supported():
        print("bf16 not supported on this GPU, falling back to fp16")
        cfg.dtype = "fp16"

    data = Path(args.data)
    train_ds = TokenDataset(data / "train.bin", cfg.seq_len)
    val_ds = TokenDataset(data / "valid.bin", cfg.seq_len)
    train(model_cfg, cfg, train_ds, val_ds, Path("runs") / args.run, args.device, resume=args.resume)


if __name__ == "__main__":
    main()
