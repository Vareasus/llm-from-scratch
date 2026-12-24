"""Token datasets stored as flat uint16 binary files.

The whole split is tokenized once (scripts/prepare_data.py) into one long
array of token ids, with <|endoftext|> after every story. Training then reads
random windows of it through np.memmap, so a multi-GB file never has to fit
in RAM and there is no tokenization cost during training. uint16 is enough
because the vocabulary (8,192) is below 65,536, and halves the file size
compared with int32.
"""

from pathlib import Path

import numpy as np
import torch

DTYPE = np.uint16


def write_tokens(path: str | Path, ids) -> None:
    arr = np.asarray(ids, dtype=np.int64)
    if arr.size and (arr.min() < 0 or arr.max() > np.iinfo(DTYPE).max):
        raise ValueError("token ids do not fit in uint16")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    arr.astype(DTYPE).tofile(path)


class TokenDataset:
    """Random (x, y) windows from a token file: y is x shifted left by one.

    For a window ids[i : i + T + 1], position t of x is trained to predict
    position t of y, i.e. the next token. One window gives T training
    examples at once, which is what makes causal language modelling cheap.
    """

    def __init__(self, path: str | Path, seq_len: int):
        self.path = Path(path)
        self.tokens = np.memmap(self.path, dtype=DTYPE, mode="r")
        self.seq_len = seq_len
        if len(self.tokens) <= seq_len:
            raise ValueError(f"{self.path} has {len(self.tokens)} tokens, need more than seq_len={seq_len}")

    def __len__(self) -> int:
        return len(self.tokens)

    def batch(self, batch_size: int, generator: torch.Generator | None = None, device: str | torch.device = "cpu"):
        T = self.seq_len
        starts = torch.randint(0, len(self.tokens) - T, (batch_size,), generator=generator).tolist()
        # int64 because nn.Embedding and cross_entropy need long indices.
        rows = np.stack([self.tokens[s : s + T + 1].astype(np.int64) for s in starts])
        xy = torch.from_numpy(rows)
        x, y = xy[:, :-1], xy[:, 1:]
        if torch.device(device).type == "cuda":
            # Pinned memory + non_blocking lets the copy overlap with GPU work.
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.contiguous().to(device), y.contiguous().to(device)
