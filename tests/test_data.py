import numpy as np
import pytest
import torch

from llm.data import TokenDataset, write_tokens
from llm.tokenizer import BPETokenizer
from scripts.prepare_data import EOT, story_batches, tokenize_split


def test_write_and_read_roundtrip(tmp_path):
    ids = [0, 1, 8191, 65535, 42]
    write_tokens(tmp_path / "t.bin", ids)
    assert np.fromfile(tmp_path / "t.bin", dtype=np.uint16).tolist() == ids


def test_write_rejects_ids_out_of_range(tmp_path):
    with pytest.raises(ValueError):
        write_tokens(tmp_path / "t.bin", [65536])


def test_batch_targets_are_inputs_shifted_by_one(tmp_path):
    write_tokens(tmp_path / "t.bin", range(1000))
    ds = TokenDataset(tmp_path / "t.bin", seq_len=16)
    x, y = ds.batch(8, torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (8, 16)
    assert x.dtype == y.dtype == torch.int64
    torch.testing.assert_close(y[:, :-1], x[:, 1:])
    torch.testing.assert_close(x[:, 1:] - x[:, :-1], torch.ones(8, 15, dtype=torch.int64))  # contiguous windows
    assert int(y.max()) < 1000


def test_batch_is_reproducible_with_a_seed(tmp_path):
    write_tokens(tmp_path / "t.bin", range(1000))
    ds = TokenDataset(tmp_path / "t.bin", seq_len=8)
    a = ds.batch(4, torch.Generator().manual_seed(1))
    b = ds.batch(4, torch.Generator().manual_seed(1))
    torch.testing.assert_close(a, b)


def test_dataset_shorter_than_window_is_rejected(tmp_path):
    write_tokens(tmp_path / "t.bin", range(8))
    with pytest.raises(ValueError):
        TokenDataset(tmp_path / "t.bin", seq_len=8)


def test_story_batches_handles_separators_across_blocks(tmp_path):
    stories = [f"Story number {i} with ğüşçö." for i in range(50)]
    path = tmp_path / "s.txt"
    path.write_text("".join(s + EOT for s in stories), encoding="utf-8")
    got = [s for batch in story_batches(path, None, block_bytes=37) for s in batch]
    assert got == stories


def test_story_batches_respects_max_bytes(tmp_path):
    path = tmp_path / "s.txt"
    path.write_bytes(("a" * 10 + EOT).encode() * 100)
    got = [s for batch in story_batches(path, 2 * (10 + len(EOT)), block_bytes=7) for s in batch]
    assert got == ["a" * 10, "a" * 10]


def test_tokenize_split_matches_direct_encoding(tmp_path):
    stories = ["Once upon a time there was a cat.", "The dog ran fast.", "Lily liked the sun."] * 5
    tok = BPETokenizer()
    tok.train(stories, vocab_size=300)
    tok.add_special_tokens([EOT])
    tok.save(tmp_path / "tok.json")
    src = tmp_path / "s.txt"
    src.write_text("".join(s + EOT for s in stories), encoding="utf-8")

    n = tokenize_split(src, tmp_path / "out.bin", str(tmp_path / "tok.json"), None, workers=2)
    expected = [i for s in stories for i in tok.encode_ordinary(s) + [tok.special_tokens[EOT]]]
    assert np.fromfile(tmp_path / "out.bin", dtype=np.uint16).tolist() == expected
    assert n == len(expected)
