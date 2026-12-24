"""Byte-level BPE tokenizer, written from scratch.

The design follows GPT-2 / GPT-4 style tokenizers:

1. Text is split into chunks with a regex (words, numbers, punctuation,
   whitespace), so merges never cross chunk boundaries. "dog." and "dog!"
   then share the token for "dog".
2. Each chunk is UTF-8 encoded. The base vocabulary is the 256 byte values,
   so any string can be encoded and there is no unknown token.
3. Training repeatedly finds the most frequent adjacent pair of token ids and
   merges it into a new id, until the vocabulary reaches the target size.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

import regex

# The GPT-4 (cl100k_base) split pattern: contractions, letter runs with an
# optional leading non-letter, numbers of up to 3 digits, punctuation runs,
# and whitespace. \p{L} / \p{N} need the `regex` module, not `re`.
GPT4_SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)

Pair = tuple[int, int]


def merge_ids(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair` in `ids` with `new_id`."""
    out = []
    i = 0
    n = len(ids)
    a, b = pair
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def _pairs(ids: list[int]) -> Counter[Pair]:
    return Counter(zip(ids, ids[1:]))


class BPETokenizer:
    def __init__(self, pattern: str = GPT4_SPLIT_PATTERN):
        self.pattern = pattern
        self._split = regex.compile(pattern)
        self.merges: dict[Pair, int] = {}  # (left, right) -> merged id; id order = merge rank
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_tokens: dict[str, int] = {}
        self._cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ training
    def train(self, texts: Iterable[str], vocab_size: int, verbose: bool = False) -> None:
        """Learn `vocab_size - 256` merges from `texts`.

        Instead of re-scanning the whole corpus for every merge, training works
        on the set of *unique* chunks with their frequencies (TinyStories has
        millions of words but only tens of thousands of distinct ones) and keeps
        a global pair-count table that is updated incrementally: a merge only
        touches the chunks that contain the merged pair.
        """
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 (the byte alphabet)")
        num_merges = vocab_size - 256

        chunk_counts: Counter[str] = Counter()
        for text in texts:
            chunk_counts.update(self._split.findall(text))

        words: list[list[int]] = [list(c.encode("utf-8")) for c in chunk_counts]
        freqs: list[int] = list(chunk_counts.values())

        pair_counts: Counter[Pair] = Counter()
        where: dict[Pair, set[int]] = defaultdict(set)  # pair -> indices of words containing it
        for w, (ids, f) in enumerate(zip(words, freqs)):
            for p, c in _pairs(ids).items():
                pair_counts[p] += c * f
                where[p].add(w)

        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.special_tokens = {}
        self._cache = {}
        for k in range(num_merges):
            if not pair_counts:
                break  # every chunk is a single token; nothing left to merge
            # Most frequent pair; ties broken by the smaller pair so training is deterministic.
            best = max(pair_counts, key=lambda p: (pair_counts[p], -p[0], -p[1]))
            best_count = pair_counts[best]
            if best_count <= 0:
                break
            new_id = 256 + k
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]

            for w in where.pop(best):
                old = words[w]
                new = merge_ids(old, best, new_id)
                f = freqs[w]
                for p, c in _pairs(old).items():
                    pair_counts[p] -= c * f
                    if pair_counts[p] <= 0:
                        del pair_counts[p]
                for p, c in _pairs(new).items():
                    pair_counts[p] += c * f
                    where[p].add(w)
                words[w] = new
            pair_counts.pop(best, None)

            if verbose and (k + 1) % 500 == 0:
                print(f"merge {k + 1}/{num_merges}: {self.vocab[new_id]!r} (count {best_count})")

    def add_special_tokens(self, tokens: Iterable[str]) -> None:
        """Append special tokens (e.g. "<|endoftext|>") after the learned merges.

        Special tokens are never produced by BPE; they are matched as whole
        strings before the regex split, so "<|endoftext|>" becomes one id
        instead of the 7+ ids its characters would otherwise need.
        """
        for t in tokens:
            if t not in self.special_tokens:
                self.special_tokens[t] = len(self.vocab) + len(self.special_tokens)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_tokens)

    # ------------------------------------------------------------------ encoding
    def _encode_chunk(self, chunk: str) -> list[int]:
        """Apply merges to one regex chunk in the order they were learned.

        At each step, among all adjacent pairs, merge the one with the lowest
        rank (earliest learned). This reproduces exactly the tokenization the
        trainer arrived at, and is how tiktoken / GPT-2 encode.
        """
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge_ids(ids, pair, self.merges[pair])
        if len(self._cache) < 100_000:
            self._cache[chunk] = ids
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode text, treating special-token strings as plain text."""
        out: list[int] = []
        for chunk in self._split.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Encode text; if `allow_special`, special-token strings map to their ids."""
        if not allow_special or not self.special_tokens:
            return self.encode_ordinary(text)
        # Split on special tokens first (longest first, so overlapping names work),
        # keeping them via the capture group.
        names = sorted(self.special_tokens, key=len, reverse=True)
        special = regex.compile("(" + "|".join(regex.escape(n) for n in names) + ")")
        out: list[int] = []
        for part in special.split(text):
            if part in self.special_tokens:
                out.append(self.special_tokens[part])
            elif part:
                out.extend(self.encode_ordinary(part))
        return out

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        inverse_special = {i: t.encode("utf-8") for t, i in self.special_tokens.items()}
        parts = []
        for i in ids:
            if i in self.vocab:
                parts.append(self.vocab[i])
            elif i in inverse_special:
                parts.append(inverse_special[i])
            else:
                raise KeyError(f"unknown token id {i}")
        return b"".join(parts)

    def decode(self, ids: Iterable[int]) -> str:
        # A single id can hold part of a multi-byte UTF-8 character (e.g. half of
        # an emoji), so a slice of ids is not always valid UTF-8. "replace"
        # inserts U+FFFD there instead of raising mid-generation.
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        """Save as JSON. Merges are stored in rank order; the vocab is rebuilt on load."""
        ordered = sorted(self.merges.items(), key=lambda kv: kv[1])
        data = {
            "version": 1,
            "pattern": self.pattern,
            "merges": [[a, b] for (a, b), _ in ordered],
            "special_tokens": self.special_tokens,
        }
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != 1:
            raise ValueError(f"unsupported tokenizer file version: {data.get('version')}")
        tok = cls(pattern=data["pattern"])
        for rank, (a, b) in enumerate(data["merges"]):
            new_id = 256 + rank
            tok.merges[(a, b)] = new_id
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        tok.special_tokens = {t: int(i) for t, i in data["special_tokens"].items()}
        return tok
