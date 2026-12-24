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

from collections import Counter, defaultdict
from collections.abc import Iterable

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

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)
