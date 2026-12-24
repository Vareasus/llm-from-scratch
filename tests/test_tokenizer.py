from collections import Counter

import pytest

from llm.tokenizer import BPETokenizer, merge_ids

CORPUS = [
    "Once upon a time, there was a little girl named Lily. She loved to play outside.\n",
    "One day, Lily saw a big dog in the park. The dog was happy and wagged its tail.\n",
    "Lily and the dog played all day. They were best friends!\n",
] * 20


def naive_train(tok: BPETokenizer, texts, vocab_size):
    """Reference trainer: recount every pair from scratch after each merge."""
    words = Counter()
    for t in texts:
        words.update(tok._split.findall(t))
    seqs = {w: list(w.encode("utf-8")) for w in words}
    merges = {}
    for k in range(vocab_size - 256):
        counts = Counter()
        for w, ids in seqs.items():
            for p in zip(ids, ids[1:]):
                counts[p] += words[w]
        if not counts:
            break
        best = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
        merges[best] = 256 + k
        seqs = {w: merge_ids(ids, best, 256 + k) for w, ids in seqs.items()}
    return merges


def test_merge_ids_non_overlapping():
    assert merge_ids([1, 1, 1, 2], (1, 1), 9) == [9, 1, 2]
    assert merge_ids([1, 2, 1, 2], (1, 2), 9) == [9, 9]
    assert merge_ids([], (1, 2), 9) == []


def test_first_merge_is_most_frequent_pair():
    tok = BPETokenizer(pattern=r".+")  # no pre-splitting, one chunk per text
    tok.train(["aaabdaaabac"], vocab_size=257)
    assert tok.merges == {(ord("a"), ord("a")): 256}
    assert tok.vocab[256] == b"aa"


def test_incremental_training_matches_naive_reference():
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=400)
    assert tok.merges == naive_train(BPETokenizer(), CORPUS, 400)


def test_vocab_entries_are_concatenations_of_their_parents():
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=350)
    for (a, b), idx in tok.merges.items():
        assert tok.vocab[idx] == tok.vocab[a] + tok.vocab[b]
        assert a < idx and b < idx


def test_training_stops_when_nothing_is_left_to_merge():
    tok = BPETokenizer()
    tok.train(["ab ab ab"], vocab_size=10_000)
    assert tok.vocab_size < 10_000


def test_vocab_size_below_byte_alphabet_is_rejected():
    with pytest.raises(ValueError):
        BPETokenizer().train(["x"], vocab_size=100)
