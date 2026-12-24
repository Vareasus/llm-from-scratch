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


@pytest.fixture(scope="module")
def trained():
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=400)
    tok.add_special_tokens(["<|endoftext|>"])
    return tok


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Lily saw a big dog.",
        "Unseen words: zebra, quixotic, 12345678.",
        "Türkçe karakterler: çğıöşü İĞŞ, and emoji 🐶🌳 too.\n\n  tabs\tand  spaces ",
        "日本語のテキスト",
    ],
)
def test_roundtrip(trained, text):
    assert trained.decode(trained.encode(text)) == text


def test_encoding_reproduces_training_segmentation(trained):
    """Encoding a training chunk must give the sequence the trainer ended with."""
    word = " Lily"
    ids = trained.encode(word)
    assert len(ids) == 1 and trained.vocab[ids[0]] == word.encode()


def test_trained_tokenizer_compresses(trained):
    text = "".join(CORPUS[:3])
    assert len(trained.encode(text)) < len(text.encode("utf-8")) / 3


def test_special_tokens(trained):
    eot = trained.special_tokens["<|endoftext|>"]
    assert eot == len(trained.vocab)  # first id after the merges
    assert trained.vocab_size == len(trained.vocab) + 1
    ids = trained.encode("The end.<|endoftext|>Once upon")
    assert ids.count(eot) == 1
    assert trained.decode(ids) == "The end.<|endoftext|>Once upon"
    assert eot not in trained.encode("<|endoftext|>", allow_special=False)


def test_decode_partial_utf8_does_not_raise(trained):
    ids = trained.encode("🐶")
    assert len(ids) > 1  # emoji was not in the corpus, so it stays as raw bytes
    assert "\ufffd" in trained.decode(ids[:1])


def test_save_load_roundtrip(trained, tmp_path):
    path = tmp_path / "tok.json"
    trained.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.merges == trained.merges
    assert loaded.vocab == trained.vocab
    assert loaded.special_tokens == trained.special_tokens
    text = "Lily and the dog 🐶<|endoftext|>"
    assert loaded.encode(text) == trained.encode(text)
