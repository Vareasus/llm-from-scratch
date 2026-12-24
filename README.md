# llm-from-scratch

A Llama-style decoder-only language model written from scratch in PyTorch.
No `nn.MultiheadAttention`, no `nn.Transformer*`, no Hugging Face model code:
every part of the Transformer, from the tokenizer to the KV cache, is
implemented and tested here.

The project is built one component at a time. Each component lands as a
small, tested commit, and this README documents the technical decisions
behind it.

## Status

| Step | Component | Status |
|---|---|---|
| 1 | Byte-level BPE tokenizer (training, encoding, special tokens) | done |
| 2 | Model: embeddings, RMSNorm, RoPE, causal GQA attention, SwiGLU | planned |
| 3 | Training loop: AdamW, warmup + cosine, grad clipping, mixed precision, grad accumulation | planned |
| 4 | Load SmolLM2-135M weights into this code and match Hugging Face logits | planned |
| 5 | Train a ~15.7M model on TinyStories | planned |
| 6 | Inference: KV cache, temperature / top-k / top-p sampling, speed benchmark | planned |
| 7 | Ablations (√d_k scaling, RoPE, residuals), attention maps, memory accounting | planned |

## Target model

| Hyperparameter | Value |
|---|---|
| Vocabulary | 8,192 (8,191 BPE tokens + `<\|endoftext\|>`) |
| d_model | 384 |
| Layers | 8 |
| Query heads / KV heads | 6 / 2 (grouped-query attention, 3 query heads per KV head) |
| Head dim d_k | 64 |
| SwiGLU hidden size | 1,024 |
| Normalization | RMSNorm, pre-norm |
| Positional encoding | RoPE |
| Biases | none |
| Embeddings | tied (input embedding = output projection) |

### Parameter count by hand

With d = 384, H = 6 query heads, K = 2 KV heads, d_k = 64, f = 1024, V = 8192:

| Part | Formula | Parameters |
|---|---|---|
| W_q | d · H·d_k | 147,456 |
| W_k, W_v | 2 · d · K·d_k | 98,304 |
| W_o | H·d_k · d | 147,456 |
| SwiGLU (W_gate, W_up, W_down) | 3 · d · f | 1,179,648 |
| 2 × RMSNorm gain | 2 · d | 768 |
| **One block** | | **1,573,632** |
| 8 blocks | | 12,589,056 |
| Token embedding (tied with LM head) | V · d | 3,145,728 |
| Final RMSNorm | d | 384 |
| **Total** | | **15,735,168** |

GQA cuts the K/V projections from 2·d·d = 294,912 to 98,304 parameters per
layer, and shrinks the KV cache by the same factor of 3. Tying the embeddings
saves another 3.1M parameters (20% of the model). The count will be asserted
against `sum(p.numel())` once the model exists.

## Step 1: the tokenizer

Code: [`llm/tokenizer.py`](llm/tokenizer.py), tests: [`tests/test_tokenizer.py`](tests/test_tokenizer.py).

### Why byte-level BPE

The base alphabet is the 256 byte values of UTF-8. Every string, including
Turkish characters, emoji or Japanese, can be encoded, so there is no `<unk>`
token. BPE then learns merges for frequent byte sequences, so common words
end up as single tokens while rare words fall back to smaller pieces.

### Pre-tokenization

Before BPE, text is split with the GPT-4 (`cl100k_base`) regex:

```
'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+
```

Merges never cross chunk boundaries. This keeps `" dog"`, `" dog."` and
`" dog!"` sharing the token for `" dog"` instead of spending vocabulary on
every word + punctuation combination, splits English contractions (`'s`,
`'ll`), and caps number tokens at 3 digits. The leading space stays attached
to the word, which is why most tokens look like `" Lily"` rather than `"Lily"`.
`\p{L}` and `\p{N}` need the [`regex`](https://pypi.org/project/regex/) module.

### Training algorithm

A naive trainer rescans the whole corpus after every merge: O(merges × corpus).
This one uses two observations:

1. **Unique chunks.** After the regex split, the corpus is a multiset of
   chunks. TinyStories has hundreds of millions of words but only tens of
   thousands of distinct ones, so training works on `(chunk, frequency)` pairs.
2. **Incremental pair counts.** A global table `pair -> count` is built once.
   An inverted index `pair -> chunks containing it` means a merge only
   revisits the chunks that actually contain the merged pair; their old pair
   counts are subtracted and the new ones added.

Each step picks the most frequent pair; ties go to the numerically smaller
pair so that training is deterministic. A test checks that the incremental
trainer learns exactly the same merges as a naive reference that recounts
everything from scratch.

On a synthetic 50 MB corpus the trainer learns 7,935 merges in about 50 s
on one CPU core (pure Python).

### Encoding

For each chunk, the encoder repeatedly merges the adjacent pair with the
lowest merge rank (the one learned earliest) until no learned pair is left.
This is the same procedure as GPT-2 and tiktoken, and it reproduces the
segmentation the trainer arrived at. Encoded chunks are cached, since natural
text repeats the same words constantly.

### Special tokens

`<|endoftext|>` separates stories. It gets the id right after the learned
merges (8191 for the 8k tokenizer) and is matched as a whole string before the
regex split, so it is one token and never fused with neighbouring text.
`encode(text, allow_special=False)` treats it as plain text, which matters
when encoding untrusted input.

### Decoding

Decoding concatenates the bytes of each id and decodes UTF-8 with
`errors="replace"`. One token can hold part of a multi-byte character (an
emoji not seen in training is 4 separate byte tokens), so a prefix of ids is
not always valid UTF-8. During generation this shows up as `U+FFFD` until
the remaining bytes arrive, instead of crashing.

### File format

`tokenizer.save()` writes JSON with the split pattern, the merges as a list
of `[left_id, right_id]` in rank order, and the special tokens. The vocabulary
is rebuilt from the merges on load, so it cannot get out of sync with them.

## Usage

```bash
pip install -r requirements.txt
pytest -q

# download TinyStories V2 (train ~2.2 GB, valid ~22 MB) into data/tinystories/
python -m scripts.download_tinystories

# train the 8k tokenizer on the first 100 MB of the train split,
# then report bytes per token on the validation split
python -m scripts.train_tokenizer --vocab-size 8192 --max-mb 100
```

```python
from llm.tokenizer import BPETokenizer

tok = BPETokenizer.load("tokenizers/tinystories-8k.json")
ids = tok.encode("Once upon a time, there was a little dog.<|endoftext|>")
print(ids, tok.decode(ids))
```

## References

- Sennrich, Haddow, Birch. *Neural Machine Translation of Rare Words with Subword Units*, 2016 (BPE for NLP).
- Radford et al. *Language Models are Unsupervised Multitask Learners*, 2019 (GPT-2, byte-level BPE).
- Eldan, Li. *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*, 2023.
- Touvron et al. *LLaMA: Open and Efficient Foundation Language Models*, 2023.
- Ainslie et al. *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, 2023.

## License

MIT
