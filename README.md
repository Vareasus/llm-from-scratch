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
| 2 | Model: embeddings, RMSNorm, RoPE, causal GQA attention, SwiGLU | done |
| 3 | Training loop: AdamW, warmup + cosine, grad clipping, mixed precision, grad accumulation | done |
| 4 | Load SmolLM2-135M weights into this code and match Hugging Face logits | done |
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
saves another 3.1M parameters (20% of the model). `ModelConfig.param_count()`
implements this table, and a test asserts it equals `sum(p.numel())` of the
real model, per sublayer and in total.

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

## Step 2: the model

Code: [`llm/model.py`](llm/model.py), [`llm/config.py`](llm/config.py), tests: [`tests/test_model.py`](tests/test_model.py).

The only `torch.nn` building blocks used are `nn.Linear`, `nn.Embedding` and
`nn.Parameter`. Attention, normalization, positional encoding and the
feed-forward network are written out with tensor ops.

### Forward pass

```
idx (B, T) token ids
  └─ tok_emb                                  (B, T, D)    no position embedding
  └─ 8 × Block:
        h = x + Attention(RMSNorm(x))         pre-norm, residual
        x = h + SwiGLU(RMSNorm(h))
  └─ RMSNorm                                  (B, T, D)
  └─ lm_head (= tok_embᵀ, tied)               (B, T, V)    next-token logits
```

### Attention, shape by shape

With H = 6 query heads, K = 2 KV heads, d = d_k = 64:

| Step | Operation | Shape |
|---|---|---|
| project | `q = W_q x`, `k = W_k x`, `v = W_v x` | (B,T,384), (B,T,128), (B,T,128) |
| split heads | view + transpose | q (B,6,T,64), k, v (B,2,T,64) |
| RoPE | rotate q and k by position (v is not rotated) | unchanged |
| GQA | `repeat_interleave` k, v: query heads 0-2 read KV head 0, 3-5 read KV head 1 | k, v (B,6,T,64) |
| scores | `q kᵀ / √d_k` | (B,6,T,T) |
| causal mask | `-inf` where key position > query position | (B,6,T,T) |
| softmax | over keys, in float32 | (B,6,T,T), rows sum to 1 |
| mix values | `probs @ v` | (B,6,T,64) |
| merge heads | transpose + reshape (concatenation) | (B,T,384) |
| output | `W_o` | (B,T,384) |

**Why divide by √d_k.** If the entries of q and k are independent with unit
variance, q·k is a sum of d_k such products and has variance d_k. Dividing by
√d_k brings the logits back to unit variance. Without it, at d_k = 64 the
logits have standard deviation 8, the softmax becomes nearly one-hot, and its
gradient is close to zero almost everywhere. (Step 7 measures this.)

**Causal mask.** Setting the logits above the diagonal to `-inf` makes their
softmax weight exactly 0, so position t only sees positions 0..t. This is what
lets one forward pass train all T next-token predictions at once. A test
changes future tokens and checks that earlier outputs do not move.

**GQA.** K/V heads are shared by groups of query heads. This cuts W_k and W_v
from 384×384 to 128×384 each and makes the KV cache 3× smaller during
generation. With K = H it is standard multi-head attention, with K = 1 it is
multi-query attention; the test suite checks every K in {1, 2, 3, 6} against
`F.scaled_dot_product_attention` as a reference.

### RoPE

Rotary embeddings encode position by rotating each pair of dimensions
(x_i, x_{i+d/2}) of q and k by the angle m·θ^(−2i/d) at position m (θ = 10,000).
Because rotations compose, the score ⟨R_m q, R_n k⟩ = ⟨q, R_{n−m} k⟩ depends only
on the relative offset n − m. There are no learned position parameters, and
nothing is added to the residual stream.

The pairing is the "half split" one used by Hugging Face Llama checkpoints
(dimension i pairs with i + d/2), not adjacent pairs (2i, 2i+1). Both are the
same math, but matching the checkpoint layout means SmolLM2 weights (step 4)
load without permuting W_q and W_k. Tests check RoPE against an explicit
complex-number rotation, norm preservation, and the relative-position property.

### RMSNorm

`y = x / sqrt(mean(x²) + ε) · g`. No mean subtraction and no bias, only a
learned per-channel gain. It is cheaper than LayerNorm and works as well in
practice. The statistic is computed in float32 even when activations are bf16.

### SwiGLU

`FFN(x) = W_down(silu(W_gate x) ⊙ W_up x)`. The gate multiplies each hidden
unit, which consistently beats a plain GELU MLP at equal parameter count.
Three matrices instead of two, so the hidden size is 1024 ≈ 8/3 · 384 instead
of 4 · 384.

### Pre-norm and residuals

Each sublayer reads a normalized copy of the residual stream and adds its
output back. The residual stream itself is never normalized until the final
RMSNorm, so there is an identity path from the embeddings to the logits for
gradients to flow through.

### Initialization

All weights start at N(0, 0.02). The two matrices that write into the
residual stream in each block, W_o and W_down, use std 0.02/√(2·n_layers):
16 such additions would otherwise grow the residual variance with depth. A
test checks that the loss at initialization is ln(8192) + σ²/2 ≈ 9.09: the
uniform-prediction loss ln(8192) ≈ 9.01, plus a small term because each
initial logit is h·e_v with |h|² = 384 (after RMSNorm) and e_v ~ N(0, 0.02²),
so the logits have variance σ² = 384 · 0.02² ≈ 0.15. Another test overfits one sequence to near zero
loss as a sanity check that the whole graph trains.

## Step 3: the training loop

Code: [`llm/optim.py`](llm/optim.py), [`llm/data.py`](llm/data.py), [`llm/train.py`](llm/train.py),
tests: [`tests/test_optim.py`](tests/test_optim.py), [`tests/test_data.py`](tests/test_data.py), [`tests/test_train.py`](tests/test_train.py).

### Data

`scripts/prepare_data.py` tokenizes each split once, with a process pool, into a
flat `uint16` file (the 8,192-token vocabulary fits in 16 bits), with
`<|endoftext|>` after every story. Training reads random windows of T + 1
tokens through `np.memmap`: x is the first T, y the last T, so one window
gives T next-token examples and the 2.2 GB corpus never has to fit in RAM.

### Optimizer and schedule

| Setting | Value | Why |
|---|---|---|
| Optimizer | AdamW, β = (0.9, 0.95) | decoupled weight decay; β₂ = 0.95 adapts faster than 0.999, the usual Transformer choice |
| Weight decay | 0.1 on matrices, 0 on RMSNorm gains | decaying a norm gain only shrinks activations |
| LR | linear warmup 500 steps to 1e-3, cosine to 1e-4 | Adam's moment estimates are empty at the start; cosine ends training at a low LR |
| Gradient clipping | global L2 norm 1.0 | one bad batch cannot throw the weights far away |
| Batch | 8 sequences × 16 accumulation steps × 512 tokens = 65,536 tokens/step | see below |

### Mixed precision and gradient accumulation

On CUDA, matmuls run under `torch.autocast` in bf16 while weights and
optimizer state stay float32, so small updates are not rounded away. The loss
and the softmax are computed in float32. bf16 has float32's exponent range and
needs no loss scaling; `--dtype fp16` turns on `GradScaler` for GPUs without
bf16.

Each micro-batch loss is divided by the number of accumulation steps before
`backward()`, so the summed gradient equals the gradient of the mean loss over
the whole 65k-token batch (a test checks this against one large batch). The
micro-batch size is a memory decision only: the attention in this code stores
a B·H·T·T score matrix per layer, and on a 6 GB RTX 4050 laptop GPU:

| Micro-batch × accumulation | Peak memory | Throughput |
|---|---|---|
| 32 × 2 | 7.2 GB (spills into shared memory) | 6k tokens/s |
| 16 × 8 | 3.7 GB | 26k tokens/s |
| 8 × 16 | 2.0 GB | 28k tokens/s |

### Logging, evaluation and checkpoints

Every `--log-interval` steps the terminal shows step, epoch (tokens seen /
tokens in the train file), loss, LR, gradient norm, throughput and ETA, and
the same values are appended to `runs/<run>/log.jsonl`. Validation loss is
measured on a fixed set of batches so successive evaluations are comparable.
`last.pt` holds model, optimizer, scaler, step and the data-sampling RNG
state; `best.pt` is the checkpoint with the lowest validation loss. Ctrl+C
saves `last.pt`, and a test checks that interrupting and resuming with
`--resume` reproduces the losses of an uninterrupted run.

## Step 4: loading SmolLM2-135M

Code: [`llm/safetensors.py`](llm/safetensors.py), [`llm/hf.py`](llm/hf.py), [`scripts/compare_hf.py`](scripts/compare_hf.py),
tests: [`tests/test_hf.py`](tests/test_hf.py).

Before training anything, this step checks the architecture against a model
whose output is known. [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
is a Llama-style model with the same building blocks: RMSNorm, half-split RoPE,
GQA (9 query heads, 3 KV heads), SwiGLU, no biases, tied embeddings. Its
config maps one-to-one onto `ModelConfig` (d_model 576, 30 layers, FFN 1536,
vocabulary 49,152, θ = 100,000), and `ModelConfig.param_count()` gives
134,515,008 for it, the "135M" in its name.

**No conversion of tensors.** Loading is only a renaming of state-dict keys
(`model.layers.{i}.self_attn.q_proj.weight` → `blocks.{i}.attn.wq.weight`, ...).
Nothing is transposed or permuted, because `nn.Linear` stores (out, in) on
both sides, the RoPE pairing is the same, and query heads map onto KV heads
in the same order. Missing or unexpected keys and shape mismatches raise an
error instead of loading silently.

**safetensors from scratch.** The checkpoint format is an 8-byte header
length, a JSON table of `{name: dtype, shape, byte offsets}`, then raw
little-endian bytes. `llm/safetensors.py` reads and writes it with `struct`,
`json` and `torch.frombuffer` (40 lines). Unlike a pickle, loading it cannot
run code.

**Result** (`python -m scripts.compare_hf`, float32, same 11-token prompt in
our model and in `transformers`' `LlamaForCausalLM`):

| | GPU (RTX 4050) | CPU |
|---|---|---|
| Parameters | 134,515,008 / 134,515,008 | |
| Max \|logit difference\| | 2.7e-5 | 4.5e-5 |
| Mean \|logit difference\| | 3.8e-6 | |
| Same top-1 token | 100% of positions | 100% |

Logits are about 28 in magnitude, so the difference is floating-point
rounding (different matmul and softmax orderings), not a modelling error.
Greedy decoding from our code:

> Once upon a time, there was a little robot who lived in a big house. The
> house was so big that it took up all the room inside. The robot had a big
> brain, which was very

The test suite does the same check without downloading anything: it builds a
small random `LlamaForCausalLM`, loads its weights into our model and
compares logits (tolerance 1e-5). CI installs `transformers` for that test
only; the model code itself does not depend on it.

## Usage

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -q

# download TinyStories V2 (train ~2.2 GB, valid ~22 MB) into data/tinystories/
python -m scripts.download_tinystories

# train the 8k tokenizer on the first 100 MB of the train split,
# then report bytes per token on the validation split
python -m scripts.train_tokenizer --vocab-size 8192 --max-mb 100

# step 4: load SmolLM2-135M into our code and compare with Hugging Face
pip install transformers
python -m scripts.download_smollm2      # ~270 MB into checkpoints/SmolLM2-135M/
python -m scripts.compare_hf

# tokenize train and valid into data/tinystories/{train,valid}.bin
python -m scripts.prepare_data

# train; progress prints every 10 steps, Ctrl+C saves a checkpoint
python -m scripts.train --max-steps 200 --eval-interval 50   # short smoke run
python -m scripts.train                                       # full run
python -m scripts.train --resume                              # continue runs/tinystories-15m/last.pt
```

For the GPU, install a CUDA build of PyTorch, e.g.
`pip install torch --index-url https://download.pytorch.org/whl/cu132`;
`python -c "import torch; print(torch.cuda.is_available())"` should print `True`.

```python
from llm.tokenizer import BPETokenizer

tok = BPETokenizer.load("tokenizers/tinystories-8k.json")
ids = tok.encode("Once upon a time, there was a little dog.<|endoftext|>")
print(ids, tok.decode(ids))
```

```python
import torch
from llm.config import ModelConfig
from llm.model import Transformer

model = Transformer(ModelConfig())
print(model.num_params())                 # 15735168
logits = model(torch.tensor([ids]))       # (1, T, 8192)
```

## References

- Sennrich, Haddow, Birch. *Neural Machine Translation of Rare Words with Subword Units*, 2016 (BPE for NLP).
- Radford et al. *Language Models are Unsupervised Multitask Learners*, 2019 (GPT-2, byte-level BPE).
- Eldan, Li. *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*, 2023.
- Touvron et al. *LLaMA: Open and Efficient Foundation Language Models*, 2023.
- Vaswani et al. *Attention Is All You Need*, 2017.
- Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding*, 2021.
- Zhang, Sennrich. *Root Mean Square Layer Normalization*, 2019.
- Shazeer. *GLU Variants Improve Transformer*, 2020.
- Press, Wolf. *Using the Output Embedding to Improve Language Models*, 2017.
- Loshchilov, Hutter. *Decoupled Weight Decay Regularization*, 2019 (AdamW).
- Allal et al. *SmolLM2: When Smol Goes Big*, 2025.
- Ainslie et al. *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, 2023.

## License

MIT
