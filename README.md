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
| 5 | Train a ~15.7M model on TinyStories: val loss 1.250 (perplexity 3.49) after 8,000 steps | done |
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

## Step 5: training on TinyStories

Code: [`scripts/prepare_data.py`](scripts/prepare_data.py), [`scripts/train.py`](scripts/train.py),
[`scripts/plot_loss.py`](scripts/plot_loss.py), [`llm/generate.py`](llm/generate.py), [`scripts/sample.py`](scripts/sample.py),
tests: [`tests/test_generate.py`](tests/test_generate.py).

The 15.7M model from step 2, trained with the loop from step 3 for 8,000
steps on one laptop GPU (RTX 4050, 6 GB). One run, no hyperparameter search.

### Data

[TinyStories V2](https://huggingface.co/datasets/roneneldan/TinyStories)
(GPT-4 generated subset): short stories with a small, child-level vocabulary,
which is what makes a model this small produce fluent text.

| | train | valid |
|---|---|---|
| Raw text | 2.23 GB | 22.5 MB |
| Stories | 2,717,495 | 27,630 |
| Tokens (with one `<\|endoftext\|>` per story) | 525,943,335 | 5,311,143 |

The tokenizer is the 8,192-entry byte-level BPE from step 1, trained in 42 s
on the first 100 MB of the train split. It compresses the validation split to
4.2 bytes per token, so a 512-token window holds about 2 KB of text. An average
story is about 820 bytes (190 tokens), so a window usually spans two or three
stories. `prepare_data.py` reads the file in bytes and splits on
the `<|endoftext|>` bytes, so a story is never cut in half at a block
boundary; the valid file starts mid-story (a quirk of the dataset), and that
fragment is kept.

### Settings

| | |
|---|---|
| Model | 15,735,168 parameters: d_model 384, 8 layers, 6 query / 2 KV heads, SwiGLU 1024, context 512 |
| Batch | 8 sequences × 16 accumulation steps × 512 tokens = 65,536 tokens per step |
| Steps | 8,000 → 524M tokens, 0.997 epochs (each token seen about once) |
| LR | warmup 500 steps to 1e-3, cosine to 1e-4 |
| AdamW | β = (0.9, 0.95), weight decay 0.1, gradient clip 1.0 |
| Precision | bf16 autocast, float32 weights and optimizer state, TF32 matmuls |
| Evaluation | every 250 steps on 50 fixed validation batches (205k tokens) |
| Command | `python -m scripts.train --max-steps 8000` |

8,000 steps rather than the default 10,000 keep training just under one
epoch. Windows are sampled at random, so some text is seen twice and some not
at all, but the model never trains on the same data many times, and the
validation loss measures generalization rather than memorization.

### Loss curve

![Train and validation loss on a log scale, falling from 9 to 1.25 over 8,000 steps, and the learning-rate schedule](docs/loss_curve.png)

`python -m scripts.plot_loss --resumed-at 440` draws this from
`runs/tinystories-15m/log.jsonl`.

| Step | Tokens | Val loss | Val perplexity |
|---|---|---|---|
| 0 | 0 | 9.09 (expected at init) | 8,850 |
| 250 | 16M | 2.693 | 14.8 |
| 500 | 33M | 2.014 | 7.49 |
| 1,000 | 66M | 1.666 | 5.29 |
| 2,000 | 131M | 1.496 | 4.46 |
| 4,000 | 262M | 1.359 | 3.89 |
| 6,000 | 393M | 1.287 | 3.62 |
| 8,000 | 524M | **1.250** | **3.49** |

What the curve shows:

- **Most of the learning happens early.** Loss falls from 9.0 to 2.0 in the
  first 500 steps (6% of training) and then slowly. Validation loss dropped
  by 1.09 between steps 250 and 1,250 but only 0.013 over the last 1,000
  steps, where the LR is near its floor. Val loss went under 2.0 at step 750,
  under 1.5 at step 2,000 and under 1.3 at step 5,750.
- **No overfitting.** Averaged over the last 250 steps, train loss is 1.239
  and val loss 1.250. With less than one epoch, the train loss is measured
  on text the model has not seen yet either, so the two curves can only part
  if the validation split differs from the training split, and it barely does.
  The val loss improved at every one of the 32 evaluations, so `best.pt`
  is the final checkpoint.
- **Training was stable.** After the first 100 steps the gradient norm
  (measured before clipping) never exceeded 1.85. It was about 0.33 at
  steps 1,000–2,000 and 0.29 over the last 500 steps. Clipping at 1.0
  acted during warmup (up to step 440) and once more, at step 1,300. There were no loss spikes and no NaNs.
- **What 1.25 means.** Perplexity 3.49: on average the model is as unsure
  as a uniform choice among 3.5 tokens, starting from 8,192. At 4.2 bytes
  per token that is about 0.43 bits per byte of text.

### Time and throughput

| | |
|---|---|
| Throughput | 38.3k tokens/s median (33.0k–39.0k) |
| Pure training time | 3.8 h for 8,000 steps, from the logged throughput |
| Peak GPU memory | about 2 GB of 6 GB |
| Compute | 6·N·D ≈ 6 × 15.7M × 524M ≈ 5 × 10¹⁶ FLOPs, about 3.6 TFLOP/s sustained |

3.6 TFLOP/s is a small fraction of what the GPU reaches on one large bf16
matmul (23.5 TFLOP/s measured). At d_model 384 the matrices are small, so
kernel launch overhead, the explicit attention (a B·H·T·T score matrix,
no fused attention kernel) and elementwise ops like RMSNorm and RoPE take a
large share of the time. `torch.compile` and fused attention are the obvious
speed-ups, but they would hide the parts this project is meant to show.

### Interruption and resume

The run did not go in one piece, and both problems ended up as fixes in
the training code:

1. **Throttling.** On the first start the GPU sat at 210 MHz instead of
   ~2.5 GHz. The driver reported "SW thermal slowdown" and "SW power cap" at
   48 °C with an implausible ~90 W power reading. Stopping the process
   cleared it, and a restart ran at full clock. The same flags (0x24 in
   `nvidia-smi`) made the first sampling run (see Samples) about 10× slower.
   If a run is much slower than its first steps, check
   `nvidia-smi --query-gpu=clocks.sm,clocks_throttle_reasons.active --format=csv`.
   Stopping that stalled run also showed a bug: a second Ctrl+C during the
   checkpoint write left only a partial `last.tmp`. SIGINT is now ignored
   while the checkpoint is saved (commit `54ef0a8`).
2. **Stopped at step 440 with Ctrl+C** because of fan noise; the checkpoint
   was written intact. `--resume` then failed on the GPU: `torch.load(map_location="cuda")` had
   moved the saved state of the CPU data-sampling generator to the GPU, and
   `Generator.set_state` only accepts a CPU tensor. It is moved back with
   `.cpu()` now, and a CUDA test covers it (commit `731accc`).

After the fix the run resumed at step 440 and continued to 8,000 with no
visible seam in the curve (dotted line). Resume restores model, optimizer
moments, step (and with it the LR) and the RNG state that picks the
training windows. On CPU, a test checks that a resumed run reproduces the
uninterrupted run's losses exactly.

### Samples

`python -m scripts.sample --out docs/samples.md` generates one story per
prompt from `best.pt`, with temperature 0.8, top-k 50 and seed 1337. Each
story starts after `<|endoftext|>`, as in training, and ends when the model
emits `<|endoftext|>` itself. All five did, after 108 to 324 tokens. All of
them: [`docs/samples.md`](docs/samples.md).

With no prompt at all:

> Once upon a time, there was a little boy named Tim. Tim was very impatient.
> He wanted to play outside, but it was raining. His mom said, "We will go to
> the park when the rain stops."
>
> At the park, Tim saw a big slide. He was so happy! He ran and climbed up the
> slide. He slid down fast and laughed. Then, he climbed to the top of the
> slide. Tim felt so proud.
>
> He got off the slide and ran back to his mom. "Look, Mom! I did it!" Tim
> said. His mom smiled and said, "Good job, Tim! You were patient and didn't
> give up." They went home, and Tim told all his friends about the slide.

Prompt **"One day, a girl named Mia found a strange key"**:

> **One day, a girl named Mia found a strange key.** She showed it to her friend,
> Tom. Tom said, "What is that?"
>
> Mia did not know. She decided to look for what the key could open. She
> looked under her bed, in her toy box, and behind her couch. But she could
> not find it.
>
> Then, Mia saw her dog, Max, with the key in his mouth. She was brave, so she
> took the key out. Mia said, "Thank you, Max!" She put the key in her pocket
> and went to play with Tom.

**What works.** Grammar and spelling are essentially perfect. Dialogue is
punctuated correctly. Names stay consistent within a story (Tim, Mia, Max,
Tom). Stories have a beginning, a problem and an ending, often with a moral
in the TinyStories style ("You were patient and didn't give up"). The model
also picks up the prompt's premise, such as a lost key that gets searched
for or a sad dog that gets comforted.

**What doesn't.** Logic and world knowledge are weak, and coherence decays
over longer stories:

- The sad dog "looked at his big screen".
- In the 324-token park story, a man already inside the van "came out of the
  van", and the children end up having "lost their house and their van",
  which nothing in the story explains.
- In the first sample, Tim is praised for being patient, although the story
  never shows him waiting.
- Mia searches for what the key opens, then finds the key itself in her
  dog's mouth, although she was holding it; what it opens is never answered.

This is the ordering the TinyStories paper reports: grammar appears first,
even in models of a few million parameters, while consistency and reasoning
need larger models.

Generation here reruns the whole context for every new token (no KV cache)
and reaches 77–103 tokens/s on the GPU. Step 6 adds the cache and measures
the difference.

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
python -m scripts.train --max-steps 8000                      # the run in step 5 (~4 h on an RTX 4050)
python -m scripts.train --max-steps 8000 --resume             # continue runs/tinystories-15m/last.pt

# step 5 results: loss curve and sample stories (plotting needs matplotlib)
python -m scripts.plot_loss --resumed-at 440                  # -> docs/loss_curve.png
python -m scripts.sample --out docs/samples.md                # fixed prompt set
python -m scripts.sample --prompt "Once upon a time" --n 3 --temperature 1.0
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
