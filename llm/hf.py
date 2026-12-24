"""Load Hugging Face Llama-format checkpoints (e.g. SmolLM2) into this model.

Our module layout mirrors LlamaForCausalLM, so loading is only a renaming of
state-dict keys: no tensor is transposed or permuted. That works because

- nn.Linear stores weights as (out, in) on both sides;
- our RoPE uses the same half-split pairing (i, i + d/2) as HF Llama
  (`rope_interleaved: false`), so W_q and W_k need no row permutation;
- query heads are grouped onto KV heads the same way (repeat_interleave).
"""

import json
from pathlib import Path

import torch

from llm.config import ModelConfig
from llm.model import Transformer
from llm.safetensors import load_file

# Per-layer names: ours -> Hugging Face.
LAYER_KEYS = {
    "attn_norm.weight": "input_layernorm.weight",
    "attn.wq.weight": "self_attn.q_proj.weight",
    "attn.wk.weight": "self_attn.k_proj.weight",
    "attn.wv.weight": "self_attn.v_proj.weight",
    "attn.wo.weight": "self_attn.o_proj.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn.w_gate.weight": "mlp.gate_proj.weight",
    "ffn.w_up.weight": "mlp.up_proj.weight",
    "ffn.w_down.weight": "mlp.down_proj.weight",
}


def config_from_hf(hf: dict, max_seq_len: int | None = None) -> ModelConfig:
    if hf.get("model_type") != "llama" and "LlamaForCausalLM" not in hf.get("architectures", []):
        raise ValueError(f"not a Llama checkpoint: {hf.get('model_type')}")
    if hf.get("attention_bias") or hf.get("mlp_bias"):
        raise ValueError("biases are not supported")
    if hf.get("rope_scaling") or hf.get("rope_interleaved"):
        raise ValueError("only plain, half-split RoPE is supported")
    d, h = hf["hidden_size"], hf["num_attention_heads"]
    if hf.get("head_dim", d // h) != d // h:
        raise ValueError("head_dim must equal hidden_size / num_attention_heads")
    return ModelConfig(
        vocab_size=hf["vocab_size"],
        d_model=d,
        n_layers=hf["num_hidden_layers"],
        n_heads=h,
        n_kv_heads=hf.get("num_key_value_heads", h),
        ffn_hidden=hf["intermediate_size"],
        max_seq_len=max_seq_len or hf["max_position_embeddings"],
        rope_theta=float(hf.get("rope_theta", 10_000.0)),
        norm_eps=hf["rms_norm_eps"],
        tie_embeddings=hf.get("tie_word_embeddings", False),
    )


def key_map(cfg: ModelConfig) -> dict[str, str]:
    """Our state-dict key -> HF key, for every parameter."""
    m = {"tok_emb.weight": "model.embed_tokens.weight", "norm.weight": "model.norm.weight"}
    for i in range(cfg.n_layers):
        for ours, theirs in LAYER_KEYS.items():
            m[f"blocks.{i}.{ours}"] = f"model.layers.{i}.{theirs}"
    if not cfg.tie_embeddings:
        m["lm_head.weight"] = "lm_head.weight"
    return m


def from_hf_state_dict(hf_sd: dict[str, torch.Tensor], cfg: ModelConfig) -> dict[str, torch.Tensor]:
    hf_sd = {k: v for k, v in hf_sd.items() if not k.endswith("rotary_emb.inv_freq")}  # old checkpoints store it
    if cfg.tie_embeddings:
        hf_sd.pop("lm_head.weight", None)  # some tied checkpoints still save a copy
    m = key_map(cfg)
    missing = [theirs for theirs in m.values() if theirs not in hf_sd]
    unexpected = sorted(set(hf_sd) - set(m.values()))
    if missing or unexpected:
        raise KeyError(f"missing {missing[:5]}, unexpected {unexpected[:5]}")
    sd = {ours: hf_sd[theirs] for ours, theirs in m.items()}
    if cfg.tie_embeddings:
        sd["lm_head.weight"] = sd["tok_emb.weight"]
    return sd


def load_hf_checkpoint(model_dir: str | Path, dtype: torch.dtype = torch.float32, max_seq_len: int | None = 2048) -> Transformer:
    """Build a Transformer from a directory with config.json + model.safetensors."""
    model_dir = Path(model_dir)
    cfg = config_from_hf(json.loads((model_dir / "config.json").read_text()), max_seq_len)
    sd = from_hf_state_dict(load_file(model_dir / "model.safetensors"), cfg)
    model = Transformer(cfg)
    expected = {k: v.shape for k, v in model.state_dict().items()}
    for k, v in sd.items():
        if v.shape != expected[k]:
            raise ValueError(f"{k}: checkpoint shape {tuple(v.shape)}, model expects {tuple(expected[k])}")
    model.load_state_dict({k: v.to(dtype) for k, v in sd.items()})
    if cfg.tie_embeddings:
        assert model.lm_head.weight is model.tok_emb.weight  # load_state_dict copies into the shared tensor
    model = model.to(dtype)
    # Keep the RoPE tables in float32 even for a bf16 model: at position 2000
    # bf16 cannot even represent the angle's cos/sin to 2 decimal places.
    model.rope_cos, model.rope_sin = model.rope_cos.float(), model.rope_sin.float()
    return model.eval()
