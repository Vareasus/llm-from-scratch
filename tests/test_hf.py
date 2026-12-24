import json
import struct

import pytest
import torch

from llm.config import ModelConfig
from llm.hf import config_from_hf, from_hf_state_dict, key_map, load_hf_checkpoint
from llm.model import Transformer
from llm.safetensors import load_file, save_file

SMOLLM2_135M = {
    "architectures": ["LlamaForCausalLM"], "attention_bias": False, "hidden_size": 576, "intermediate_size": 1536,
    "max_position_embeddings": 8192, "model_type": "llama", "num_attention_heads": 9, "num_hidden_layers": 30,
    "num_key_value_heads": 3, "rms_norm_eps": 1e-05, "rope_interleaved": False, "rope_scaling": None,
    "rope_theta": 100000, "tie_word_embeddings": True, "vocab_size": 49152,
}
TINY_HF = SMOLLM2_135M | {"hidden_size": 48, "intermediate_size": 96, "num_attention_heads": 6, "num_key_value_heads": 2,
                          "num_hidden_layers": 2, "vocab_size": 64, "max_position_embeddings": 32}


def test_safetensors_roundtrip(tmp_path):
    tensors = {
        "a": torch.randn(3, 4),
        "b": torch.randn(5).to(torch.bfloat16),
        "c": torch.arange(7, dtype=torch.int64),
        "d": torch.randn(2, 2, 2).half(),
        "scalar": torch.tensor(3.5),
        "empty": torch.empty(0, 4),
    }
    save_file(tensors, tmp_path / "t.safetensors")
    back = load_file(tmp_path / "t.safetensors")
    assert back.keys() == tensors.keys()
    for k in tensors:
        assert back[k].dtype == tensors[k].dtype and back[k].shape == tensors[k].shape
        torch.testing.assert_close(back[k], tensors[k])


def test_safetensors_layout(tmp_path):
    save_file({"w": torch.tensor([1.0, 2.0])}, tmp_path / "t.safetensors")
    raw = (tmp_path / "t.safetensors").read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + n])
    assert header == {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}
    assert (8 + n) % 8 == 0
    assert raw[8 + n :] == struct.pack("<2f", 1.0, 2.0)


def test_smollm2_config_and_parameter_count():
    cfg = config_from_hf(SMOLLM2_135M)
    assert (cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim) == (576, 30, 9, 3, 64)
    assert cfg.rope_theta == 100_000.0 and cfg.tie_embeddings
    assert cfg.param_count()["total"] == 134_515_008  # the "135M" in SmolLM2-135M


@pytest.mark.parametrize("bad", [{"rope_interleaved": True}, {"attention_bias": True}, {"rope_scaling": {"type": "linear"}},
                                 {"model_type": "gpt2", "architectures": ["GPT2LMHeadModel"]}])
def test_unsupported_configs_are_rejected(bad):
    with pytest.raises(ValueError):
        config_from_hf(SMOLLM2_135M | bad)


def to_hf(model: Transformer) -> dict[str, torch.Tensor]:
    sd = model.state_dict()
    return {theirs: sd[ours].clone() for ours, theirs in key_map(model.cfg).items()}


@pytest.mark.parametrize("tied", [True, False])
def test_hf_checkpoint_roundtrip_gives_identical_logits(tmp_path, tied):
    hf_cfg = TINY_HF | {"tie_word_embeddings": tied}
    src = Transformer(config_from_hf(hf_cfg))
    (tmp_path / "config.json").write_text(json.dumps(hf_cfg))
    save_file(to_hf(src), tmp_path / "model.safetensors")

    loaded = load_hf_checkpoint(tmp_path, max_seq_len=None)
    assert (loaded.lm_head.weight is loaded.tok_emb.weight) == tied
    ids = torch.randint(0, 64, (2, 10))
    torch.testing.assert_close(loaded(ids), src.eval()(ids), atol=0, rtol=0)


def test_bf16_load_keeps_rope_tables_in_float32(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(TINY_HF))
    save_file(to_hf(Transformer(config_from_hf(TINY_HF))), tmp_path / "model.safetensors")
    m = load_hf_checkpoint(tmp_path, dtype=torch.bfloat16)
    assert m.tok_emb.weight.dtype == torch.bfloat16
    assert m.rope_cos.dtype == m.rope_sin.dtype == torch.float32


def test_missing_and_unexpected_keys_are_reported():
    cfg = config_from_hf(TINY_HF)
    sd = to_hf(Transformer(cfg))
    with pytest.raises(KeyError, match="missing"):
        from_hf_state_dict({k: v for k, v in sd.items() if "layers.1.mlp" not in k}, cfg)
    with pytest.raises(KeyError, match="unexpected"):
        from_hf_state_dict(sd | {"model.layers.0.self_attn.q_proj.bias": torch.zeros(48)}, cfg)
    # Tied checkpoints that still store lm_head, and old ones with inv_freq, load fine.
    extra = {"lm_head.weight": sd["model.embed_tokens.weight"], "model.layers.0.self_attn.rotary_emb.inv_freq": torch.zeros(4)}
    assert "lm_head.weight" in from_hf_state_dict(sd | extra, cfg)


def test_matches_transformers_llama_on_random_weights():
    """The reference check: same random weights in HF's LlamaForCausalLM and in ours."""
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    hf_cfg = transformers.LlamaConfig(**{k: v for k, v in TINY_HF.items() if k not in ("architectures", "model_type", "rope_interleaved")})
    ref = transformers.LlamaForCausalLM(hf_cfg).eval()
    ours = Transformer(config_from_hf(TINY_HF))
    ours.load_state_dict(from_hf_state_dict(ref.state_dict(), ours.cfg))
    ids = torch.randint(0, 64, (2, 20))
    with torch.no_grad():
        torch.testing.assert_close(ours.eval()(ids), ref(ids).logits, atol=1e-5, rtol=1e-4)
