"""The supported Qwen decoders and their defaults, without downloading weights."""

import json
from dataclasses import replace

import pytest
import torch
from nanosgl.config import Config, ModelConfig, parse_args
from nanosgl.distributed import DistributedInfo
from nanosgl.utils import load_eos_token_ids
from transformers import AutoConfig, Qwen3_5Config, Qwen3MoeConfig
from transformers.models.auto.modeling_auto import (
    MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
    MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES,
)


@pytest.fixture
def qwen_config():
    """Relevant fields from snapshot 37561816, including nested RoPE and EOS."""
    return Qwen3_5Config(
        architectures=["Qwen3_5ForConditionalGeneration"],
        text_config={
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "vocab_size": 248320,
            "num_hidden_layers": 64,
            "full_attention_interval": 4,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 16,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "attn_output_gate": True,
            "attention_bias": False,
            "mamba_ssm_dtype": "float32",
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "max_position_embeddings": 262144,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {
                "rope_theta": 10_000_000,
                "rope_type": "default",
                "partial_rotary_factor": 0.25,
                "mrope_section": [11, 11, 10],
            },
            "eos_token_id": 248044,
            "dtype": "bfloat16",
        },
    )


@pytest.mark.parametrize("model_type", ["llama", "mistral", "mistral3", "qwen2", "qwen3"])
def test_reject_retired_decoders(model_type):
    """Retired checkpoints fail at config parsing, before any weights are allocated."""
    architectures = MODEL_FOR_CAUSAL_LM_MAPPING_NAMES | MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
    config = AutoConfig.for_model(model_type, architectures=[architectures[model_type]])
    with pytest.raises(ValueError, match="Unsupported model architecture"):
        ModelConfig.from_hf(config)


def test_moe_defaults(tmp_path):
    """The routed model has full attention on every layer and can reuse KV prefixes."""
    config = Qwen3MoeConfig(
        architectures=["Qwen3MoeForCausalLM"], head_dim=128, rope_theta=1_000_000
    )
    config.save_pretrained(tmp_path)
    engine = Config(str(tmp_path)).resolve_model_defaults()
    model = engine.model_config
    assert engine.cache_type == "radix"
    assert not model.is_qwen3_5 and model.vision_config is None
    assert (model.num_experts, model.num_experts_per_tok) == (128, 8)
    assert (model.rotary_dim, model.rope_theta) == (128, 1_000_000)

    # Only the expert width is sharded in a routed layer.
    config.moe_intermediate_size = 129
    config.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="parallel layout"):
        Config(str(tmp_path), tp_info=DistributedInfo(0, 2)).resolve_model_defaults()


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("hidden_act", "gelu", "activation"),
        ("attention_bias", True, "bias-free"),
        ("mlp_only_layers", [0], "routed experts"),
        ("decoder_sparse_step", 2, "routed experts"),
        ("num_experts_per_tok", 129, "routed experts"),
        ("num_key_value_heads", 3, "query/KV"),
        ("sliding_window", 8, "Sliding-window"),
        ("rope_parameters", {"rope_type": "yarn", "rope_theta": 10_000}, "default RoPE"),
    ],
)
def test_reject_incompatible_moe_settings(field, value, message):
    config = Qwen3MoeConfig(architectures=["Qwen3MoeForCausalLM"])
    setattr(config, field, value)
    with pytest.raises(ValueError, match=message):
        ModelConfig.from_hf(config)


def test_text_geometry_and_stop_ids(qwen_config, tmp_path):
    """Generation settings supplement the text tower even when the outer EOS is absent."""
    model_config = ModelConfig.from_hf(qwen_config)
    assert model_config.is_qwen3_5
    assert (
        model_config.layer_types
        == ("linear_attention", "linear_attention", "linear_attention", "full_attention") * 16
    )
    assert model_config.num_qo_heads * model_config.head_dim == 6144 != model_config.hidden_size
    assert (model_config.rope_theta, model_config.rotary_dim) == (10_000_000, 64)
    assert model_config.linear_num_value_heads == 3 * model_config.linear_num_key_heads
    assert model_config.max_position == 262144
    assert qwen_config.text_config.dtype == torch.bfloat16
    generation_config = {"eos_token_id": [248046, 248044], "pad_token_id": 248044}
    (tmp_path / "generation_config.json").write_text(json.dumps(generation_config))
    assert load_eos_token_ids(str(tmp_path), qwen_config) == {248044, 248046}
    # Explicit layer_types take precedence, just as they do in Transformers.
    qwen_config.text_config.full_attention_interval = 3
    assert ModelConfig.from_hf(qwen_config) == model_config


def test_default_mrope_sections_match_transformers(qwen_config):
    """A checkpoint can omit the sections and use Qwen's default 32 rotary pairs."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    parameters = qwen_config.text_config.rope_parameters
    del parameters["mrope_section"]
    reference = Qwen3_5TextRotaryEmbedding(qwen_config.text_config)
    config = ModelConfig.from_hf(qwen_config)
    assert config.mrope_sections == tuple(reference.mrope_section)
    assert "mrope_section" not in parameters


@pytest.mark.parametrize(
    "field,value",
    [
        ("num_attention_heads", 23),
        ("linear_num_value_heads", 47),
        ("linear_conv_kernel_dim", 3),
        ("attention_bias", True),
        ("attn_output_gate", False),
        ("mamba_ssm_dtype", "bfloat16"),
        ("layer_types", ["full_attention"] * 64),
        ("partial_rotary_factor", 0.5),
        ("rope_type", "yarn"),
        ("mrope_section", [11, 11, 11]),
        ("mrope_interleaved", False),
    ],
)
def test_reject_incompatible_shapes(qwen_config, field, value):
    """A malformed hybrid config must fail before model or cache construction."""
    text_config = qwen_config.text_config
    if field in ("rope_type", "mrope_section", "mrope_interleaved"):
        text_config.rope_parameters[field] = value
    else:
        setattr(text_config, field, value)
    with pytest.raises(ValueError):
        ModelConfig.from_hf(qwen_config)


def test_kv_heads_must_split_or_replicate_evenly(qwen_config, tmp_path):
    """Six KV heads split over two ranks, but cannot cover four or eight equally."""
    qwen_config.text_config.num_key_value_heads = 6
    qwen_config.save_pretrained(tmp_path)
    config = Config(str(tmp_path))
    replace(config, tp_info=DistributedInfo(0, 2)).resolve_model_defaults()
    for tp_size in (4, 8):
        with pytest.raises(ValueError, match="parallel layout"):
            replace(config, tp_info=DistributedInfo(0, tp_size)).resolve_model_defaults()
    qwen_config.text_config.num_key_value_heads = 4
    qwen_config.save_pretrained(tmp_path)
    replace(config, tp_info=DistributedInfo(0, 8)).resolve_model_defaults()


def test_architecture_and_runtime_options(qwen_config, tmp_path):
    """CLI and Python share hybrid defaults, leaving explicit limits alone."""
    qwen_config.save_pretrained(tmp_path)
    model_path = str(tmp_path)
    direct = Config(model_path)
    config = direct.resolve_model_defaults()
    assert direct.model_config.reference == config.reference
    assert not Config(model_path, fp32_decoder=True).model_config.reference
    assert config == parse_args(["--model", model_path]).resolve_model_defaults()
    assert (config.max_running_req, config.max_extend_tokens) == (32, 2048)
    assert (config.cache_type, config.attention_backend, config.cuda_graph_bs) == (
        "naive",
        "sdpa",
        [],
    )
    shell_config = parse_args(["--model", model_path, "--shell"]).resolve_model_defaults()
    assert (shell_config.attention_backend, shell_config.cuda_graph_bs) == ("sdpa", [])
    fp32_config = parse_args(["--model", model_path, "--fp32-decoder"]).resolve_model_defaults()
    assert fp32_config.dtype == torch.bfloat16 and fp32_config.decoder_dtype == torch.float32
    assert fp32_config.attention_backend == "sdpa" and fp32_config.cuda_graph_bs == []
    for overrides in (
        {"cuda_graph_bs": [4]},
        {"attention_backend": "sdpa,fi"},
        {"reference": False},
        {"attention_backend": "fi"},
    ):
        assert (
            Config(model_path, **overrides).resolve_model_defaults().attention_backend == "sdpa,fi"
        )
    reference = parse_args(["--model", model_path, "--reference"]).resolve_model_defaults()
    assert reference.attention_backend == "sdpa" and reference.cuda_graph_bs == []
    assert reference.model_config.reference
    assert config.model_config.reference
    assert not Config(model_path, reference=False).resolve_model_defaults().model_config.reference
    shell_options = parse_args(
        ["--model", model_path, "--shell", "--cuda-graph-max-bs", "0", "--max-prefill-length", "17"]
    )
    resolved = shell_options.resolve_model_defaults()
    assert (resolved.max_running_req, resolved.max_extend_tokens, resolved.cuda_graph_bs) == (
        1,
        17,
        [],
    )
    for invalid_options in (
        {"cache_type": "radix"},
        {"attention_backend": "trtllm"},
        {"attention_backend": "sdpa", "cuda_graph_bs": [1]},
        {"fp32_decoder": True, "cuda_graph_bs": [1]},
        {"fp32_decoder": True, "attention_backend": "sdpa,fi"},
        {"reference": True, "fp32_decoder": True},
        {"reference": True, "cuda_graph_bs": [1]},
        {"dtype": torch.float16},
    ):
        with pytest.raises(ValueError):
            replace(config, **invalid_options).resolve_model_defaults()
    qwen_config.architectures = None
    with pytest.raises(ValueError):
        ModelConfig.from_hf(qwen_config)
