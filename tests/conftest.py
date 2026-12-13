"""Shared fixtures for CPU and GPU tests."""

import pytest
import torch


@pytest.fixture(autouse=True)
def use_pageable_memory_without_a_gpu(monkeypatch):
    """Without a GPU, PyTorch cannot pin host memory. Pinning only speeds up
    host-to-device copies, so CPU-only runs can drop it and test the same logic."""
    if torch.cuda.is_available():
        return
    create_tensor = torch.tensor
    monkeypatch.setattr(
        torch, "tensor", lambda *args, pin_memory=False, **kwargs: create_tensor(*args, **kwargs)
    )


@pytest.fixture(scope="session")
def tiny_qwen_path(tmp_path_factory):
    """Build a small offline checkpoint with three recurrent layers and one attention layer."""
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import (
        Qwen2VLImageProcessor,
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
        Qwen3_5Tokenizer,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )

    # A token per byte covers any input without a trained vocabulary.
    media_tokens = ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
    tokens = ["<pad>", "<bos>", "<eos>", "<end>", "<unk>", *sorted(ByteLevel.alphabet())]
    tokens.extend(f"<{index}>" for index in range(len(tokens), 512))
    tokens[501:505] = media_tokens
    tokenizer = Qwen3_5Tokenizer(
        vocab={token: index for index, token in enumerate(tokens)},
        merges=[],
        additional_special_tokens=["<end>", *media_tokens],
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        chat_template=(
            "{% for message in messages %}{{ message.role }}: "
            "{% if message.content is string %}{{ message.content }}{% else %}"
            "{% for part in message.content %}"
            "{% if part.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
            "{% elif part.type == 'video' %}<|vision_start|><|video_pad|><|vision_end|>"
            "{% else %}{{ part.text }}{% endif %}{% endfor %}{% endif %}"
            " <end> {% endfor %}"
            "{% if add_generation_prompt %}assistant: {% endif %}"
        ),
    )
    config = Qwen3_5Config(
        vision_start_token_id=501,
        vision_end_token_id=502,
        image_token_id=503,
        video_token_id=504,
        vision_config={
            "depth": 1,
            "hidden_size": 64,
            "num_heads": 4,
            "intermediate_size": 128,
            "out_hidden_size": 256,
            "num_position_embeddings": 64,
        },
        text_config={
            "vocab_size": len(tokens),
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 4,
            "full_attention_interval": 4,
            "attn_output_gate": True,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 12,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "mamba_ssm_dtype": "float32",
            "max_position_embeddings": 4096,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10_000_000.0,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [3, 3, 2],
            },
        },
    )
    output_dir = tmp_path_factory.mktemp("tiny-qwen")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(0)
        model = Qwen3_5ForConditionalGeneration(config)
        model.generation_config.eos_token_id = [3, 2]
        # HF initializes Gemma scales to zero, which hides omitted multiplications.
        for name, weight in model.model.language_model.named_parameters():
            if name.endswith("norm.weight") and "linear_attn" not in name:
                weight.normal_(std=0.02)
    model.bfloat16().save_pretrained(output_dir)
    # A 64 x 64 image becomes a 4 x 4 patch grid, then 2 x 2 decoder tokens.
    processor_options = {
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "size": {"shortest_edge": 4096, "longest_edge": 2**20},
    }
    Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(**processor_options),
        video_processor=Qwen3VLVideoProcessor(**processor_options),
        tokenizer=tokenizer,
        chat_template=tokenizer.chat_template,
    ).save_pretrained(output_dir)
    return output_dir
