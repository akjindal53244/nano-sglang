"""Write the tiny random checkpoints that tests/parity.py compares with Transformers.

Random weights suffice for parity: every engine must compute the same function of
the same numbers. These cover paths no small trained checkpoint exercises: routed
experts with and without top-k renormalization, the Mistral decoder, and YaRN in
float16. The hybrid Qwen fixture has a small local tokenizer and needs no downloads.

    python tests/parity.py run tiny-moe tiny-moe-norm tiny-mistral tiny-yarn

That command runs this script first if .parity/tiny does not exist:

    python tests/make_tiny_checkpoints.py .parity/tiny
    python tests/make_tiny_checkpoints.py .parity/tiny --qwen3-5
"""

import argparse
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    MistralConfig,
    Qwen3MoeConfig,
)


def make_qwen3_5(out: Path) -> None:
    """Save a four-block conditional model with the 27B decoder's head ratios and gates."""
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import (
        Qwen2VLImageProcessor,
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
        Qwen3_5Tokenizer,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )

    # Byte-level BPE covers arbitrary text. A few merges fit long_text() in 4096 positions.
    words = ["<pad>", "<bos>", "<eos>", "<end>", "<unk>", *sorted(ByteLevel.alphabet())]
    merges = []
    for word in ["ĠItem", "Ġhas", "Ġcode"]:
        for i in range(1, len(word)):
            words.append(word[: i + 1])
            merges.append((word[:i], word[i]))
    words += [f"<{i}>" for i in range(len(words), 501)]
    media = ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
    words += media
    words += [f"<{i}>" for i in range(len(words), 512)]
    tokenizer = Qwen3_5Tokenizer(
        vocab={w: i for i, w in enumerate(words)},
        merges=merges,
        additional_special_tokens=["<end>", *media],
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        chat_template=(
            "{% for m in messages %}{{ m.role }}: "
            "{% if m.content is string %}{{ m.content }}{% else %}"
            "{% for part in m.content %}"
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
            "vocab_size": 512,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 4,
            "full_attention_interval": 4,
            "attn_output_gate": True,
            "num_attention_heads": 6,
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
    torch.manual_seed(0)
    model = Qwen3_5ForConditionalGeneration(config)
    model.generation_config.eos_token_id = [3, 2]
    with torch.no_grad():
        # HF initializes Gemma scales to zero, which hides omitted multiplications.
        for name, weight in model.model.language_model.named_parameters():
            if name.endswith("norm.weight") and "linear_attn" not in name:
                weight.normal_(std=0.02)
        # Keep greedy text continuations clear of the reserved visual IDs.
        model.lm_head.weight[501:505].zero_()
    model.bfloat16().save_pretrained(out)
    # A 64 x 64 image becomes a 4 x 4 patch grid, then 2 x 2 decoder tokens.
    settings = {
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "size": {"shortest_edge": 4096, "longest_edge": 2**20},
    }
    Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(**settings),
        video_processor=Qwen3VLVideoProcessor(**settings),
        tokenizer=tokenizer,
        chat_template=tokenizer.chat_template,
    ).save_pretrained(out)


def main(out: Path) -> None:
    """Save four randomly initialized models under ``out``, each with Qwen3's tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    common = {
        "vocab_size": len(tokenizer),
        "hidden_size": 512,
        "num_hidden_layers": 3,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "intermediate_size": 1024,
        "max_position_embeddings": 8192,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "tie_word_embeddings": False,
    }
    experts = {"num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 256}
    yarn = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 2048}
    configs = {
        "moe": (Qwen3MoeConfig(**common, **experts, norm_topk_prob=False), torch.bfloat16),
        "moe_norm": (Qwen3MoeConfig(**common, **experts, norm_topk_prob=True), torch.bfloat16),
        "mistral": (MistralConfig(**common, sliding_window=None), torch.bfloat16),
        # Larger weights sharpen attention, so a wrong rotation shows in the logits.
        "yarn": (LlamaConfig(**common, rope_scaling=yarn, initializer_range=0.15), torch.float16),
    }
    for name, (config, dtype) in configs.items():
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)
        model.save_pretrained(out / name)
        tokenizer.save_pretrained(out / name)
        print(f"{name}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--qwen3-5", action="store_true", help="Only create the hybrid fixture")
    args = parser.parse_args()
    if args.qwen3_5:
        make_qwen3_5(args.out / "qwen3_5")
    else:
        main(args.out)
