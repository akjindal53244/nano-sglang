"""Isolate prompt score differences on Qwen (France) or Inkling (Alice). No benchmark results are written.

Run python -m tests.replay.diagnose_prompt after collecting greedy traces
from Transformers and SGLang.
The normal model forward is the control. The experiments below reuse its weights
without changing either reference engine or the input to the parity runner.
"""

import argparse
import json
import os
from pathlib import Path

import flashinfer
import torch
from torch.nn import functional as F
from transformers import AutoModelForMultimodalLM, AutoProcessor

from .inputs import INKLING_MODEL, MODEL, REVISION, prepare_input_messages, thinking_config


def project_first_layer(attention, hidden, *, packed):
    """Hold the input and weights fixed. Change only the output width of the GEMM."""
    if not packed:
        return attention.in_proj_qkv(hidden), attention.in_proj_z(hidden)
    weights = torch.cat([attention.in_proj_qkv.weight, attention.in_proj_z.weight])
    return F.linear(hidden, weights).split([attention.conv_dim, attention.value_dim], dim=-1)


def finish_first_attention(attention, hidden, qkv, z):
    """Use the same convolution, delta rule and gate for both projection layouts."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

    # Conv1d expects [batch, channels, tokens]. Crop the padded right edge
    # and move tokens back to the middle before splitting Q, K and V.
    mixed = attention.conv1d(qkv.contiguous().transpose(1, 2))[:, :, : hidden.size(1)]
    widths = [attention.key_dim, attention.key_dim, attention.value_dim]
    query, key, value = F.silu(mixed).transpose(1, 2).split(widths, dim=-1)
    values_per_key_head = attention.num_v_heads // attention.num_k_heads
    key_shape = (attention.num_k_heads, attention.head_k_dim)
    beta = attention.in_proj_b(hidden).sigmoid()
    log_decay = -attention.A_log.float().exp() * F.softplus(
        attention.in_proj_a(hidden).float() + attention.dt_bias
    )
    # Expose the head axis and repeat each key and query three times
    # so all three tensors have shape [batch, tokens, 48, 128].
    output, _ = torch_chunk_gated_delta_rule(
        query.unflatten(-1, key_shape).repeat_interleave(values_per_key_head, dim=2),
        key.unflatten(-1, key_shape).repeat_interleave(values_per_key_head, dim=2),
        value.unflatten(-1, (attention.num_v_heads, attention.head_v_dim)),
        g=log_decay,
        beta=beta,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
    )
    normalized = attention.norm(output.flatten(0, 2), z.reshape(-1, attention.head_v_dim))
    return attention.out_proj(normalized.reshape_as(z).contiguous())


@torch.inference_mode()
def inspect_qwen_prompt(directory):
    def read_trace(library):
        return json.loads((directory / "france" / f"{library}-greedy.json").read_text())

    reference, other = read_trace("transformers"), read_trace("sglang")
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    inputs = processor.apply_chat_template(
        prepare_input_messages("france"),
        **thinking_config,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    prompt = inputs.input_ids[0].tolist()
    if prompt != reference["prompt_ids"] or prompt != other["prompt_ids"]:
        raise ValueError("Prompt IDs differ. Check the template and checkpoint first.")
    # Score i predicts prompt[i + 1]. The last prompt row predicts a reply instead.
    index = max(
        range(len(prompt) - 1), key=lambda i: abs(reference["logprobs"][i] - other["logprobs"][i])
    )
    target = prompt[index + 1]
    print(
        f"Score {index} predicts prompt[{index + 1}] = {processor.decode([target])!r} (ID {target})"
    )
    for name, trace in (("Transformers", reference), ("SGLang", other)):
        print(
            name,
            trace["logprobs"][index],
            "top choice",
            repr(processor.decode(trace["top5"][index][0][:1])),
        )

    model = AutoModelForMultimodalLM.from_pretrained(MODEL, revision=REVISION, device_map="auto")
    inputs = inputs.to(model.device)
    control = model(**inputs).logits[0, index]
    if control.float().log_softmax(-1)[target].item() != reference["logprobs"][index]:
        raise ValueError("Direct forward differs from the saved Transformers score")
    # Causality check. Change every future token, including the target, at fixed shape.
    alternate = inputs.input_ids.clone()
    alternate[:, index + 1 :] = prompt[0]
    changed = model(**{**inputs, "input_ids": alternate}).logits[0, index]
    if not torch.equal(control, changed):
        raise ValueError("A future token changed the prediction")
    print(f"All {control.numel():,} logits unchanged after replacing the suffix")

    text = model.model.language_model
    first = text.layers[0]
    positions = torch.arange(len(prompt), device=model.device)[None]
    embeddings = text.embed_tokens(inputs.input_ids)
    rotary = text.rotary_emb(embeddings, positions.expand(3, -1, -1))
    normalized = first.input_layernorm(embeddings)
    fused = flashinfer.gemma_rmsnorm(
        embeddings[0], first.input_layernorm.weight, first.input_layernorm.eps
    )[None]
    print(
        "Changed normalized values in the causal prefix",
        (normalized[:, : index + 1] != fused[:, : index + 1]).sum().item(),
    )
    for label, hidden, packed in (
        ("Separate projections", normalized, False),
        ("Only FlashInfer RMSNorm", fused, False),
        ("Only packed QKVZ", normalized, True),
    ):
        qkv, z = project_first_layer(first.linear_attn, hidden, packed=packed)
        branch = finish_first_attention(first.linear_attn, hidden, qkv, z)
        residual = embeddings + branch
        state = residual + first.mlp(first.post_attention_layernorm(residual))
        for layer in text.layers[1:]:
            state = layer(state, position_embeddings=rotary, position_ids=positions)
        logits = model.lm_head(text.norm(state))[0, index]
        if hidden is normalized and not packed and not torch.equal(logits, control):
            raise ValueError("Control replay differs from the original logits")
        print(label, logits.float().log_softmax(-1)[target].item())


@torch.inference_mode()
def inspect_inkling_prompt(directory):
    """Keep the prefix fixed. Change only the later tokens in the same prefill block."""
    folder = directory / "alice"
    reference = json.loads((folder / "transformers-greedy.json").read_text())
    other = json.loads((folder / "sglang-greedy.json").read_text())
    if reference["prompt_ids"] != other["prompt_ids"]:
        raise ValueError("Alice prompt IDs differ")
    # Score i predicts ID i+1. Pick the largest discrepancy in the first block.
    block = reference["prompt_ids"][: reference.get("prefill_chunk_size")]
    index = max(
        range(len(block) - 1), key=lambda i: abs(reference["logprobs"][i] - other["logprobs"][i])
    )
    length = index + 1
    target = block[length]
    print("Score", index, "target", target, "SGLang", other["logprobs"][index])
    checkpoint = os.getenv("NANOSGL_INKLING_PATH") or INKLING_MODEL
    model = AutoModelForMultimodalLM.from_pretrained(
        checkpoint, revision=reference["request"]["revision"], device_map="auto"
    )
    ids = torch.tensor([block], device=model.device)
    reversed_suffix = ids.clone()
    reversed_suffix[:, length:] = ids[:, length:].flip(1)
    experts = model.model.language_model.layers[0].mlp.experts
    captures = []

    def capture_experts(module, args, output):
        # [tokens, hidden], [tokens, 8] expert IDs and mixing weights, [tokens, hidden].
        captures.append((*args, output))

    with experts.register_forward_hook(capture_experts):
        for label, prompt in (
            ("original", ids),
            ("reversed suffix", reversed_suffix),
            ("prefix alone", ids[:, :length]),
        ):
            result = model(
                input_ids=prompt,
                attention_mask=torch.ones_like(prompt),
                logits_to_keep=torch.tensor([index], device=model.device),
                use_cache=True,
            )
            print(
                label,
                "target log probability",
                result.logits[0, 0].float().log_softmax(-1)[target].item(),
            )

    hidden, routes, weights, output = captures[0]
    other_hidden, other_routes, other_weights, other_output = captures[1]
    for original, alternate in zip(captures[0][:3], captures[1][:3], strict=True):
        if not torch.equal(original[:length], alternate[:length]):
            raise ValueError("Prefix already differs before the first expert computation")

    # Vary one argument at a time without touching the model or the saved scores.
    # New suffix routes change how many rows each expert processes.
    for label, result in (
        ("repeat", experts(hidden, routes, weights)),
        ("hidden states only", experts(other_hidden, routes, weights)),
        ("expert IDs only", experts(hidden, other_routes, weights)),
        ("mixing weights only", experts(hidden, routes, other_weights)),
        ("all changes", other_output),
    ):
        changed = result[:length] != output[:length]
        print(
            label,
            "changed prefix rows",
            changed.any(-1).sum().item(),
            "values",
            changed.sum().item(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[MODEL, INKLING_MODEL], default=MODEL)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.model == INKLING_MODEL:
        inspect_inkling_prompt(args.output_dir or Path(".parity/inkling"))
    else:
        inspect_qwen_prompt(args.output_dir or Path(".parity/qwen38"))
