"""Compare cached FP32 Nano decode with a full causal FP32 Transformers pass."""

import argparse
import inspect
import json
from pathlib import Path
from unittest.mock import patch

import parity
import torch
import transformers
from huggingface_hub import snapshot_download
from nanosgl.llm import LLM
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf


@torch.inference_mode()
def full_sequence(path, prompt, targets):
    """No KV cache or decode loop. Each target is predicted by the row to its left."""
    model = hf.Qwen3_5ForConditionalGeneration.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()
    text = model.model.language_model
    ids = torch.tensor([prompt + targets[:-1]])
    hidden = text.embed_tokens(ids).cuda().float()
    positions = torch.arange(ids.size(1), device="cuda")[None]
    rotary = text.rotary_emb.cuda()(hidden, positions.expand(3, 1, -1))

    # FLA expects low-precision inputs. Use Transformers' chunkwise PyTorch
    # implementation and math SDPA as a check on Nano's token-by-token rule.
    rule = inspect.unwrap(hf.torch_chunk_gated_delta_rule)
    with patch.object(hf, "torch_chunk_gated_delta_rule", rule), sdpa_kernel(SDPBackend.MATH):
        for layer in text.layers:
            # The whole FP32 model would exceed 96 GB. Release each layer after use.
            hidden = layer.cuda().float()(
                hidden, position_embeddings=rotary, attention_mask=None, position_ids=positions
            )
            layer.to("meta")
    rows = text.norm.cuda().float()(hidden[0, len(prompt) - 1 :])
    scores = parity.raw_scores(model.lm_head.cuda().float()(rows))
    return scores.gather(1, torch.tensor(targets, device="cuda")[:, None]).flatten().tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ref = json.loads((parity.REPORTS / "qwen3.8-27b/hf-long.json").read_text())
    parity.validate_report(ref)
    path = snapshot_download(ref["model"], revision=ref["model_commit"])
    if parity.checkpoint_digest(path) != ref["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the published long replay")

    cases = list(zip(ref["prompts"], ref["continuations"], strict=True))
    expected = [full_sequence(path, p, t) for p, t in cases]
    torch.cuda.empty_cache()
    actual = []
    options = {
        "fp32_decoder": True,
        "max_running_req": 2,
        "max_extend_tokens": 2048,
        "max_seq_len_override": 16384,
        "num_page_override": 16384,
        "overlap": True,
        "cuda_graph_bs": [],
    }
    with LLM(path, **options) as llm:
        for prompt, targets in cases:
            scores, _, _ = parity.replay_nanosgl(llm, prompt, targets)
            actual.append(scores[len(prompt) - 1 :])

    def rounded(rows):
        return [[round(score, 6) for score in row] for row in rows]

    report = {
        "manifest_sha256": ref["manifest_sha256"],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "options": options,
        "hf": rounded(expected),
        "nanosgl": rounded(actual),
    }
    args.out.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n")
    for length, steps, first, peak in parity.precision_gaps(ref, report):
        print(f"{length} tokens, {steps} cached steps, max gap {peak:.6f} nats")
        if first > parity.DENSE["max"] or peak > parity.DENSE["decode_max"]:
            raise SystemExit("FP32 scores exceed the dense limits")


if __name__ == "__main__":
    main()
