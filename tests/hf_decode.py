"""Isolate the 8K outlier using only Transformers and PyTorch on one GPU.

Run python tests/hf_decode.py from the repo root. Every run starts with an
empty cache and consumes the same IDs, even if its own top prediction changes.
"""

import json
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Qwen3_5ForConditionalGeneration

STEP = 377  # Prefill predicts token zero. Decode step 377 predicts token 378 (one-based).


@torch.inference_mode()
def predict(model, prompt, continuation, chunk, math_from=None):
    """Vary the prefill chunks or the SDPA kernel used during cached decode."""
    cache = None
    for part in prompt.split(chunk, dim=1):
        out = model(part, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values

    for step in range(1, STEP + 1):
        token = continuation[:, step - 1 : step]
        math = math_from is not None and step >= math_from
        with sdpa_kernel(SDPBackend.MATH) if math else nullcontext():
            out = model(token, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values

    scores = out.logits[0, -1].float().log_softmax(-1)
    return scores[continuation[0, STEP]].item(), scores.argmax().item()


def main():
    path = Path(__file__).resolve().parents[1] / "docs/parity/qwen3.8-27b/hf-long.json"
    ref = json.loads(path.read_text())
    model = (
        Qwen3_5ForConditionalGeneration.from_pretrained(
            ref["model"],
            revision=ref["model_commit"],
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .cuda()
        .eval()
    )
    prompt = torch.tensor([ref["prompts"][1]], device="cuda")
    continuation = torch.tensor([ref["continuations"][1]], device="cuda")
    print(f"Prompt length {prompt.size(1)}, step {STEP}, target {continuation[0, STEP].item()}")
    print("Prefill chunk | Math SDPA from step | Target log probability | Top ID")
    for chunk, start in [(2048, None), (8192, None), (2048, STEP), (2048, 1)]:
        score, top = predict(model, prompt, continuation, chunk, start)
        print(f"{chunk} | {start or 'auto'} | {score:.6f} | {top}", flush=True)


if __name__ == "__main__":
    main()
