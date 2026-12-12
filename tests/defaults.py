"""Compare raw next-token scores using each engine’s own default settings."""

import argparse
import gc
import json
from pathlib import Path

import torch
import transformers
from transformers import Qwen3_5ForConditionalGeneration

REPORTS = Path(__file__).resolve().parents[1] / "docs/parity/qwen3.8-27b"


@torch.inference_mode()
def replay(model, prompt, targets):
    """One whole prompt, then a token per call. Only the last row predicts the next ID."""
    ids = torch.tensor([prompt + targets], device=model.device)
    output = model(ids[:, : len(prompt)], logits_to_keep=1)
    if output.past_key_values is None:
        raise ValueError("Transformers did not create its default cache")
    scores = []
    for step, target in enumerate(targets):
        if step:
            end = len(prompt) + step
            output = model(
                ids[:, end - 1 : end], past_key_values=output.past_key_values, logits_to_keep=1
            )
        scores.append(output.logits[0, -1].float().log_softmax(-1)[target])
    return [round(x, 6) for x in torch.stack(scores).tolist()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--nano-max-extend-tokens", type=int, help="Change only Nano's prefill budget"
    )
    args = parser.parse_args()
    refs = {key: json.loads((REPORTS / f"{key}.json").read_text()) for key in ("hf", "hf-long")}
    ref = refs["hf"]
    # Pin only the checkpoint. Let Transformers choose precision and kernel.
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        ref["model"], revision=ref["model_commit"]
    ).eval()
    report = {
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "dtype": str(model.dtype),
        "attention": model.config.text_config._attn_implementation,
    }
    print(report, flush=True)
    if model.dtype != torch.bfloat16:
        raise ValueError("Default model dtype differs from this BF16 benchmark")
    model.cuda()
    for name, ref in refs.items():
        if any(
            ref[key] != refs["hf"][key] for key in ("model", "model_commit", "checkpoint_sha256")
        ):
            raise ValueError("Mismatched checkpoint in the reference inputs")
        rows = []
        for prompt, targets in zip(ref["prompts"], ref["continuations"], strict=True):
            scores = replay(model, prompt, targets)
            print(f"{len(prompt)} prompt tokens, {len(scores) - 1} cached steps", flush=True)
            rows.append(scores)
        report[name] = {"manifest_sha256": ref["manifest_sha256"], "hf": rows}
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Import Nano only after the HF reference is complete. Any experimental
    # chunk size applies exclusively to the candidate.
    import parity
    from huggingface_hub import snapshot_download
    from nanosgl.llm import LLM

    path = snapshot_download(ref["model"], revision=ref["model_commit"])
    if parity.checkpoint_digest(path) != ref["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the published inputs")
    options = {}
    if args.nano_max_extend_tokens is not None:
        options["max_extend_tokens"] = args.nano_max_extend_tokens
        report["nano_options"] = options
    with LLM(path, **options) as llm:
        for name, ref in refs.items():
            parity.validate_report(ref)
            rows = []
            for prompt, targets in zip(ref["prompts"], ref["continuations"], strict=True):
                scores, _, _ = parity.replay_nanosgl(llm, prompt, targets)
                rows.append([round(x, 6) for x in scores[len(prompt) - 1 :]])
            report[name]["nanosgl"] = rows
    args.out.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n")
    sglang = json.loads((REPORTS / "sglang-decode.json").read_text())
    lines, peak = parity.default_summary(report, sglang)
    print("\n".join(lines))
    limit = parity.DENSE["decode_max"]
    if peak > limit:
        raise SystemExit(f"Nano vs Transformers failed. Cached gap {peak:.6f} exceeds {limit} nats")


if __name__ == "__main__":
    main()
