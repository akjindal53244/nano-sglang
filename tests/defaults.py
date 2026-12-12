"""Compare raw next-token scores using each engine’s own default settings."""

import argparse
import gc
import json
from pathlib import Path

import parity
import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

REPORTS = Path(__file__).resolve().parents[1] / "docs/parity/qwen3.8-27b"


def check_prompt_ids(path, refs):
    """Render the input files independently so replaying the same IDs cannot hide a template bug."""
    from nanosgl.media import tokenize
    from nanosgl.utils import load_tokenizer

    hf, nano = AutoTokenizer.from_pretrained(path), load_tokenizer(path)
    for key, texts in (("hf", parity.prompt_texts(hf)), ("hf-long", parity.long_prompts(hf))):
        for text, ids in zip(texts, refs[key]["prompts"], strict=True):
            if parity.tokenize(hf, text) != ids or tokenize(nano, text) != ids:
                raise ValueError("Prompt token IDs differ from the fixed replay")


@torch.inference_mode()
def replay(model, prompt, targets):
    """Score the prompt once, then feed the fixed continuation one token at a time."""
    ids = torch.tensor([prompt + targets], device=model.device)
    output = model.model(ids[:, : len(prompt)])
    if output.past_key_values is None:
        raise ValueError("Transformers did not create its default cache")
    scores, tops = [], []
    hidden = output.last_hidden_state[0]
    parity.score_prompt(model.lm_head, hidden[:-1], ids[0, 1 : len(prompt)], scores, tops)
    logits = model.lm_head(hidden[-1:])
    for step in range(len(targets)):
        end = len(prompt) + step
        if step:
            output = model(
                ids[:, end - 1 : end], past_key_values=output.past_key_values, logits_to_keep=1
            )
            logits = output.logits[0]
        parity.score_rows(parity.raw_scores(logits), ids[0, end : end + 1], scores, tops)
    return scores, tops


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
    report["free"] = []
    traces = []
    for name, ref in refs.items():
        if any(
            ref[key] != refs["hf"][key] for key in ("model", "model_commit", "checkpoint_sha256")
        ):
            raise ValueError("Mismatched checkpoint in the reference inputs")
        rows = []
        for prompt, targets in zip(ref["prompts"], ref["continuations"], strict=True):
            scores, tops = replay(model, prompt, targets)
            traces.append((scores, tops[-parity.TOP_WINDOW :]))
            print(f"{len(prompt)} prompt tokens, {len(targets) - 1} cached steps", flush=True)
            rows.append([round(x, 6) for x in scores[len(prompt) - 1 :]])
            # Free generation has no forced tokens and uses HF's own EOS policy.
            ids = torch.tensor([prompt], device=model.device)
            budget = ref["stop_budget"]
            reply = model.generate(ids, do_sample=False, max_new_tokens=budget)
            tokens = reply[0, len(prompt) :].tolist()
            stop = tokens[-1] in model.generation_config.eos_token_id
            if stop:
                tokens.pop()
            report["free"].append({"hf": tokens, "hf_stop": stop})
        report[name] = {"manifest_sha256": ref["manifest_sha256"], "hf": rows}
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Import Nano only after the HF reference is complete. Any experimental
    # chunk size applies exclusively to the candidate.
    from huggingface_hub import snapshot_download
    from nanosgl.core import SamplingParams
    from nanosgl.llm import LLM

    path = snapshot_download(ref["model"], revision=ref["model_commit"])
    if parity.checkpoint_digest(path) != ref["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the published inputs")
    check_prompt_ids(path, refs)
    options = {}
    if args.nano_max_extend_tokens is not None:
        options["max_extend_tokens"] = args.nano_max_extend_tokens
        report["nano_options"] = options
    with LLM(path, **options) as llm:
        report["scoring"] = []
        references = iter(traces)
        replies = iter(report["free"])
        for name, ref in refs.items():
            parity.validate_report(ref)
            rows = []
            # Run the exact same EOS-aware request alone and alongside the other prompts.
            params = SamplingParams(temperature=0, max_tokens=ref["stop_budget"])
            batch = llm.generate(ref["prompts"], params)
            for prompt, targets, result in zip(
                ref["prompts"], ref["continuations"], batch, strict=True
            ):
                scores, tops, _ = parity.replay_nanosgl(llm, prompt, targets)
                rows.append([round(x, 6) for x in scores[len(prompt) - 1 :]])
                hf_scores, hf_tops = next(references)
                report["scoring"].append(
                    parity.score_differences(
                        hf_scores, scores, hf_tops, tops[-parity.TOP_WINDOW :], len(prompt)
                    )
                )
                tokens = llm.generate([prompt], params)[0]["token_ids"]
                batched = result["token_ids"]
                next(replies).update(
                    nanosgl=tokens,
                    nanosgl_stop=len(tokens) < params.max_tokens,
                    batched=batched,
                    batched_stop=len(batched) < params.max_tokens,
                )
                print(
                    f"{len(prompt)} prompt tokens, {len(tokens)} alone, {len(batched)} batched",
                    flush=True,
                )
            report[name]["nanosgl"] = rows
    args.out.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n")
    lines, peak = parity.default_summary(report)
    print("\n".join(lines))
    # The pinned regression is an equality check. The older dense-model
    # tolerances were calibrated on different checkpoints.
    if peak or any(r["top5_exact"] != r["ranked"] for r in report["scoring"]):
        raise SystemExit(f"Score mismatch. Maximum target log-probability error {peak:.6g} nats")
    for mode in ("nanosgl", "batched"):
        if any(r[mode] != r["hf"] or r[mode + "_stop"] != r["hf_stop"] for r in report["free"]):
            raise SystemExit(f"Greedy output or termination differs in {mode} generation")


if __name__ == "__main__":
    main()
