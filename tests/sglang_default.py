"""Measure SGLang's own greedy continuations with no engine overrides."""

import argparse
import json
from pathlib import Path

import parity
import sglang
import torch


def generate(engine, prompt, count, stop_budget):
    """Keep native scores and token IDs together. Never force or replace a prediction."""
    result = engine.generate(
        input_ids=prompt,
        sampling_params={"temperature": 0, "max_new_tokens": count, "ignore_eos": True},
        return_logprob=True,
        logprob_start_len=0,
    )
    meta = result["meta_info"]
    inputs = meta["input_token_logprobs"][1:]
    outputs = meta["output_token_logprobs"]
    ids = result["output_ids"]
    if len(ids) != count or [t for _, t, _ in inputs + outputs] != prompt[1:] + ids:
        raise ValueError("SGLang returned scores for different tokens")
    # The second request leaves EOS handling enabled.
    natural = engine.generate(
        input_ids=prompt, sampling_params={"temperature": 0, "max_new_tokens": stop_budget}
    )
    reason = natural["meta_info"]["finish_reason"]["type"]
    end = len(natural["output_ids"]) - int(reason == "stop")
    print(len(prompt), len(ids), reason, end, flush=True)
    return {
        "greedy": ids,
        "scores": [round(v, 6) for v, _, _ in inputs + outputs],
        "finish": [reason, end],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    digest = parity.checkpoint_digest(args.model)
    report = {"sglang": sglang.__version__, "torch": torch.__version__, "settings": {}}
    engine = sglang.Engine(model_path=args.model)
    try:
        for key in ("hf", "hf-long-whole"):
            ref = json.loads((parity.REPORTS / "qwen3.8-27b" / f"{key}.json").read_text())
            parity.validate_report(ref)
            if digest != ref["checkpoint_sha256"]:
                raise ValueError("SGLang and HF checkpoints differ")
            report[key] = {
                "reference_manifest_sha256": ref["manifest_sha256"],
                "rows": [
                    generate(engine, prompt, len(ids), ref["stop_budget"])
                    for prompt, ids in zip(ref["prompts"], ref["greedy"], strict=True)
                ],
            }
    finally:
        engine.shutdown()
    args.out.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
