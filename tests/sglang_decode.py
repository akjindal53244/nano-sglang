"""Score the published Qwen continuations in an isolated SGLang 0.5.23 process."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import flashinfer
import parity
import sglang
import torch
from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor


class ForceContinuation(CustomLogitProcessor):
    """The worker sees the raw logits before the sampler selects a token."""

    def __call__(self, logits, custom_params):
        (params,) = custom_params  # One request at a time, overlap disabled.
        step = len(params["__req__"].output_ids)
        target = params["targets"][step]
        score = logits[0].float().log_softmax(-1)[target].item()
        # Intermediate prefill chunks may also sample. Keep the final step zero.
        with open(params["path"], "w" if step == 0 else "a") as output:
            print(step, score, file=output)
        logits.fill_(-float("inf"))
        logits[0, target] = 0
        return logits


def replay(engine, ref, path):
    """Record the first target from prefill, then one score per cached step."""
    scores = []
    for prompt, targets in zip(ref["prompts"], ref["continuations"], strict=True):
        result = engine.generate(
            input_ids=prompt,
            sampling_params={
                "temperature": 0,
                "max_new_tokens": len(targets),
                "ignore_eos": True,
                "custom_params": {"targets": targets, "path": str(path)},
            },
            custom_logit_processor=ForceContinuation.to_str(),
        )
        if result["output_ids"] != targets:
            raise ValueError("SGLang did not follow the reference history")
        rows = [row.split() for row in path.read_text().splitlines()]
        if [int(i) for i, _ in rows] != list(range(len(targets))):
            raise ValueError("Incomplete or repeated decode step")
        scores.append([round(float(v), 6) for _, v in rows])
        path.unlink()
    return {"manifest_sha256": ref["manifest_sha256"], "continuation_logprobs": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    settings = {
        "dtype": "bfloat16",
        "attention_backend": "flashinfer",
        "linear_attn_backend": "triton",
        "mamba_ssm_dtype": "float32",
        "chunked_prefill_size": 2048,
        "context_length": 16384,
        "max_running_requests": 2,
        "max_total_tokens": 16384,
        "mem_fraction_static": 0.85,
        "disable_cuda_graph": True,
        "disable_radix_cache": True,
        "disable_overlap_schedule": True,
        "enable_custom_logit_processor": True,
        "skip_tokenizer_init": True,
        "enable_multimodal": False,
    }
    report = {
        "sglang": sglang.__version__,
        "torch": torch.__version__,
        "flashinfer": flashinfer.__version__,
        "settings": settings,
    }
    digest = parity.checkpoint_digest(args.model)
    engine = sglang.Engine(model_path=args.model, **settings)
    try:
        with TemporaryDirectory() as tmp:
            for name in ("hf", "hf-long"):
                ref = json.loads((parity.REPORTS / "qwen3.8-27b" / f"{name}.json").read_text())
                parity.validate_report(ref)
                if digest != ref["checkpoint_sha256"]:
                    raise ValueError("SGLang and HF checkpoints differ")
                report[name] = replay(engine, ref, Path(tmp) / "scores")
    finally:
        engine.shutdown()
    args.out.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
