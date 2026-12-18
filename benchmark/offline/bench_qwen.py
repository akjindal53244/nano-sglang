"""Compare greedy Qwen3.8-27B batches, including chat preparation and detokenization.

python benchmark/offline/bench_qwen.py
python benchmark/offline/bench_qwen.py --examples candy --batch-sizes 1 --max-new-tokens 1024

One-token latency estimates time to first token. Decode time is the paired difference
between each long and one-token run. Token counts include the stopping EOS and
exclude padding. ID comparisons exclude EOS because LLM.chat removes it.
Run tests/batch_parity.py separately for log probabilities and KL.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from statistics import median

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.replay.inputs import (
    EXAMPLES,
    MODEL,
    MODELS,
    REVISION,
    prepare_input_messages,
    thinking_config,
)
from tests.replay.runner import execution_environment


def before_eos(token_ids):
    """LLM.chat omits EOS. Transformers returns it and pads rows that finish early."""
    for index, token in enumerate(token_ids):
        if token in MODELS[MODEL]["eos_ids"]:
            return token_ids[:index]
    return token_ids


def measure_batch(generate, conversations, max_new_tokens, repeats, nanosgl_model=None):
    """Time a one-token call and a longer call on the same batch in each repetition."""

    def timed_call(token_budget):
        torch.cuda.synchronize()
        start = time.perf_counter()
        replies = generate(conversations, token_budget)
        torch.cuda.synchronize()
        return time.perf_counter() - start, replies

    def check_warmup_batch(_model, inputs):
        batch = inputs[0]
        if batch.size != len(conversations) or any(
            request.sampling_params.max_tokens != max_new_tokens for request in batch.requests
        ):
            raise ValueError(
                "Batch split or output clipped. Reduce --batch-sizes or --max-new-tokens."
            )

    # Warm the actual input and output shapes. Inspect nanosgl's scheduled rows
    # here only. Both engines run without hooks throughout the timed pairs.
    with (
        nanosgl_model.register_forward_pre_hook(check_warmup_batch)
        if nanosgl_model is not None
        else nullcontext()
    ):
        generate(conversations, max_new_tokens)

    first_times, batch_times = [], []
    previous = None
    for _ in range(repeats):
        first, initial_ids = timed_call(1)
        total, replies = timed_call(max_new_tokens)
        if len(replies) != len(conversations) or [ids[:1] for ids in replies] != initial_ids:
            raise ValueError("Missing replies or inconsistent first tokens")
        if previous is not None and replies != previous:
            raise ValueError("Greedy replies changed between repetitions")
        previous = replies
        first_times.append(first)
        batch_times.append(total)

    # Short replies include one final EOS step. Never count trailing batch padding.
    counts = [min(len(ids) + 1, max_new_tokens) for ids in replies]
    decode_steps = max(counts) - 1
    decode_seconds = median(total - first for total, first in zip(batch_times, first_times))
    # The difference can be lost in prefill noise, particularly for large images.
    measurable = decode_steps > 0 and decode_seconds > 0
    decode_rate = (sum(counts) - len(counts)) / decode_seconds if measurable else None
    return {
        "first_seconds": first_times,
        "batch_seconds": batch_times,
        "generated_tokens": sum(counts),
        "one_token_ms": median(first_times) * 1000,
        "elapsed_seconds": median(batch_times),
        "tokens_per_second": sum(counts) / median(batch_times),
        "decode_ms_per_step": 1000 * decode_seconds / decode_steps if measurable else None,
        "decode_tokens_per_second": decode_rate,
        "decode_tokens_per_second_per_request": decode_rate / len(counts) if measurable else None,
        "token_ids": replies,
    }


@torch.inference_mode()
def benchmark(library, checkpoint, workloads, max_new_tokens, repeats):
    def run_examples(generate, nanosgl_model=None):
        results = []
        for name, size in workloads:
            print(f"Timing {library} · {name} · batch {size}", flush=True)
            conversations = [prepare_input_messages(name) for _ in range(size)]
            results.append(
                measure_batch(generate, conversations, max_new_tokens, repeats, nanosgl_model)
            )
        return results

    if library == "transformers":
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        processor = AutoProcessor.from_pretrained(checkpoint)
        model = AutoModelForMultimodalLM.from_pretrained(checkpoint, device_map="auto")
        if model.dtype != torch.bfloat16 or any(
            p.device != torch.device("cuda:0") for p in model.parameters()
        ):
            raise ValueError("Benchmark requires the BF16 checkpoint on one GPU")

        def generate_with_transformers(conversations, max_tokens):
            inputs = processor.apply_chat_template(
                conversations,
                **thinking_config,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)
            output = model.generate(**inputs, do_sample=False, max_new_tokens=max_tokens)
            generated = output[:, inputs.input_ids.shape[1] :].tolist()
            replies = [before_eos(ids) for ids in generated]
            for ids in replies:
                processor.decode(ids)  # Include detokenization, as LLM.chat does.
            return replies

        return run_examples(generate_with_transformers), {
            "device_map": "auto",
            "do_sample": False,
            "attention": model.config.text_config._attn_implementation,
        }

    from nanosgl.core import SamplingParams
    from nanosgl.llm import LLM

    with LLM(checkpoint) as llm:

        def generate_with_nanosgl(conversations, max_tokens):
            replies = llm.chat(
                conversations, SamplingParams(max_tokens=max_tokens), **thinking_config
            )
            return [reply["token_ids"] for reply in replies]

        config = llm.scheduler.config
        return run_examples(generate_with_nanosgl, llm.scheduler.engine.model), {
            "temperature": 0,
            "attention": config.attention_backend,
            "reference": config.reference,
            "max_prefill_tokens": config.max_extend_tokens,
            "max_running_requests": config.max_running_req,
        }


def compare_batches(transformers, nanosgl):
    """Compare delivered tokens for every request, even when reply lengths agree."""
    pairs = zip(transformers["token_ids"], nanosgl["token_ids"], strict=True)
    mismatches = [index for index, (expected, actual) in enumerate(pairs) if expected != actual]
    return {
        "mismatched_rows": mismatches,
        "matching_replies": len(transformers["token_ids"]) - len(mismatches),
        "throughput_ratio": nanosgl["tokens_per_second"] / transformers["tokens_per_second"],
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--examples", nargs="+", choices=EXAMPLES, default=["kv-cache"])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--max-new-tokens", type=int, default=33)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output-root", type=Path, default=Path(".parity/benchmarks"))
    args = parser.parse_args()
    if min(args.batch_sizes) < 1 or args.repeats < 1 or args.max_new_tokens < 2:
        parser.error("Use positive batch sizes and repeats, and at least two new tokens")

    from huggingface_hub import snapshot_download

    started = datetime.now(timezone.utc)
    directory = args.output_root / started.strftime("%Y%m%d-%H%M%S-%fZ")
    directory.mkdir(parents=True)
    print(f"Saving to {directory.resolve()}", flush=True)
    checkpoint = snapshot_download(
        MODEL, revision=REVISION, allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt"]
    )
    workloads = list(product(args.examples, args.batch_sizes))
    rows = [{"example": name, "batch_size": size} for name, size in workloads]
    # End each worker before loading the next 51 GiB checkpoint. This releases
    # CUDA allocations that outlive the model, including library workspaces.
    library_options = {}
    for library in ("transformers", "nanosgl"):
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
            results, library_options[library] = worker.submit(
                benchmark, library, checkpoint, workloads, args.max_new_tokens, args.repeats
            ).result()
        for row, result in zip(rows, results, strict=True):
            row[library] = result

    print(
        "\nInput           Batch Engine         One token ms   Elapsed s   Total tok/s   vs HF   Decode tok/s   Same IDs"
    )
    for row in rows:
        row.update(compare_batches(row["transformers"], row["nanosgl"]))
        for library in ("transformers", "nanosgl"):
            result = row[library]
            speed = result["decode_tokens_per_second"]
            decode = f"{speed:.2f}" if speed is not None else "—"
            matches = (
                f"{row['matching_replies']}/{row['batch_size']}" if library == "nanosgl" else ""
            )
            ratio = f"{row['throughput_ratio']:.2f}x" if library == "nanosgl" else ""
            print(
                f"{row['example']:<15} {row['batch_size']:>5} {library:<12} {result['one_token_ms']:>14.2f}"
                f" {result['elapsed_seconds']:>11.3f} {result['tokens_per_second']:>13.2f} {ratio:>7} {decode:>14} {matches:>10}"
            )
    report = {
        "started": started.isoformat(),
        "model": MODEL,
        "revision": REVISION,
        "environment": execution_environment(),
        "thinking_config": thinking_config,
        "library_options": library_options,
        "max_new_tokens": args.max_new_tokens,
        "repeats": args.repeats,
        "rows": rows,
    }
    path = directory / "results.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved {path}")
    return int(any(row["matching_replies"] != row["batch_size"] for row in rows))


if __name__ == "__main__":
    sys.exit(main())
