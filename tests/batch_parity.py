"""Native Qwen3.8 batch comparisons for tests/run_parity.py --batch-sizes or --mixed."""

import json
import sys
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.parity import run_transformers_isolated
from tests.replay.inputs import MODEL, REVISION, prepare_generation_request, prepare_input_messages
from tests.replay.runner import generate_with_nanosgl, save_generation_result
from tests.replay.scores import (
    compare_full_distributions,
    compare_top_predictions,
    compare_with_transformers,
    exact_parity,
    summarize_scores,
)


def compare_row(reference, result, paths, vocab_size):
    """A split in free generation always fails. Only identical histories have comparable KL."""
    row = compare_with_transformers(reference, result)
    if not row["prompt_ids_match"]:
        return row
    prompt = len(reference["prompt_ids"]) - 1 if row["seed"] is None else 0
    for trace, path in zip((reference, result), paths, strict=True):
        if path.stat().st_size != (prompt + len(trace["generated_ids"])) * vocab_size * 4:
            raise ValueError("Incomplete full-vocabulary scores")
    positions = len(reference["logprobs"])
    if not row["same_ids"]:
        # Different targets can still follow the same history at the first disagreement.
        pairs = zip(reference["generated_ids"], result["generated_ids"])
        split = next((i for i, (left, right) in enumerate(pairs) if left != right), None)
        shared = (
            min(len(reference["logprobs"]), len(result["logprobs"]))
            if split is None
            else prompt + split
        )
        positions = shared + int(split is not None)
        row["distribution_positions"] = positions
        if shared:
            row.update(
                summarize_scores(
                    reference, result, prompt + 1, shared, distribution_positions=positions
                )
            )
        else:
            row.update(
                positions=0, **compare_top_predictions(reference["top5"][:1], result["top5"][:1])
            )
        for path in paths:  # Discard only incomparable tails of the temporary score files.
            with path.open("r+b") as scores:
                scores.truncate(positions * vocab_size * 4)
        row["scores_match"] = False
    row.update(compare_full_distributions(*paths, positions))
    return row


def run_batches(args, directory, temperature):
    import torch
    from huggingface_hub import snapshot_download
    from nanosgl.llm import LLM

    seeds = args.seeds if temperature else [None]
    batches = (
        [args.examples]
        if args.mixed
        else [[example] * size for example, size in product(args.examples, args.batch_sizes)]
    )
    jobs = []
    for examples, seed in product(batches, seeds):
        name = "mixed" if args.mixed else examples[0]
        folder = directory / f"{name}-b{len(examples)}-{seed if seed is not None else 'greedy'}"
        folder.mkdir()
        jobs.append(
            [
                (
                    prepare_generation_request(example, args.max_new_tokens, seed),
                    folder / f"transformers-{index}.json",
                )
                for index, example in enumerate(examples)
            ]
        )

    checkpoint = snapshot_download(
        MODEL, revision=REVISION, allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt"]
    )
    rows = []
    with TemporaryDirectory(dir=directory) as temp, torch.inference_mode():
        scratch = Path(temp)
        run_transformers_isolated(jobs, scratch)
        with LLM(checkpoint, max_extend_tokens=args.max_prefill_length) as llm:
            for batch in jobs:
                requests, reference_paths = zip(*batch, strict=True)
                folder = reference_paths[0].parent
                print("Running nanosgl", folder.name, flush=True)
                prompts = (
                    llm.encoder.encode(
                        prepare_input_messages(item["example_name"]), **item["thinking_config"]
                    )
                    for item in requests
                )
                paths = [scratch / f"nanosgl-{index}" for index in range(len(batch))]
                with ExitStack() as files:
                    scores = [files.enter_context(path.open("wb")) for path in paths]
                    traces = generate_with_nanosgl(llm, requests, prompts, scores)
                for index, result in enumerate(traces):
                    save_generation_result(folder / f"nanosgl-{index}.json", result)
                    path = reference_paths[index]
                    reference = json.loads(path.read_text())
                    pair = scratch / f"{folder.name}-{path.stem}", paths[index]
                    row = compare_row(
                        reference, result, pair, llm.scheduler.config.model_config.vocab_size
                    )
                    row.update(
                        batch_size=len(requests),
                        batch_layout=result["batch_layout"],
                        max_prefill_length=llm.scheduler.config.max_extend_tokens,
                        index=index,
                        pair="Transformers / nanosgl",
                        status="Pass" if exact_parity(row) else "Fail",
                        transformers_reasoning=reference["reasoning_tokens"],
                        nanosgl_reasoning=result["reasoning_tokens"],
                    )
                    rows.append(row)
                    for path in pair:
                        path.unlink()
                    print(
                        index,
                        row["status"].upper(),
                        row.get("error", ""),
                        "max full KL",
                        row.get("full_kl_max"),
                        flush=True,
                    )
    return rows


if __name__ == "__main__":
    from tests.run_parity import main

    raise SystemExit(main(batch=True))
