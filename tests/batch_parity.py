"""Score native Qwen3.8 batches against Transformers. Each row is an independent request.

python tests/batch_parity.py --examples france kv-cache --batch-sizes 2 8 32
python tests/batch_parity.py --examples france kv-cache --mixed
python tests/batch_parity.py --temperature 1 --seeds 42
"""

import argparse
import json
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.parity import DEFAULT_SEEDS
from tests.replay.inputs import (
    EXAMPLES,
    MODEL,
    MODELS,
    REVISION,
    prepare_generation_request,
    prepare_input_messages,
)
from tests.replay.runner import decode_final_answer, execution_environment, save_generation_result
from tests.replay.scores import (
    SCORE_TILE_ROWS,
    compare_full_distributions,
    compare_top_predictions,
    compare_with_transformers,
    exact_parity,
    record_token_scores,
    score_prompt_tokens,
    summarize_scores,
)
from tests.run_parity import write_dashboard

EOS_IDS = MODELS[MODEL]["eos_ids"]


def new_trace(request, prompt_ids):
    return {
        "request": request,
        "prompt_ids": prompt_ids,
        "generated_ids": [],
        "logprobs": [],
        "top5": [],
    }


def finish_trace(trace, tokenizer):
    tokens = trace["generated_ids"]
    trace["answer"] = decode_final_answer(tokenizer, tokens)
    trace["stop_reason"] = "eos" if tokens[-1] in EOS_IDS else "length"
    marker = MODELS[MODEL]["end_thinking_id"]
    trace["reasoning_tokens"] = tokens.index(marker) if marker in tokens else None


@torch.inference_mode()
def run_transformers(checkpoint, jobs, scratch):
    """Use the public generate call. Keep the last hidden layer only for prompt scoring."""
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    processor = AutoProcessor.from_pretrained(checkpoint)
    model = AutoModelForMultimodalLM.from_pretrained(checkpoint, device_map="auto")
    if model.dtype != torch.bfloat16:
        raise ValueError("Expected the official BF16 checkpoint")
    for directory, requests in jobs:
        print("Transformers", directory.name, flush=True)
        request = requests[0]  # Same generation parameters for the whole batch.
        inputs = processor.apply_chat_template(
            [prepare_input_messages(item["example_name"]) for item in requests],
            **request["thinking_config"],
            processor_kwargs={"padding": True, "padding_side": "left"},
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        options = {"do_sample": False}
        if request["seed"] is not None:
            torch.manual_seed(request["seed"])
            options = dict(request["sampling"], do_sample=True)
            del options["presence_penalty"]  # Zero, unsupported by Transformers.
        prompt_hidden = []

        def capture_prompt(_module, _inputs, output):
            if not prompt_hidden and not options["do_sample"]:
                prompt_hidden.append(output)  # [batch, prompt length, hidden]

        with model.model.language_model.norm.register_forward_hook(capture_prompt):
            generation = model.generate(
                **inputs,
                **options,
                max_new_tokens=request["max_new_tokens"],
                return_dict_in_generate=True,
                output_logits=True,
            )
        padded_width = inputs.input_ids.shape[1]
        for index, item in enumerate(requests):
            # Left padding belongs to neither the prompt nor its scores. Each
            # continuation starts at the common batch width and ends at its own EOS.
            ids = inputs.input_ids[index, inputs.attention_mask[index].bool()]
            trace = new_trace(item, ids.tolist())
            reply = generation.sequences[index, padded_width:]
            for token in reply.tolist():
                trace["generated_ids"].append(token)
                if token in EOS_IDS:
                    break
            with (scratch / f"{directory.name}-{index}").open("wb") as scores:
                targets = trace["logprobs"], trace["top5"], scores
                if prompt_hidden:
                    score_prompt_tokens(
                        model.lm_head, prompt_hidden[0][index, -len(ids) : -1], ids[1:], *targets
                    )
                count = len(trace["generated_ids"])
                for start in range(0, count, SCORE_TILE_ROWS):
                    end = min(start + SCORE_TILE_ROWS, count)
                    # Each generation step contains [batch, vocabulary] logits.
                    logits = torch.stack([step[index] for step in generation.logits[start:end]])
                    record_token_scores(logits, reply[start:end], *targets)
            finish_trace(trace, processor.tokenizer)
            save_generation_result(directory / f"transformers-{index}.json", trace)
        del generation, inputs


def generate_nanosgl(llm, requests, scores):
    """Map each scheduled token to its original request, even as the batch shrinks."""
    from nanosgl import engine
    from nanosgl import model as decoder
    from nanosgl.core import SamplingParams
    from nanosgl.media import MediaPrompt

    traces = []

    def encode_prompts():
        for item in requests:
            messages = prepare_input_messages(item["example_name"])
            prompt = llm.encoder.encode(messages, **item["thinking_config"])
            ids = prompt.input_ids if isinstance(prompt, MediaPrompt) else prompt
            traces.append(new_trace(item, ids))
            yield prompt

    request = requests[0]
    runtime = llm.scheduler.engine
    model, forward_batch = runtime.model, runtime.forward_batch
    normalize, sample = decoder.add_and_normalize, engine.sample
    batch = None

    def observe_batch(scheduled):
        # Graph replay bypasses model.forward but always goes through the engine.
        nonlocal batch
        batch = scheduled
        return forward_batch(batch)

    def observe_hidden(norm, *args):
        hidden, residual = normalize(norm, *args)
        if norm is model.norm and batch.is_prefill and request["seed"] is None:
            # Packed [sum(chunk lengths), hidden]. Each row predicts the next
            # token, including the first prompt token of the following chunk.
            start = 0
            for chunk in batch.requests:
                trace = traces[chunk.uid]
                # Scheduler lengths count physical rows, including left padding.
                # The trace indexes the unpadded prompt that the client submitted.
                first = max(chunk.cached_len, chunk.left_padding)
                begin = start + first - chunk.cached_len
                labels = chunk.input_ids[first + 1 : chunk.scheduled_len + 1]
                if labels:
                    score_prompt_tokens(
                        model.lm_head,
                        hidden[begin : begin + len(labels)],
                        torch.tensor(labels, device=hidden.device),
                        trace["logprobs"],
                        trace["top5"],
                        scores[chunk.uid],
                    )
                start += chunk.num_new_tokens
        return hidden, residual

    def observe_sample(logits, sampling_args):
        tokens = sample(logits, sampling_args)
        for index, (chunk, emits) in enumerate(zip(batch.requests, batch.emits_token, strict=True)):
            trace = traces[chunk.uid]
            reply = trace["generated_ids"]
            if not emits or len(reply) == params.max_tokens or (reply and reply[-1] in EOS_IDS):
                continue  # An overlapped decode can run one extra step after EOS.
            reply.append(tokens[index].item())
            record_token_scores(
                logits[index : index + 1],
                tokens[index : index + 1],
                trace["logprobs"],
                trace["top5"],
                scores[chunk.uid],
            )
        return tokens

    if request["seed"] is not None:
        torch.manual_seed(request["seed"])
    params = SamplingParams(
        max_tokens=request["max_new_tokens"],
        **{
            key: value
            for key, value in request["sampling"].items()
            if key in ("temperature", "top_k", "top_p")
        },
    )
    with (
        patch.object(runtime, "forward_batch", observe_batch),
        patch.object(decoder, "add_and_normalize", observe_hidden),
        patch.object(engine, "sample", observe_sample),
    ):
        replies = llm.generate(encode_prompts(), params)
    for trace, reply in zip(traces, replies, strict=True):
        finish_trace(trace, llm.tokenizer)
        trace["batch_layout"] = "uniform" if batch.uniform else "continuous"
        ids = trace["generated_ids"]
        if reply["token_ids"] != (ids[:-1] if trace["stop_reason"] == "eos" else ids):
            raise ValueError("Scored tokens differ from the delivered reply")
    return traces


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


@torch.inference_mode()
def run_nanosgl(checkpoint, jobs, scratch, max_prefill_length):
    from nanosgl.llm import LLM

    rows = []
    with LLM(checkpoint, max_extend_tokens=max_prefill_length) as llm:
        for directory, requests in jobs:
            print("nanosgl", directory.name, flush=True)
            paths = [scratch / f"nanosgl-{index}" for index in range(len(requests))]
            with ExitStack() as files:
                scores = [files.enter_context(path.open("wb")) for path in paths]
                traces = generate_nanosgl(llm, requests, scores)
            for index, result in enumerate(traces):
                save_generation_result(directory / f"nanosgl-{index}.json", result)
                reference = json.loads((directory / f"transformers-{index}.json").read_text())
                pair = scratch / f"{directory.name}-{index}", paths[index]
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


def parse_arguments(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--examples", nargs="+", choices=EXAMPLES, default=["france", "kv-cache"])
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[2],
        help="Repeat each example this many times per batch (default 2)",
    )
    layout.add_argument("--mixed", action="store_true", help="Batch the examples once, in order")
    parser.add_argument("--temperature", type=float, choices=[0, 1], default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--max-prefill-length", type=int, help="nanosgl prefill token budget")
    parser.add_argument("--output-root", type=Path, default=Path(".parity/batches"))
    args = parser.parse_args(argv)
    if (
        min(args.batch_sizes) < 1
        or args.max_new_tokens < 1
        or (args.max_prefill_length is not None and args.max_prefill_length < 1)
    ):
        parser.error("Batch sizes and generation budget must be positive")
    if any(
        len(set(items)) != len(items) for items in (args.examples, args.batch_sizes, args.seeds)
    ):
        parser.error("Examples, batch sizes and seeds must be distinct")
    return args


def main(argv=None):
    from huggingface_hub import snapshot_download

    args = parse_arguments(argv)
    seeds = args.seeds if args.temperature else [None]
    started = datetime.now(timezone.utc)
    directory = args.output_root / started.strftime("%Y%m%d-%H%M%S-%fZ")
    print("Saving", directory.resolve(), flush=True)
    jobs = []
    batches = (
        [args.examples]
        if args.mixed
        else [[example] * size for example, size in product(args.examples, args.batch_sizes)]
    )
    for examples, seed in product(batches, seeds):
        name = "mixed" if args.mixed else examples[0]
        folder = directory / f"{name}-b{len(examples)}-{seed if seed is not None else 'greedy'}"
        folder.mkdir(parents=True)
        requests = [
            prepare_generation_request(example, args.max_new_tokens, seed) for example in examples
        ]
        jobs.append((folder, requests))
    checkpoint = snapshot_download(
        MODEL, revision=REVISION, allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt"]
    )
    with TemporaryDirectory(dir=directory) as temp:
        # Keep only one 27B model in GPU memory at a time.
        worker = get_context("spawn").Process(
            target=run_transformers, args=(checkpoint, jobs, Path(temp))
        )
        worker.start()
        worker.join()
        if worker.exitcode:
            raise SystemExit(f"Transformers exited with code {worker.exitcode}")
        rows = run_nanosgl(checkpoint, jobs, Path(temp), args.max_prefill_length)
    failures = sum(row["status"] == "Fail" for row in rows)
    job = {
        "model": MODEL,
        "temperature": args.temperature,
        "rows": rows,
        "skipped": [],
        "status": "Fail" if failures else "Pass",
    }
    write_dashboard(
        directory,
        {
            "started": started.isoformat(),
            "finished": datetime.now(timezone.utc).isoformat(),
            "environment": execution_environment(),
            "libraries": ["transformers", "nanosgl"],
            "reused": [],
            "seeds": args.seeds if args.temperature else [],
            "jobs": [job],
        },
    )
    print(f"{len(rows)} rows, {failures} failed. Saved {directory / 'report.html'}")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
