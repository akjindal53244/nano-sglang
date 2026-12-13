"""Collect stock SGLang Engine results with one engine per sampling seed."""

from .inputs import EXAMPLES, prepare_input_messages
from .runner import decode_final_answer, save_generation_result
from .scores import (
    TOP_PREDICTIONS,
    compare_replies,
    inside_historical_bounds,
    summarize_scores,
    validate_token_scores,
)


def extract_token_scores(result, tokenizer):
    """Align each native prediction with its target in prompt_ids[1:] + generated_ids."""
    metadata = result["meta_info"]
    prompt_scores = metadata["input_token_logprobs"]
    prompt_ids = [token for _, token, _ in prompt_scores]
    generated_ids = result["output_ids"]
    generated_scores = metadata["output_token_logprobs"]
    if (
        len(prompt_scores) != metadata["prompt_tokens"]
        or [row[1] for row in generated_scores] != generated_ids
    ):
        raise ValueError("SGLang token IDs and log-probabilities do not align")

    # SGLang reports image/video cache hashes as ID 0. Keep its original rows,
    # and flag those prompt positions so we never score them as real targets.
    vision_start, vision_end = tokenizer.convert_tokens_to_ids(
        ["<|vision_start|>", "<|vision_end|>"]
    )
    inside_vision = False
    clipped_positions = set()
    for position, token in enumerate(prompt_ids):
        if token == vision_start:
            inside_vision = True
        elif token == vision_end:
            inside_vision = False
        elif inside_vision and token == 0:
            clipped_positions.add(position)

    logprobs = [row[0] for row in prompt_scores[1:] + generated_scores]
    top5 = []
    for phase, length in (("input", len(prompt_scores)), ("output", len(generated_ids))):
        rows = metadata.get(f"{phase}_top_logprobs") or [None] * length
        if len(rows) != length:
            raise ValueError(f"Misaligned SGLang {phase} top-5 scores")
        for row in rows[1:] if phase == "input" else rows:
            top5.append([[item[1] for item in row], [item[0] for item in row]] if row else None)
    return {
        "prompt_ids": prompt_ids,
        "generated_ids": generated_ids,
        "logprobs": logprobs,
        "top5": top5,
        "coverage": {
            "clipped_visual_prompt_positions": sorted(clipped_positions),
            "positions": len(logprobs),
            "scored": sum(
                score is not None and position not in clipped_positions
                for position, score in enumerate(logprobs, start=1)
            ),
            "top5": sum(row is not None and len(row[0]) == TOP_PREDICTIONS for row in top5),
        },
    }


def generate_with_sglang(engine, tokenizer, request):
    """Render the checkpoint template and let SGLang decode the original media."""
    input_messages = prepare_input_messages(request["example_name"], model=request["model"])
    prompt = tokenizer.apply_chat_template(
        input_messages, tokenize=False, add_generation_prompt=True, **request["thinking_config"]
    )
    content = input_messages[-1]["content"]
    first_user_item = content[0] if isinstance(content, list) else {"type": "text"}
    media_type = first_user_item["type"]
    media_inputs = (
        {} if media_type == "text" else {f"{media_type}_data": first_user_item[media_type]}
    )
    result = engine.generate(
        prompt=prompt,
        **media_inputs,
        sampling_params=dict(request["sampling"], max_new_tokens=request["max_new_tokens"]),
        return_logprob=True,
        logprob_start_len=0,
        top_logprobs_num=TOP_PREDICTIONS,
    )
    finish = result["meta_info"]["finish_reason"]
    stop_reason = {"stop": "eos", "length": "length"}[finish["type"]]
    return {
        **extract_token_scores(result, tokenizer),
        "answer": decode_final_answer(tokenizer, result["output_ids"]),
        "stop_reason": stop_reason,
        "finish_reason": finish,
    }


def run_sglang(runs, saved_results):
    """The official engine owns preprocessing, scheduling, kernels and sampling."""
    missing = [i for i, (_, path) in enumerate(runs) if path not in saved_results]
    if not missing:
        return

    import sglang
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    request = runs[0][0]
    checkpoint = snapshot_download(request["model"], revision=request["revision"])
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    seed = runs[0][0]["seed"]
    example_order = [request["example_name"] for request, _ in runs]
    engine_options = {} if seed is None else {"random_seed": seed}
    # SGLang seeds the engine once. To resume sampling, reproduce earlier draws
    # in order without overwriting the saved results. Greedy inputs are independent.
    pending = [runs[i] for i in missing] if seed is None else runs[: missing[-1] + 1]
    with sglang.Engine(model_path=checkpoint, **engine_options) as engine:
        # Only record inference settings. A full ServerArgs dump can include secrets.
        resolved = engine.server_args.resolved_dict()
        options = {
            name: resolved[name]
            for name in (
                "attention_backend",
                "prefill_attention_backend",
                "decode_attention_backend",
                "linear_attn_backend",
                "linear_attn_prefill_backend",
                "linear_attn_decode_backend",
                "mamba_ssm_dtype",
                "chunked_prefill_size",
                "disable_cuda_graph",
                "disable_radix_cache",
                "disable_overlap_schedule",
                "dtype",
                "tp_size",
                "random_seed",
            )
            if name in resolved
        }
        for request, path in pending:
            print(f"Running {path.stem} · {request['example_name']}", flush=True)
            report = generate_with_sglang(engine, tokenizer, request)
            if path in saved_results:
                if report["generated_ids"] != saved_results[path]["generated_ids"]:
                    raise ValueError(
                        f"SGLang sample changed at {path}. Rerun the seed without --reuse."
                    )
                continue
            save_generation_result(
                path,
                dict(
                    report,
                    version=sglang.__version__,
                    request=request,
                    example_order=example_order,
                    server_args=options,
                ),
            )


def compare_with_sglang(reference, result):
    """Compare rankings through the decision that produced the first different token.

    SGLang does not expose the visual tensors. Its image placeholders can
    include cache hashes, so comparing reported prompt IDs alone is unsafe.
    """
    row = compare_replies(reference, result, "reference", "sglang")
    shared_prefix_length = 0
    for left, right in zip(reference["generated_ids"], result["generated_ids"]):
        if left != right:
            break
        shared_prefix_length += 1
    row["shared_generated_prefix"] = shared_prefix_length
    row["sglang_prompt_tokens"] = len(result["prompt_ids"])
    row["clipped_prompt_tokens"] = len(result["coverage"]["clipped_visual_prompt_positions"])
    if (
        "media" in EXAMPLES[row["example_name"]]
        or not row["prompt_ids_match"]
        or row["seed"] is not None
    ):
        return row

    # At the first disagreement the histories are still identical. Compare
    # the distributions there, but never subtract scores of different tokens.
    prompt_targets = reference["prompt_ids"][1:]
    count = len(prompt_targets) + shared_prefix_length
    both_predicted = shared_prefix_length < min(
        len(reference["generated_ids"]), len(result["generated_ids"])
    )
    predictions = count + int(both_predicted)
    if any(value is None for key in ("logprobs", "top5") for value in result[key][:predictions]):
        return dict(row, unavailable="SGLang did not return all requested scores")
    for trace in (reference, result):
        targets = prompt_targets + trace["generated_ids"]
        validate_token_scores(
            targets[:predictions], trace["logprobs"][:predictions], trace["top5"][:predictions]
        )
    row["distribution_positions"] = predictions
    return row | summarize_scores(
        reference, result, row["prompt_tokens"], count, distribution_positions=predictions
    )


def write_sglang_report(results, output_dir, mode):
    """Record each independent comparison, including unverified visual histories."""
    import json

    rows = []
    for run in results:
        for library in ("transformers", "nanosgl"):
            if library in run:
                row = compare_with_sglang(run[library], run["sglang"])
                rows.append(dict(reference=library, **row))
                if "positions" in row:
                    print(
                        f"  Exact scores: {row['scores_match']} · shared scores inside historical dense bounds: {inside_historical_bounds(row)}"
                    )
                print(
                    f"SGLang vs {library} · {row['example_name']} · same answer {row['same_answer']} · same IDs {row['same_ids']}"
                )
    # A single example stores raw engine outputs and comparisons side by side.
    path = output_dir / f"sglang-{mode}-comparison.json"
    path.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print(f"Saved {path}")
