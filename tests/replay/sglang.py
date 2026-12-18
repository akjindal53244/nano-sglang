"""Collect stock SGLang Engine results with one engine per sampling seed."""

import base64
import json
import os
import statistics

from .inputs import EXAMPLES, INKLING_MODEL, render_messages
from .runner import decode_final_answer, save_generation_result
from .scores import (
    INKLING_VOCAB_SIZE,
    TOP_PREDICTIONS,
    compare_replies,
    full_vocabulary_kl,
    inside_historical_bounds,
    summarize_scores,
    validate_token_scores,
)

INKLING_IMAGE_TOKEN = "<|unused_200054|>"


# The official RTX PRO 6000 recipe without speculative decoding.
INKLING_ENGINE_OPTIONS = {
    "tp_size": 1,
    "ep_size": 1,
    "attention_backend": "fa4",
    "dtype": "bfloat16",
    "page_size": 128,
    "grammar_backend": "xgrammar",
    "enable_multimodal": True,
    "reasoning_parser": "inkling",
    "tool_call_parser": "inkling2",
}


def prepare_inkling_inputs(request):
    from sglang.srt.entrypoints.openai.serving_inkling import parse_reasoning_effort
    from sglang.srt.parser.inkling_renderer import render_inkling_messages

    messages = render_messages(request)
    # The native renderer emits one sentinel per file. SGLang expands it
    # into one position per patch before the decoder sees the prompt.
    effort = parse_reasoning_effort(request["thinking_config"]["reasoning_effort"])
    prompt = render_inkling_messages(messages, spec="inkling2", reasoning_effort=effort)
    images = [part["image"] for part in messages[-1]["content"] if part["type"] == "image"]
    return prompt, images


def extract_token_scores(result, tokenizer, *, inkling=False):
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

    # SGLang reports image/video cache hashes as ID 0. A text token 0
    # outside these delimiters is real and must be kept.
    vision_start, vision_end = tokenizer.convert_tokens_to_ids(
        ["<|content_image|>", "<|end_message|>"]
        if inkling
        else ["<|vision_start|>", "<|vision_end|>"]
    )
    inside_vision = False
    clipped_positions = []
    for position, token in enumerate(prompt_ids):
        if token == vision_start:
            inside_vision = True
        elif token == vision_end:
            inside_vision = False
        elif inside_vision and token == 0:
            clipped_positions.append(position)

    logprobs = [row[0] for row in prompt_scores[1:] + generated_scores]
    top5 = []
    for phase, length in (("input", len(prompt_scores)), ("output", len(generated_ids))):
        if length == 0:
            # A score-only prefill can expose the next prediction even though
            # it emitted no output token. Only input rows have a target.
            continue
        rows = metadata.get(f"{phase}_top_logprobs") or [None] * length
        if len(rows) != length:
            raise ValueError(f"Misaligned SGLang {phase} top-5 scores")
        for row in rows[1:] if phase == "input" else rows:
            top5.append([[item[1] for item in row], [item[0] for item in row]] if row else None)
    coverage = {"clipped_visual_prompt_positions": clipped_positions}
    if inkling and clipped_positions:
        # The input score for a cache hash is meaningless. Query the checkpoint's
        # image token explicitly at the same row. Keep the engine's IDs intact.
        image_token = tokenizer.convert_tokens_to_ids(INKLING_IMAGE_TOKEN)
        coverage["visual_target_id"] = image_token
        # Hash IDs land in masked padding columns. Keep their -inf scores as
        # diagnostic text only. Real target and top-five scores must be finite.
        coverage["clipped_logprobs"] = []
        for position in clipped_positions:
            masked = logprobs[position - 1]
            coverage["clipped_logprobs"].append("-inf" if masked == -float("inf") else masked)
            [(score, token, _)] = metadata["input_token_ids_logprobs"][position]
            if token != image_token:
                raise ValueError("SGLang did not score the requested image token")
            logprobs[position - 1] = score
    unscored = set() if inkling else set(clipped_positions)
    return {
        "prompt_ids": prompt_ids,
        "generated_ids": generated_ids,
        "logprobs": logprobs,
        "top5": top5,
        "coverage": {
            **coverage,
            "positions": len(logprobs),
            "scored": sum(
                score is not None and position not in unscored
                for position, score in enumerate(logprobs, start=1)
            ),
            "top5": sum(row is not None and len(row[0]) == TOP_PREDICTIONS for row in top5),
        },
    }


def generate_with_sglang(engine, tokenizer, request, replay_ids=None):
    """Run free generation or score an existing continuation in one prefill."""
    inkling = request["model"] == INKLING_MODEL
    if inkling:
        prompt_ids, images = prepare_inkling_inputs(request)
        inputs = {"input_ids": prompt_ids + (replay_ids or [])}
        if images:
            inputs["image_data"] = images
            inputs["token_ids_logprob"] = [tokenizer.convert_tokens_to_ids(INKLING_IMAGE_TOKEN)]
    else:
        messages = render_messages(request)
        content = messages[-1]["content"]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **request["thinking_config"]
        )
        inputs = {"prompt": prompt}
        media_type = content[0]["type"]
        if media_type != "text":
            inputs[f"{media_type}_data"] = content[0][media_type]

    sampling = dict(request["sampling"], max_new_tokens=request["max_new_tokens"])
    if replay_ids is not None:
        # Score-only requests expose input logprobs, including the final EOS.
        sampling = {"max_new_tokens": 0}
    result = engine.generate(
        **inputs,
        sampling_params=sampling,
        return_logprob=True,
        logprob_start_len=0,
        top_logprobs_num=TOP_PREDICTIONS,
    )
    trace = extract_token_scores(result, tokenizer, inkling=inkling)
    if replay_ids is not None:
        if trace["generated_ids"] or trace["prompt_ids"][-len(replay_ids) :] != replay_ids:
            raise ValueError("SGLang did not score the complete Transformers continuation")
        trace["prompt_ids"] = trace["prompt_ids"][: -len(replay_ids)]
        trace["generated_ids"] = replay_ids
    if inkling and request["seed"] is not None:
        # The greedy run already records all prompt rows.
        for key in ("logprobs", "top5"):
            trace[key] = trace[key][len(trace["prompt_ids"]) - 1 :]
        count = len(trace["generated_ids"])
        trace["coverage"].update(positions=count, scored=count, top5=count)
        trace["coverage"].pop("clipped_logprobs", None)
    if replay_ids is not None:
        return trace
    finish = result["meta_info"]["finish_reason"]
    stop_reason = {"stop": "eos", "length": "length"}[finish["type"]]
    if inkling and (trace["generated_ids"][-1] == tokenizer.eos_token_id) != (stop_reason == "eos"):
        raise ValueError("SGLang stop reason disagrees with the last generated token")
    return {
        **trace,
        "answer": decode_final_answer(tokenizer, result["output_ids"], request["model"]),
        "stop_reason": stop_reason,
        "finish_reason": finish,
    }


def run_sglang(runs, saved_results):
    """The official engine owns preprocessing, scheduling, kernels and sampling."""
    first = runs[0][0]
    inkling = first["model"] == INKLING_MODEL
    missing = [i for i, (_, path) in enumerate(runs) if path not in saved_results]
    references = {}
    if inkling:
        for _, path in runs:
            reference_path = path.with_name(path.name.replace("sglang-", "transformers-", 1))
            if reference_path in saved_results:
                ids = saved_results[reference_path]["generated_ids"]
                saved = saved_results.get(path, {})
                if ids != saved.get("replay", saved).get("generated_ids"):
                    references[path] = ids
    if not missing and not references:
        return

    import sglang
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    checkpoint = os.getenv("NANOSGL_INKLING_PATH") if inkling else None
    if not checkpoint:
        checkpoint = snapshot_download(first["model"], revision=first["revision"])
    seed = first["seed"]
    example_order = [request["example_name"] for request, _ in runs]
    engine_options = {} if seed is None else {"random_seed": seed}
    if inkling:
        engine_options.update(INKLING_ENGINE_OPTIONS)
    # SGLang seeds the engine once. To resume sampling, reproduce earlier draws
    # in order without overwriting the saved results. Greedy inputs are independent.
    pending = (
        runs[: missing[-1] + 1] if seed is not None and missing else [runs[i] for i in missing]
    )
    reports = dict(saved_results)
    with sglang.Engine(model_path=checkpoint, **engine_options) as engine:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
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
                "sampling_backend",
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
            report.update(
                version=sglang.__version__,
                request=request,
                example_order=example_order,
                server_args=options,
            )
            reports[path] = report
            save_generation_result(path, report)

        # Run every independent draw before any extra scoring request.
        for request, path in runs:
            if path not in references:
                continue
            if reports[path]["generated_ids"] == references[path]:
                if reports[path].pop("replay", None) is not None:
                    save_generation_result(path, reports[path])
                continue
            print(f"Scoring Transformers reply · {request['example_name']}", flush=True)
            replay = generate_with_sglang(engine, tokenizer, request, references[path])
            if replay.pop("prompt_ids") != reports[path]["prompt_ids"]:
                raise ValueError("SGLang replay changed the prompt")
            replay["method"] = "score-only prefill"
            reports[path]["replay"] = replay
            save_generation_result(path, reports[path])


def score_reply_distributions(engine, reference_path):
    """Measure full KL on the Transformers reply, separately from free generation."""
    import numpy as np
    from sglang.srt.managers.io_struct import GenerateReqInput

    trace = json.loads(reference_path.read_text())
    prompt, images = prepare_inkling_inputs(trace["request"])
    reply = trace["generated_ids"]
    prompt_length = len(trace["prompt_ids"])
    # Greedy files also contain prompt predictions. The last R rows always
    # predict the R generated tokens, including EOS.
    trace_shape = (len(trace["logprobs"]), INKLING_VOCAB_SIZE)
    logits = np.memmap(reference_path.with_suffix(".f32"), np.float32, "r", shape=trace_shape)
    logits = logits[-len(reply) :]
    divergence = []
    # Each returned row has 200,058 IDs and as many log-probabilities. Limit
    # host memory by requesting a suffix of an increasingly long prefix.
    for start in range(0, len(reply), 96):
        end = min(start + 96, len(reply))
        request = GenerateReqInput(
            input_ids=prompt + reply[:end],
            image_data=images or None,
            sampling_params={"max_new_tokens": 0},
            return_logprob=True,
            logprob_start_len=prompt_length + start - 1,
            top_logprobs_num=INKLING_VOCAB_SIZE,
            return_flat_raw_top_logprobs=True,
            return_flat_raw_top_logprobs_b64=True,
        )
        # Use SGLang's flat response format. Engine.generate only exposes
        # the nested format, which builds one Python tuple per vocabulary ID.
        stream = engine.tokenizer_manager.generate_request(request, None)
        result = engine.loop.run_until_complete(anext(stream))
        metadata = result["meta_info"]
        targets = metadata["input_token_logprobs"][1:]
        if (
            result["output_ids"]
            or metadata["prompt_tokens"] != prompt_length + end
            or [token for _, token, _ in targets] != reply[start:end]
        ):
            raise ValueError("SGLang returned different targets for full KL")
        shape = (end - start, INKLING_VOCAB_SIZE)
        ids = np.frombuffer(base64.b64decode(metadata["input_top_logprobs_idx_flat_b64"]), np.int32)
        values = np.frombuffer(
            base64.b64decode(metadata["input_top_logprobs_val_flat_b64"]), np.float32
        )
        # SGLang sorts columns by probability. Scatter back to vocabulary order.
        scores = np.full(shape, np.nan, np.float32)
        np.put_along_axis(scores, ids.reshape(shape), values.reshape(shape), axis=1)
        target_scores = scores[np.arange(end - start), reply[start:end]]
        if not np.array_equal(target_scores, [score for score, _, _ in targets]):
            raise ValueError("Target and vocabulary rows disagree")
        if not np.isfinite(scores).all():
            raise ValueError("Missing or nonfinite SGLang vocabulary scores")
        divergence.extend(full_vocabulary_kl(logits[start:end], scores).tolist())
    return divergence


def measure_inkling_reply_kl(result_paths):
    """Run score-only requests after all draws so measurement cannot affect sampling."""
    import sglang
    from huggingface_hub import snapshot_download

    first = json.loads(result_paths[0]["transformers"].read_text())["request"]
    checkpoint = os.getenv("NANOSGL_INKLING_PATH") or snapshot_download(
        first["model"], revision=first["revision"]
    )
    with sglang.Engine(model_path=checkpoint, **INKLING_ENGINE_OPTIONS) as engine:
        for paths in result_paths:
            path = paths["sglang"]
            trace = json.loads(path.read_text())
            print(f"Scoring the complete vocabulary for {path}", flush=True)
            trace["reply_kl"] = score_reply_distributions(engine, paths["transformers"])
            path.write_text(json.dumps(trace, allow_nan=False, separators=(",", ":")) + "\n")


def compare_with_sglang(reference, result, reference_library="transformers"):
    """Distinguish free generation from scoring a shared Transformers history."""
    row = compare_replies(reference, result, "reference", "sglang")
    shared_prefix_length = 0
    for left, right in zip(reference["generated_ids"], result["generated_ids"]):
        if left != right:
            break
        shared_prefix_length += 1
    row["shared_generated_prefix"] = shared_prefix_length
    row["sglang_prompt_tokens"] = len(result["prompt_ids"])
    coverage = result["coverage"]
    clipped = coverage["clipped_visual_prompt_positions"]
    row["clipped_prompt_tokens"] = len(clipped)
    if reference["request"]["model"] == INKLING_MODEL:
        # Verify all IDs, including image locations and patch counts. This
        # checks the prompt layout but cannot prove identical pixel features.
        prompt = result["prompt_ids"].copy()
        for position in clipped:
            prompt[position] = coverage["visual_target_id"]
        row["prompt_layout_match"] = prompt == reference["prompt_ids"]
        if not row["prompt_layout_match"]:
            return dict(row, unavailable="Different prompt layouts")

        prompt_targets = prompt[1:] if row["seed"] is None else []
        for trace in (reference, result, reference.get("replay"), result.get("replay")):
            if trace is not None:
                validate_token_scores(
                    prompt_targets + trace["generated_ids"], trace["logprobs"], trace["top5"]
                )
        shared_count = len(prompt_targets) + shared_prefix_length
        prefill = len(prompt_targets) + 1
        if shared_count:
            # Predictions still have the same history at the first disagreement.
            predictions = shared_count + int(
                shared_prefix_length
                < min(len(reference["generated_ids"]), len(result["generated_ids"]))
            )
            row["free_prefix"] = summarize_scores(
                reference, result, prefill, shared_count, distribution_positions=predictions
            )
            row["free_prefix"]["distribution_positions"] = predictions

        # Free replies remain unchanged. When they diverge both models can
        # separately score the same continuation, including the stop token.
        reference_trace = reference.get("replay", reference)
        sglang_trace = result.get("replay", result)
        row["reference_replayed"] = reference_trace is not reference
        row["replayed"] = sglang_trace is not result
        if reference_trace["generated_ids"] != sglang_trace["generated_ids"]:
            return dict(row, unavailable="No common replay")
        if "reply_kl" in result and (
            reference_library == "transformers"
            or reference_trace.get("exact_logits", -1) == reference_trace.get("raw_logits")
        ):
            # The extra pass uses Transformers logits. It also applies to
            # nanosgl only when every corresponding raw logit was identical.
            divergence = result["reply_kl"]
            if len(divergence) != len(reference_trace["generated_ids"]):
                raise ValueError("Incomplete SGLang reply KL")
            row.update(reply_kl_mean=statistics.fmean(divergence), reply_kl_max=max(divergence))
        return row | summarize_scores(reference_trace, sglang_trace, prefill)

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
    rows = []
    for run in results:
        for library in ("transformers", "nanosgl"):
            if library in run:
                row = compare_with_sglang(run[library], run["sglang"], library)
                rows.append(dict(reference=library, **row))
                if "positions" in row and run[library]["request"]["model"] != INKLING_MODEL:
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
