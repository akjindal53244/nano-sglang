"""Collect token scores with the same request and independent generation in each library."""

import json
import os
import platform
import subprocess
from contextlib import ExitStack, nullcontext
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from unittest.mock import patch

from .inputs import INKLING_MODEL, render_messages
from .scores import (
    SCORE_TILE_ROWS,
    compare_full_distributions,
    reasoning_token_count,
    record_token_scores,
    score_prompt_tokens,
)

# The 16K text prompt exhausts 96 GiB in eager attention. Keep every token
# and bound the number of query rows. Raw images cannot be split this way.
INKLING_TEXT_CHUNK_SIZE = 4096


def decode_final_answer(tokenizer, token_ids, model=None):
    """Separate the answer from the reasoning. Keep every token for parity."""
    if model == INKLING_MODEL:
        # Inkling emits separate thinking and text messages. Preserve the
        # generated control IDs for comparison, but show only the text reply.
        reply = tokenizer.decode(token_ids, skip_special_tokens=False)
        return " ".join(
            part.partition("<|end_message|>")[0].strip()
            for part in reply.split("<|content_text|>")[1:]
        )
    end_thinking_id = tokenizer.convert_tokens_to_ids("</think>")
    if end_thinking_id not in token_ids:
        return ""
    return tokenizer.decode(
        token_ids[token_ids.index(end_thinking_id) + 1 :], skip_special_tokens=True
    ).strip()


def new_trace(request, prompt_ids):
    return {
        "request": request,
        "prompt_ids": prompt_ids,
        "generated_ids": [],
        "logprobs": [],
        "top5": [],
    }


def finish_trace(trace, tokenizer, eos_ids):
    tokens = trace["generated_ids"]
    trace["answer"] = decode_final_answer(tokenizer, tokens, trace["request"]["model"])
    trace["stop_reason"] = "eos" if tokens[-1] in eos_ids else "length"
    trace["reasoning_tokens"] = reasoning_token_count(trace)


def generate_with_transformers(model, processor, requests, score_files):
    """One native generate call, then score each unpadded prompt and reply through EOS."""
    import torch

    request = requests[0]  # Every row in a batch has the same generation options.
    batched = len(requests) > 1
    messages = [render_messages(item) for item in requests]
    inkling = request["model"] == INKLING_MODEL
    chat_options = dict(request["thinking_config"])
    if batched:
        chat_options["processor_kwargs"] = {"padding": True, "padding_side": "left"}
    inputs = processor.apply_chat_template(
        messages if batched else messages[0],
        **chat_options,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    seed = request["seed"]
    options = {"do_sample": False}
    if seed is not None:
        torch.manual_seed(seed)
        options = dict(request["sampling"], do_sample=True)
        del options["presence_penalty"]  # Zero, unsupported by Transformers.

    if (
        inkling
        and "pixel_values" not in inputs
        and inputs.input_ids.size(1) > INKLING_TEXT_CHUNK_SIZE
    ):
        options["prefill_chunk_size"] = INKLING_TEXT_CHUNK_SIZE

    # Keeping all 64 hidden layers for a large batch can exhaust device memory.
    # Observe just the final norm's first output [batch, prompt length, hidden].
    prompt_hidden = []
    remaining = inputs.input_ids.size(1)

    def capture_prompt(_module, _inputs, output):
        nonlocal remaining
        if remaining:
            prompt_hidden.append(output)
            remaining -= output.size(1)

    decoder = model.model.language_model
    hook = decoder.norm.register_forward_hook(capture_prompt) if seed is None else nullcontext()
    with hook:
        generation = model.generate(
            **inputs,
            **options,
            max_new_tokens=request["max_new_tokens"],
            return_dict_in_generate=True,
            output_logits=True,
        )

    tokenizer = processor.tokenizer
    eos_ids = model.generation_config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = (eos_ids,)
    traces = []
    for index, (item, scores) in enumerate(zip(requests, score_files, strict=True)):
        # Left padding ends at the first real prompt token. Right padding starts
        # after this row's EOS, even if other rows continue generating.
        ids = inputs.input_ids[index]
        if batched:
            ids = ids[inputs.attention_mask[index].bool()]
        trace = new_trace(item, ids.tolist())
        if "prefill_chunk_size" in options:
            trace["prefill_chunk_size"] = options["prefill_chunk_size"]
        reply = generation.sequences[index, inputs.input_ids.size(1) :]
        for token in reply.tolist():
            trace["generated_ids"].append(token)
            if token in eos_ids:
                break
        targets = trace["logprobs"], trace["top5"], scores
        if seed is None:
            hidden = torch.cat(prompt_hidden, dim=1)[index, -len(ids) : -1]
            if inkling:
                # Inkling's final norm returns FP32. The decoder casts it
                # back to the embedding dtype before its vocabulary projection.
                hidden = hidden.to(model.lm_head.weight.dtype)
            score_prompt_tokens(
                model.lm_head,
                hidden,
                ids[1:],
                *targets,
                softcap=model.logit_softcap if inkling else None,
            )
        count = len(trace["generated_ids"])
        for start in range(0, count, SCORE_TILE_ROWS):
            end = min(start + SCORE_TILE_ROWS, count)
            # Select the same request from each [batch, vocabulary] step.
            logits = torch.stack([step[index] for step in generation.logits[start:end]])
            record_token_scores(logits, reply[start:end], *targets, raw=inkling)
        finish_trace(trace, tokenizer, eos_ids)
        traces.append(trace)
    return traces


@cache
def execution_environment():
    """Record the actual runtime without changing any library's inference options."""
    import torch

    packages = {}
    for name in ("torch", "transformers", "fla-core", "flashinfer-python", "sglang"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    try:
        commit = subprocess.check_output(
            ["git", "describe", "--always", "--abbrev=40", "--dirty"],
            cwd=Path(__file__).parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "python": platform.python_version(),
        "packages": packages,
        "commit": commit,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }


def save_generation_result(output_path, result):
    result.setdefault("environment", execution_environment())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
    print(
        f"{len(result['prompt_ids'])} prompt tokens, {len(result['generated_ids'])} generated, {result['stop_reason']}"
    )
    print(result["answer"] or "(no final answer)")
    print(f"Saved {output_path}", flush=True)


def run_transformers(batches, score_dir=None):
    import torch
    import transformers
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    request, _ = batches[0][0]
    inkling = request["model"] == INKLING_MODEL
    local = os.getenv("NANOSGL_INKLING_PATH") if inkling else None
    name, revision = local or request["model"], request["revision"]
    processor = AutoProcessor.from_pretrained(name, revision=revision)
    model = AutoModelForMultimodalLM.from_pretrained(name, revision=revision, device_map="auto")
    if (model.lm_head.weight.dtype if inkling else model.dtype) != torch.bfloat16:
        raise ValueError("Expected BF16 weights")
    with torch.inference_mode():
        for batch in batches:
            requests, paths = zip(*batch, strict=True)
            print(
                f"Running Transformers · {paths[0].parent.name} · {len(batch)} requests", flush=True
            )
            with ExitStack() as files:
                scores = []
                for path in paths:
                    if inkling:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.unlink(missing_ok=True)
                        scores.append(files.enter_context(path.with_suffix(".f32").open("wb")))
                    elif score_dir:
                        scores.append(
                            files.enter_context(
                                (score_dir / f"{path.parent.name}-{path.stem}").open("wb")
                            )
                        )
                    else:
                        scores.append(None)
                traces = generate_with_transformers(model, processor, requests, scores)
            for path, trace in zip(paths, traces, strict=True):
                # Replacing a trace invalidates any previous full-distribution scores.
                trace["score_run"] = score_dir.name if score_dir else "targets"
                trace["version"] = transformers.__version__
                save_generation_result(path, trace)


def generate_with_nanosgl(llm, requests, prompts, score_files, *, replay_ids=None):
    """Observe the same scheduler and sampler for single requests, batches and forced replay."""
    import torch
    from nanosgl import engine
    from nanosgl import model as decoder
    from nanosgl.core import SamplingParams
    from nanosgl.media import MediaPrompt

    traces = []

    def record_prompts():
        for item, prompt in zip(requests, prompts, strict=True):
            ids = prompt.input_ids if isinstance(prompt, MediaPrompt) else prompt
            traces.append(new_trace(item, ids))
            yield prompt

    request = requests[0]
    if replay_ids is not None:
        print(f"Scoring {len(replay_ids)} Transformers tokens separately", flush=True)
        params = SamplingParams(max_tokens=len(replay_ids), ignore_eos=True)
    else:
        if request["seed"] is not None:
            torch.manual_seed(request["seed"])
        sampling = request["sampling"]
        params = SamplingParams(
            max_tokens=request["max_new_tokens"],
            **{key: sampling[key] for key in ("temperature", "top_k", "top_p") if key in sampling},
        )

    if request["model"] == INKLING_MODEL:
        (prompt,) = prompts
        (scores,) = score_files
        return [generate_with_inkling(llm.inkling, prompt, request, params, scores, replay_ids)]

    runtime = llm.scheduler.engine
    model, forward_batch = runtime.model, runtime.forward_batch
    normalize, sample = decoder.add_and_normalize, engine.sample
    batch = None

    def observe_batch(scheduled):
        # CUDA graph replay skips model.forward but always goes through the engine.
        nonlocal batch
        batch = scheduled
        return forward_batch(batch)

    def observe_norm(norm, *args):
        hidden, residual = normalize(norm, *args)
        if norm is model.norm and batch.is_prefill and request["seed"] is None:
            # Packed [sum(chunk lengths), hidden]. Hidden row i predicts token
            # i+1, including across chunks. Skip each request's left padding.
            start = 0
            for chunk in batch.requests:
                trace = traces[chunk.uid]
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
                        score_files[chunk.uid],
                    )
                start += chunk.num_new_tokens
        return hidden, residual

    def observe_sample(logits, sampling_args):
        if replay_ids is not None and batch.emits_token[0]:
            # Only individual requests replay a divergent Transformers continuation.
            tokens = torch.tensor(
                [replay_ids[len(traces[0]["generated_ids"])]], device=logits.device
            )
        else:
            tokens = sample(logits, sampling_args)
        for index, (chunk, emits) in enumerate(zip(batch.requests, batch.emits_token, strict=True)):
            trace = traces[chunk.uid]
            reply = trace["generated_ids"]
            if (
                not emits
                or len(reply) == params.max_tokens
                or (reply and not params.ignore_eos and reply[-1] in llm.scheduler.eos_token_ids)
            ):
                continue  # Overlap or a longer neighbor can keep a finished row in flight.
            reply.append(tokens[index].item())
            record_token_scores(
                logits[index : index + 1],
                tokens[index : index + 1],
                trace["logprobs"],
                trace["top5"],
                score_files[chunk.uid],
            )
        return tokens

    with (
        patch.object(runtime, "forward_batch", observe_batch),
        patch.object(decoder, "add_and_normalize", observe_norm),
        patch.object(engine, "sample", observe_sample),
    ):
        replies = llm.generate(record_prompts(), params)
    for trace, reply in zip(traces, replies, strict=True):
        ids = trace["generated_ids"]
        prompt_count = len(trace["prompt_ids"]) - 1 if request["seed"] is None else 0
        if not ids or len(trace["logprobs"]) != prompt_count + len(ids):
            raise ValueError("Incomplete scoring: check the context limit and KV pool")
        if replay_ids is not None:
            if ids != replay_ids or reply["token_ids"] != replay_ids:
                raise ValueError("The engine did not consume the complete forced continuation")
            return [{key: trace[key] for key in ("generated_ids", "logprobs", "top5")}]
        finish_trace(trace, llm.tokenizer, llm.scheduler.eos_token_ids)
        trace["batch_layout"] = "uniform" if batch.uniform else "continuous"
        if reply["token_ids"] != (ids[:-1] if trace["stop_reason"] == "eos" else ids):
            raise ValueError("Scored tokens differ from the delivered reply")
    return traces


def generate_with_inkling(model, prompt, request, params, raw_logits, replay_ids):
    """Observe the norm output during prefill and the actual sampler input at every step."""
    import torch
    from nanosgl import inkling

    logits_by_step, prompt_states, generated = [], [], []
    remaining = prompt["input_ids"].size(1)
    sample_token = inkling.sample_with_torch

    def observe_prefill(_module, _inputs, hidden):
        nonlocal remaining
        if remaining:
            prompt_states.append(hidden[0].to(model.lm_head.weight.dtype))
            remaining -= hidden.size(1)

    def observe_prediction(logits, params):
        logits_by_step.append(logits)
        if replay_ids is None:
            token = sample_token(logits, params)
        else:
            token = torch.tensor([replay_ids[len(generated)]], device=logits.device)
        generated.append(token)
        return token

    with (
        model.model.language_model.norm.register_forward_hook(observe_prefill)
        if request["seed"] is None
        else nullcontext(),
        patch.object(inkling, "sample_with_torch", observe_prediction),
    ):
        delivered = model.generate(prompt, params)

    tokens = torch.cat(generated)
    prompt_ids = prompt["input_ids"][0].to(tokens.device)
    hidden = torch.cat(prompt_states) if prompt_states else None
    trace = new_trace(request, prompt_ids.tolist())
    if (
        model.max_extend_tokens
        and len(prompt_ids) > model.max_extend_tokens
        and "pixel_values" not in prompt
    ):
        trace["prefill_chunk_size"] = model.max_extend_tokens
    trace["generated_ids"] = tokens.tolist()
    if replay_ids is not None and delivered != replay_ids:
        raise ValueError("Incomplete Inkling replay")
    if hidden is not None:
        score_prompt_tokens(
            model.lm_head,
            hidden[:-1],
            prompt_ids[1:],
            trace["logprobs"],
            trace["top5"],
            raw_logits,
            softcap=model.logit_softcap,
        )
    for start in range(0, len(tokens), SCORE_TILE_ROWS):
        tile = slice(start, start + SCORE_TILE_ROWS)
        record_token_scores(
            torch.cat(logits_by_step[tile]),
            tokens[tile],
            trace["logprobs"],
            trace["top5"],
            raw_logits,
            raw=True,
        )
    finish_trace(trace, model.tokenizer, (model.config.eos_token_id,))
    if replay_ids is None:
        reply = trace["generated_ids"]
        if delivered != (reply[:-1] if trace["stop_reason"] == "eos" else reply):
            raise ValueError("Scored tokens differ from the delivered reply")
    return trace


def run_nanosgl(pending_runs, *, reference, score_dir=None):
    import torch
    from huggingface_hub import snapshot_download
    from nanosgl.llm import LLM
    from nanosgl.media import MediaPrompt

    request = pending_runs[0][0]
    inkling = request["model"] == INKLING_MODEL
    local = os.getenv("NANOSGL_INKLING_PATH") if inkling else None
    checkpoint = local or snapshot_download(
        request["model"],
        revision=request["revision"],
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt", "tiktoken/*"],
        ignore_patterns="mtp.safetensors",
    )
    options = {}
    if inkling:
        options["max_extend_tokens"] = INKLING_TEXT_CHUNK_SIZE
    elif not reference:
        options["attention_backend"] = "sdpa,fi"
    with torch.inference_mode(), LLM(checkpoint, **options) as llm:
        encoder = llm.inkling if inkling else llm.encoder
        if not inkling and llm.scheduler.config.reference != reference:
            raise ValueError("The resolved nanosgl mode differs from the requested comparison")
        for request, output_path, saved_reply, reference_token_ids in pending_runs:
            print(f"Running {output_path.stem} · {request['example_name']}", flush=True)
            prompt = encoder.encode(render_messages(request), **request["thinking_config"])
            if saved_reply is not None:
                prompt_ids = prompt.input_ids if isinstance(prompt, MediaPrompt) else prompt
                if inkling:
                    prompt_ids = prompt["input_ids"][0].tolist()
                if prompt_ids != saved_reply["prompt_ids"]:
                    raise ValueError(f"Prompt changed since {output_path}. Rerun without --reuse.")
            candidate_path = score_dir / "nanosgl" if score_dir else None
            if inkling:
                candidate_path = output_path.with_suffix(".f32")
            if saved_reply is None:
                if inkling:
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    output_path.unlink(missing_ok=True)
                with candidate_path.open("wb") if candidate_path else nullcontext() as scores:
                    (result,) = generate_with_nanosgl(llm, [request], [prompt], [scores])
                result["execution_mode"] = "reference" if reference else "serving"
            else:
                result = saved_reply
                # Extending a historical trace must not re-date its original free generation.
                result.setdefault("environment", None)
            trace = result
            if reference_token_ids and reference_token_ids != result["generated_ids"]:
                # Overwrite the scratch scores only. Keep the original free answer.
                if inkling:
                    candidate_path = output_path.with_suffix(".replay.f32")
                with candidate_path.open("wb") if candidate_path else nullcontext() as scores:
                    (trace,) = generate_with_nanosgl(
                        llm, [request], [prompt], [scores], replay_ids=reference_token_ids
                    )
                trace["environment"] = execution_environment()
                result["replay"] = trace
            if score_dir:
                name = output_path.stem.replace("nanosgl-", "transformers-")
                reference_path = score_dir / f"{output_path.parent.name}-{name}"
                trace["score_run"] = score_dir.name
                trace["full_vocabulary"] = compare_full_distributions(
                    reference_path, candidate_path, len(trace["logprobs"])
                )
                reference_path.unlink()
                candidate_path.unlink()
            save_generation_result(output_path, result)
