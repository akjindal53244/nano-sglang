"""Collect raw Qwen scores with the same request and independent generation in each library."""

import json
import platform
import subprocess
from contextlib import nullcontext
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from unittest.mock import patch

from .inputs import MODELS, prepare_input_messages
from .scores import (
    SCORE_TILE_ROWS,
    compare_full_distributions,
    record_token_scores,
    score_prompt_tokens,
)


def decode_final_answer(tokenizer, token_ids):
    """Separate the answer from the reasoning. Keep every token for parity."""
    end_thinking_id = tokenizer.convert_tokens_to_ids("</think>")
    if end_thinking_id not in token_ids:
        return ""
    return tokenizer.decode(
        token_ids[token_ids.index(end_thinking_id) + 1 :], skip_special_tokens=True
    ).strip()


def generate_with_transformers(model, processor, request, full_scores=None):
    """Use generate's public outputs. The first hidden state tuple covers the whole prompt."""
    import torch

    seed = request["seed"]
    inputs = processor.apply_chat_template(
        prepare_input_messages(request["example_name"], model=request["model"]),
        **request["thinking_config"],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)
    prompt_ids = inputs.input_ids[0]
    generation_options = {"do_sample": False}
    if seed is not None:
        torch.manual_seed(seed)
        # Transformers does not implement presence_penalty. Zero is a no-op.
        generation_options = dict(request["sampling"], do_sample=True)
        del generation_options["presence_penalty"]
    generation = model.generate(
        **inputs,
        **generation_options,
        max_new_tokens=request["max_new_tokens"],
        return_dict_in_generate=True,
        output_logits=True,
        output_hidden_states=seed is None,
    )
    generated_tokens = generation.sequences[0, len(prompt_ids) :]
    target_logprobs, top_five = [], []
    if seed is None:
        # Index by generation step, layer and batch to get [prompt_length, hidden].
        # The last prompt row predicts the first reply token, already in logits[0].
        prompt_hidden = generation.hidden_states[0][-1][0]
        score_prompt_tokens(
            model.lm_head,
            prompt_hidden[:-1],
            prompt_ids[1:],
            target_logprobs,
            top_five,
            full_scores,
        )
    for start in range(0, len(generated_tokens), SCORE_TILE_ROWS):
        # Join one [1, vocab] row per step into [steps, vocab] in token order.
        steps = slice(start, start + SCORE_TILE_ROWS)
        record_token_scores(
            torch.cat(generation.logits[steps]),
            generated_tokens[steps],
            target_logprobs,
            top_five,
            full_scores,
        )
    generated_ids = generated_tokens.tolist()
    stopped_at_eos = generated_ids[-1] in model.generation_config.eos_token_id
    tokenizer = processor.tokenizer if MODELS[request["model"]]["media"] else processor
    return {
        "prompt_ids": prompt_ids.tolist(),
        "generated_ids": generated_ids,
        "answer": decode_final_answer(tokenizer, generated_ids),
        "stop_reason": "eos" if stopped_at_eos else "length",
        "logprobs": target_logprobs,
        "top5": top_five,
    }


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


def run_transformers(pending_runs, score_dir=None):
    import torch
    import transformers
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForMultimodalLM,
        AutoProcessor,
        AutoTokenizer,
    )

    request = pending_runs[0][0]
    name, revision = request["model"], request["revision"]
    if MODELS[name]["media"]:
        processor = AutoProcessor.from_pretrained(name, revision=revision)
        model = AutoModelForMultimodalLM.from_pretrained(name, revision=revision, device_map="auto")
    else:
        processor = AutoTokenizer.from_pretrained(name, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(name, revision=revision, device_map="auto")
    if model.dtype != torch.bfloat16:
        raise ValueError("Expected the official BF16 checkpoint")
    with torch.inference_mode():
        for request, output_path in pending_runs:
            print(f"Running {output_path.stem} · {request['example_name']}", flush=True)
            with (
                (score_dir / f"{output_path.parent.name}-{output_path.stem}").open("wb")
                if score_dir
                else nullcontext() as scores
            ):
                result = generate_with_transformers(model, processor, request, scores)
            # The scratch directory is unique to this pair. Replacing either trace
            # must invalidate any saved full-distribution comparison.
            result["score_run"] = score_dir.name if score_dir else "targets"
            save_generation_result(
                output_path, dict(result, request=request, version=transformers.__version__)
            )


def generate_with_nanosgl(llm, prompt, request, *, replay_ids=None, full_scores=None):
    """Observe normal sampling, or replay the Transformers reply in a separate pass."""
    import torch
    from nanosgl import engine
    from nanosgl import model as decoder
    from nanosgl.core import SamplingParams
    from nanosgl.media import MediaPrompt

    if replay_ids is not None:
        print(f"Scoring {len(replay_ids)} Transformers tokens separately", flush=True)
        sampling_params = SamplingParams(max_tokens=len(replay_ids), ignore_eos=True)
    else:
        if request["seed"] is not None:
            torch.manual_seed(request["seed"])
        sampling = request["sampling"]
        sampling_params = SamplingParams(
            max_tokens=request["max_new_tokens"],
            **{key: sampling[key] for key in ("temperature", "top_k", "top_p") if key in sampling},
        )

    model = llm.scheduler.engine.model
    sample = engine.sample
    prompt_ids = prompt.input_ids if isinstance(prompt, MediaPrompt) else prompt
    include_prompt = request["seed"] is None
    target_logprobs, top_five, generated_ids = [], [], []
    emits_token = False

    batch = None

    def observe_batch(_module, inputs):
        nonlocal batch, emits_token
        batch = inputs[0]
        emits_token = batch.emits_token[0]

    # Both the fused text decoder and the hybrid decoder return normalized
    # [T, hidden] rows here, immediately before selecting the last row.
    normalize = decoder.add_and_normalize

    def observe_norm(norm, *args):
        hidden, residual = normalize(norm, *args)
        if norm is model.norm and include_prompt and batch.is_prefill:
            record_prefill(hidden)
        return hidden, residual

    def record_prefill(hidden):
        # Hidden row i predicts token i+1, even across a prefill chunk boundary.
        # On the last chunk the final hidden row predicts the first reply token.
        chunk = batch.requests[0]
        targets = prompt_ids[chunk.cached_len + 1 : chunk.scheduled_len + 1]
        if targets:
            labels = torch.tensor(targets, device=hidden.device)
            score_prompt_tokens(
                model.lm_head,
                hidden[: len(targets)],
                labels,
                target_logprobs,
                top_five,
                full_scores,
            )

    def record_next_token(logits, sampling_args):
        # Graph decode skips the model hook but still calls the sampler.
        # Only intermediate prefill chunks have emits_token=False.
        if not emits_token:
            return sample(logits, sampling_args)
        if replay_ids is None:
            token = sample(logits, sampling_args)
        else:
            token = torch.tensor([replay_ids[len(generated_ids)]], device=logits.device)
        record_token_scores(logits, token, target_logprobs, top_five, full_scores)
        generated_ids.append(token.item())
        return token

    # The decoder produces [T, hidden]. The sampler sees [1, vocab] for this request.
    with (
        model.register_forward_pre_hook(observe_batch),
        patch.object(decoder, "add_and_normalize", observe_norm),
        patch.object(engine, "sample", record_next_token),
    ):
        (reply,) = llm.generate([prompt], sampling_params)

    # The scheduler omits a stopping EOS from the reply and can start one extra
    # decode before EOS arrives. Keep the EOS prediction and drop any extra step.
    delivered_ids = reply["token_ids"]
    stopped_at_eos = len(delivered_ids) < sampling_params.max_tokens
    output_count = len(delivered_ids) + stopped_at_eos
    prompt_count = len(prompt_ids) - 1 if include_prompt else 0
    expected_scores = prompt_count + len(generated_ids)
    if len(generated_ids) < output_count or len(target_logprobs) != expected_scores:
        raise ValueError("Incomplete scoring: check the context limit and KV pool")
    if generated_ids[: len(delivered_ids)] != delivered_ids:
        raise ValueError("Scored tokens differ from the delivered reply")
    if replay_ids is not None and generated_ids[:output_count] != replay_ids:
        raise ValueError("The engine did not consume the complete forced continuation")

    score_count = prompt_count + output_count
    generated_ids = generated_ids[:output_count]
    if replay_ids is None:
        result = {
            "request": request,
            "prompt_ids": prompt_ids,
            "generated_ids": generated_ids,
            "answer": decode_final_answer(llm.tokenizer, generated_ids),
            "stop_reason": "eos" if stopped_at_eos else "length",
        }
    else:
        result = {"generated_ids": generated_ids}
    result["logprobs"] = target_logprobs[:score_count]
    result["top5"] = top_five[:score_count]
    return result


def run_nanosgl(pending_runs, *, reference, score_dir=None):
    import torch
    from huggingface_hub import snapshot_download
    from nanosgl.llm import LLM
    from nanosgl.media import MediaPrompt

    request = pending_runs[0][0]
    checkpoint = snapshot_download(
        request["model"],
        revision=request["revision"],
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt"],
    )
    options = {}
    if not MODELS[request["model"]]["media"]:
        # The small text model normally reuses prefixes. We need a forward
        # pass over every prompt row to score it, including repeated prefixes.
        options["cache_type"] = "naive"
    elif not reference:
        options["attention_backend"] = "sdpa,fi"
    with torch.inference_mode(), LLM(checkpoint, **options) as llm:
        if llm.scheduler.config.reference != reference:
            raise ValueError("The resolved nanosgl mode differs from the requested comparison")
        for request, output_path, saved_reply, reference_token_ids in pending_runs:
            print(f"Running {output_path.stem} · {request['example_name']}", flush=True)
            input_messages = prepare_input_messages(request["example_name"], model=request["model"])
            prompt = llm.encoder.encode(input_messages, **request["thinking_config"])
            if saved_reply is not None:
                prompt_ids = prompt.input_ids if isinstance(prompt, MediaPrompt) else prompt
                if prompt_ids != saved_reply["prompt_ids"]:
                    raise ValueError(f"Prompt changed since {output_path}. Rerun without --reuse.")
            candidate_path = score_dir / "nanosgl" if score_dir else None
            if saved_reply is None:
                with candidate_path.open("wb") if score_dir else nullcontext() as scores:
                    result = generate_with_nanosgl(llm, prompt, request, full_scores=scores)
                result["execution_mode"] = "reference" if reference else "serving"
            else:
                result = saved_reply
                # Extending a historical trace must not re-date its original free generation.
                result.setdefault("environment", None)
            trace = result
            if reference_token_ids and reference_token_ids != result["generated_ids"]:
                # Overwrite the scratch scores only. Keep the original free answer.
                with candidate_path.open("wb") if score_dir else nullcontext() as scores:
                    trace = generate_with_nanosgl(
                        llm, prompt, request, replay_ids=reference_token_ids, full_scores=scores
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
