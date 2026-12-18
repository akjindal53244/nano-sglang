"""Collect raw token scores with the same request and independent generation in each library."""

import json
import os
from contextlib import nullcontext
from unittest.mock import patch

from .inputs import INKLING_MODEL, render_messages
from .scores import SCORING_BATCH_SIZE, record_token_scores, score_prompt_tokens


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


def generate_with_transformers(model, processor, request, raw_logits=None):
    """Use generate's public outputs. The first hidden state tuple covers the whole prompt."""
    import torch

    seed = request["seed"]
    inputs = processor.apply_chat_template(
        render_messages(request),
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
    inkling = request["model"] == INKLING_MODEL
    prompt_states = []

    def observe_prefill(_module, _inputs, output):
        # Read only the final decoder states. Asking generate to retain all
        # 48 visits on a 10K prompt can exhaust a 96 GB GPU.
        if not prompt_states:
            prompt_states.append(output.last_hidden_state[0])

    with (
        model.model.language_model.register_forward_hook(observe_prefill)
        if inkling and seed is None
        else nullcontext()
    ):
        generation = model.generate(
            **inputs,
            **generation_options,
            max_new_tokens=request["max_new_tokens"],
            return_dict_in_generate=True,
            output_logits=True,
            output_hidden_states=seed is None and not inkling,
        )
    generated_tokens = generation.sequences[0, len(prompt_ids) :]
    hidden = None
    if seed is None:
        hidden = prompt_states[0] if inkling else generation.hidden_states[0][-1][0]
    scores = score_generation(
        model.lm_head,
        prompt_ids,
        hidden,
        generated_tokens,
        generation.logits,
        raw_logits,
        model.logit_softcap if inkling else None,
    )
    generated_ids = generated_tokens.tolist()
    eos = model.generation_config.eos_token_id
    stopped_at_eos = generated_ids[-1] in (eos if isinstance(eos, list) else [eos])
    return {
        "prompt_ids": prompt_ids.tolist(),
        "generated_ids": generated_ids,
        "answer": decode_final_answer(processor.tokenizer, generated_ids, request["model"]),
        "stop_reason": "eos" if stopped_at_eos else "length",
        **scores,
    }


def score_generation(
    lm_head, prompt_ids, hidden, generated_tokens, logits_by_step, raw_logits, softcap
):
    """Project the prompt in tiles, followed by each original next-token prediction."""
    import torch

    target_logprobs, top_five = [], []

    def record(logits, targets):
        record_token_scores(logits, targets, target_logprobs, top_five)
        if raw_logits is not None:
            logits.float().cpu().numpy().tofile(raw_logits)

    if hidden is not None:
        # Hidden row i predicts input i+1. The last prompt row already
        # appears as the first generation step, so never count it twice.
        for start in range(0, len(prompt_ids) - 1, SCORING_BATCH_SIZE):
            stop = min(start + SCORING_BATCH_SIZE, len(prompt_ids) - 1)
            logits = lm_head(hidden[start:stop])
            if softcap is not None:
                logits = softcap(logits.float())
            record(logits, prompt_ids[start + 1 : stop + 1])
    for start in range(0, len(generated_tokens), SCORING_BATCH_SIZE):
        steps = slice(start, start + SCORING_BATCH_SIZE)
        record(torch.cat(logits_by_step[steps]), generated_tokens[steps])
    return {"logprobs": target_logprobs, "top5": top_five}


def save_generation_result(output_path, result):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
    print(
        f"{len(result['prompt_ids'])} prompt tokens, {len(result['generated_ids'])} generated, {result['stop_reason']}"
    )
    print(result["answer"] or "(no final answer)")
    print(f"Saved {output_path}", flush=True)


def run_transformers(pending_runs):
    import torch
    import transformers
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    first = pending_runs[0][0]
    inkling = first["model"] == INKLING_MODEL
    checkpoint = os.getenv("NANOSGL_INKLING_PATH") if inkling else None
    source = checkpoint or first["model"]
    processor = AutoProcessor.from_pretrained(source, revision=first["revision"])
    model = AutoModelForMultimodalLM.from_pretrained(
        source, revision=first["revision"], device_map="auto"
    )
    if model.lm_head.weight.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 output projection")
    with torch.inference_mode():
        for request, output_path in pending_runs:
            print(f"Running {output_path.stem} · {request['example_name']}", flush=True)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            if inkling:
                # The JSON marks a complete trace. A failed rerun must never
                # pair a previous result with a partially overwritten binary.
                output_path.unlink(missing_ok=True)
            with output_path.with_suffix(".f32").open("wb") if inkling else nullcontext() as raw:
                result = generate_with_transformers(model, processor, request, raw)
            save_generation_result(
                output_path, dict(result, request=request, version=transformers.__version__)
            )


def generate_with_nanosgl(llm, prompt, request, output_path=None, *, replay_ids=None):
    """Observe normal sampling, or replay the Transformers reply in a separate pass."""
    import torch
    from nanosgl import engine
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

    if request["model"] == INKLING_MODEL:
        if replay_ids is None:
            output_path.unlink(missing_ok=True)
        suffix = ".f32" if replay_ids is None else ".replay.f32"
        with output_path.with_suffix(suffix).open("wb") as raw:
            return generate_with_inkling(
                llm.inkling, prompt, request, sampling_params, raw, replay_ids
            )
    model = llm.scheduler.engine.model
    sample = engine.sample
    prompt_ids = prompt.input_ids if isinstance(prompt, MediaPrompt) else prompt
    include_prompt = request["seed"] is None and replay_ids is None
    target_logprobs, top_five, generated_ids = [], [], []
    emits_token = False

    def record_prefill(_module, inputs, hidden):
        nonlocal emits_token
        batch = inputs[0]
        emits_token = batch.emits_token[0]
        if not include_prompt or hidden is None or not batch.is_prefill:
            return
        # Hidden row i predicts token i+1, even across a prefill chunk boundary.
        # On the last chunk the final hidden row predicts the first reply token.
        chunk = batch.requests[0]
        targets = prompt_ids[chunk.cached_len + 1 : chunk.scheduled_len + 1]
        if targets:
            labels = torch.tensor(targets, device=hidden.device)
            score_prompt_tokens(
                model.lm_head, hidden[: len(targets)], labels, target_logprobs, top_five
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
        record_token_scores(logits, token, target_logprobs, top_five)
        generated_ids.append(token.item())
        return token

    # The decoder produces [T, hidden]. The sampler sees [1, vocab] for this request.
    with (
        model.model.register_forward_hook(record_prefill),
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


def generate_with_inkling(model, prompt, request, params, raw_logits, replay_ids):
    """Observe the norm output during prefill and the actual sampler input at every step."""
    import torch
    from nanosgl import inkling

    logits_by_step, prompt_states, generated = [], [], []
    sample_token = inkling.sample_token

    def observe_prefill(_module, _inputs, hidden):
        if not prompt_states:
            prompt_states.append(hidden[0].to(model.lm_head.weight.dtype))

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
        patch.object(inkling, "sample_token", observe_prediction),
    ):
        delivered = model.generate(prompt, params)

    tokens = torch.cat(generated)
    prompt_ids = prompt["input_ids"][0].to(tokens.device)
    hidden = prompt_states[0] if prompt_states else None
    scores = score_generation(
        model.lm_head, prompt_ids, hidden, tokens, logits_by_step, raw_logits, model.logit_softcap
    )
    generated_ids = tokens.tolist()
    if replay_ids is not None:
        if delivered != replay_ids:
            raise ValueError("Incomplete Inkling replay")
        return dict(scores, generated_ids=generated_ids)
    stopped = generated_ids[-1] == model.config.eos_token_id
    if delivered != (generated_ids[:-1] if stopped else generated_ids):
        raise ValueError("Scored tokens differ from the delivered reply")
    return dict(
        scores,
        request=request,
        prompt_ids=prompt_ids.tolist(),
        generated_ids=generated_ids,
        answer=decode_final_answer(model.tokenizer, generated_ids, request["model"]),
        stop_reason="eos" if stopped else "length",
    )


def run_nanosgl(pending_runs):
    import torch
    from huggingface_hub import snapshot_download
    from nanosgl.llm import LLM
    from nanosgl.media import MediaPrompt

    first = pending_runs[0][0]
    inkling = first["model"] == INKLING_MODEL
    checkpoint = os.getenv("NANOSGL_INKLING_PATH") if inkling else None
    checkpoint = checkpoint or snapshot_download(
        first["model"],
        revision=first["revision"],
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt", "tiktoken/*"],
        ignore_patterns="mtp.safetensors",
    )
    with torch.inference_mode(), LLM(checkpoint) as llm:
        encoder = llm.inkling if inkling else llm.encoder
        for request, output_path, saved_reply, reference_token_ids in pending_runs:
            print(f"Running {output_path.stem} · {request['example_name']}", flush=True)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            prompt = encoder.encode(render_messages(request), **request["thinking_config"])
            if saved_reply is not None:
                prompt_ids = prompt.input_ids if isinstance(prompt, MediaPrompt) else prompt
                if inkling:
                    prompt_ids = prompt["input_ids"][0].tolist()
                if prompt_ids != saved_reply["prompt_ids"]:
                    raise ValueError(f"Prompt changed since {output_path}. Rerun without --reuse.")
            result = saved_reply or generate_with_nanosgl(llm, prompt, request, output_path)
            if reference_token_ids and reference_token_ids != result["generated_ids"]:
                result["replay"] = generate_with_nanosgl(
                    llm, prompt, request, output_path, replay_ids=reference_token_ids
                )
            save_generation_result(output_path, result)
