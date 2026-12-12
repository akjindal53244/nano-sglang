r"""Compare scores on the same token history in Nano-SGLang and a reference engine.

    python tests/parity.py summary            # Print the Qwen3.8 table on CPU.
    python tests/parity.py run                # Earlier models in MODELS. Rewrites their tables.
    python tests/parity.py run qwen3-0.6b     # One model.
    python tests/parity.py run tiny-qwen3-5  # Stage hybrid reports under .parity.
    python tests/parity.py run qwen3.8-27b --faults
    python tests/parity.py table              # Rewrite the earlier tables on CPU.
    python tests/parity.py compare docs/parity/qwen3-0.6b/sglang.json \
        docs/parity/qwen3-0.6b/nanosgl.json

QWEN_MODELS uses cached Transformers decode. Stage each run separately so an
experiment never overwrites the published data. The last scored token of one
case is deliberately unlikely. This checks that we can score a given token
even when it falls outside the top five. See docs/parity/README.md.

MODELS feeds the earlier tables. To add a row, run it and commit its reports.

Use the repository's .venv for Nano and Transformers. For the earlier SGLang
cases, `run` reads the committed reference. To refresh one, run this command
in an SGLang 0.5.23 container with the checkout mounted as the working directory:

    mkdir -p .parity
    SGLANG_ENABLE_JIT_DEEPGEMM=0 python tests/parity.py dump --engine sglang \
        --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca \
        --out .parity/qwen3-0.6b-sglang.json

Review the new report before replacing docs/parity/qwen3-0.6b/sglang.json
and running the Nano cases again.

The reference tokenizes the prompts and generates 32 greedy tokens for each. Its request
returns a log-probability for every prompt token after the first and for every generated
token, and its five likeliest tokens at the last 288 of those positions. Prefill computes
the prompt's scores and the first generated token's; each later token takes a decode
step. The reference then generates once more with stop tokens active.

Nano-sglang receives the same prompt IDs and the reference's 32 tokens. It scores the
prompt in prefill and is forced through the reference's tokens one decode step at a
time, so prefill is compared with prefill and decode with decode, and a rounding-induced
argmax change cannot shorten the comparison. Its own greedy
output is recorded separately. Last, it is given the reference's free run and must
end it where the reference did: it may stop at no earlier token, and must treat the
final token as the reference did, as a stop token or as an ordinary one.
Prefix caching stays off so that every prompt position is computed; tests/smoke.py
checks cache reuse.

Keep Nano imports local so the reference adapter can run independently.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import queue
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "docs/parity"
TEXT_INPUTS = REPORTS / "inputs/text"
MAX_NEW_TOKENS = 32
STOP_BUDGET = 512  # Tokens the reference may generate while it looks for a stop token.
TOP_K = 5
TOP_WINDOW = 288  # Top-5 is kept for a sequence's last 288 positions: prompt tail + 32 new.
SCORE_TILE = 64  # Keep the FP32 vocabulary projection bounded, even for 248k rows.
QWEN_STOP_BUDGET = 64  # Bound the first hybrid runs even when chats keep thinking.
LONG_TARGETS = 1 + 512  # The last prompt row predicts one target, then 512 cached steps.
LONG_LENGTHS = (4096, 8192)
CERTAIN_LOGPROB = -0.05
LIKELY = math.log(0.01)  # Top-5 differences skip tokens under 1% of the top token's chance.
FORMAT_VERSION = 3
QWEN_FORMAT = 4  # Explicit cached history, raw scores, and an unlikely-token control.
QWEN_FAULTS = ("silu-gate", "no-gemma-offset", "full-rope", "reset-conv")
# Keep provisional runs separate from the evidence used to publish the README.
QWEN_MODELS = {
    "tiny-qwen3-5": {"model": ".parity/tiny/qwen3_5", "chunk": 17},
    "qwen3.8-27b": {
        "model": "Qwen/Qwen3.8-27B",
        "revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        "chunk": 2048,
    },
}

# 128-token prefill chunks, every decode batch padded into a captured graph, overlap.
CHUNKED = {
    "num_page_override": 8192,
    "max_seq_len_override": 8192,
    "max_extend_tokens": 128,
    "cuda_graph_bs": [4, 8],
    "overlap": True,
}
# Report directory -> checkpoint, limits, extra configurations, and deliberate faults.
MODELS = {
    "qwen3-0.6b": {
        "model": "Qwen/Qwen3-0.6B",
        "limits": "dense",
        "variants": {"graphs": CHUNKED, "tp2": {**CHUNKED, "tp": 2}, "pp2": {**CHUNKED, "pp": 2}},
        "faults": ["decode-rope-shift"],
    },
    "qwen2.5-0.5b": {"model": "unsloth/Qwen2.5-0.5B", "limits": "dense"},
    "llama-3.2-1b": {"model": "NousResearch/Llama-3.2-1B", "limits": "dense"},
    "qwen3-30b-a3b": {
        "model": "Qwen/Qwen3-30B-A3B",
        "limits": "moe",
        "variants": {"tp2": {"tp": 2}, "pp2": {"pp": 2}},
        "faults": ["no-topk-renorm"],
    },
    # Random weights from tests/make_tiny_checkpoints.py, against Transformers: code paths
    # that no small trained checkpoint has.
    "tiny-moe": {"model": ".parity/tiny/moe", "reference": "hf", "limits": "dense"},
    "tiny-moe-norm": {
        "model": ".parity/tiny/moe_norm",
        "reference": "hf",
        "limits": "dense",
        "variants": {"tp2": {"tp": 2}, "pp2": {"pp": 2}},  # Experts on two ranks, on any GPU.
    },
    "tiny-mistral": {"model": ".parity/tiny/mistral", "reference": "hf", "limits": "dense"},
    "tiny-yarn": {
        "model": ".parity/tiny/yarn",
        "reference": "hf",
        "dtype": "float16",
        "limits": "dense",
    },
}
# These historical limits were measured on the earlier decoder suite only.
# Qwen3.8 text and visual replays compare the recorded values directly.
DENSE = {
    "median": 0.06,
    "max": 0.75,
    "decode_max": 0.2,
    "flip_max": 0.5,
    "kl_mean": 1e-3,
    "kl_max": 0.05,
    "prompt_id_mismatches": 0,
    "stop_mismatches": 0,
}
# One rounding difference in a router can change a token's experts, and with them its
# score by whole nats: a trained MoE has wider tails without any bug.
MOE = {**DENSE, "max": 5.0, "decode_max": 0.6, "flip_max": 1.0, "kl_mean": 5e-3, "kl_max": 0.5}
LIMITS = {"dense": DENSE, "moe": MOE}
COLUMNS = [
    "Prompt IDs equal",
    "Log-prob error: median / max / decode max",
    "Same top token",
    "Top-5 log-prob difference: mean / max",
    "KL: mean / max",
    "Greedy identical",
    "Stops agree",
]


def long_text(length=2743) -> str:
    """Keep the exact retrieval question, whitespace and padding used by the reference."""
    return (TEXT_INPUTS / f"retrieval-{length}.txt").read_text(encoding="utf-8")


def long_prompts(tokenizer):
    """A different tokenizer must not move the question across a chunk boundary."""
    prompts = [long_text(size) for size in LONG_LENGTHS]
    if tuple(len(tokenizer.encode(p)) for p in prompts) != LONG_LENGTHS:
        raise ValueError("Long prompts require the Qwen3.8 tokenizer")
    return prompts


def prompt_texts(tokenizer) -> list[str | list[dict]]:
    """Every model sees the same messages, rendered by its own chat template."""
    texts = [
        (TEXT_INPUTS / name).read_text(encoding="utf-8") for name in ("france.txt", "fibonacci.txt")
    ]
    texts.append(long_text())
    if tokenizer.chat_template:
        chats = json.loads((TEXT_INPUTS / "chats.json").read_text(encoding="utf-8"))
        texts.extend(chat["messages"] for chat in chats)
    return texts


def tokenize(tokenizer, prompt) -> list[int]:
    """Token IDs of a raw string, or of a chat rendered through the tokenizer's template."""
    if isinstance(prompt, str):
        return tokenizer.encode(prompt)
    # Transformers 5 returns a dictionary unless told otherwise.
    return tokenizer.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True, return_dict=False
    )


def raw_scores(logits):
    """Compute log-probabilities before any policy mask and reject invalid raw rows."""
    import torch

    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite raw logits in the parity run")
    return logits.float().log_softmax(-1)


def score_rows(logprobs, targets, scores, tops):
    """Append unmodified target scores and independent top-five rows to this sequence."""
    scores.extend(logprobs.gather(1, targets[:, None])[:, 0].tolist())
    values, tokens = logprobs.topk(TOP_K)
    tops.extend(zip(tokens.tolist(), values.tolist(), strict=True))


def score_prompt(head, hidden, targets, scores, tops):
    """Project prompt rows in tiles, including a chunk's last row if it predicts more input."""
    for start in range(0, len(targets), SCORE_TILE):
        tile = slice(start, start + SCORE_TILE)
        score_rows(raw_scores(head(hidden[tile])), targets[tile], scores, tops)


def qwen_sampling_mask(model, tokenizer):
    """Text-only scoring controls derive the output vocabulary from the HF tokenizer."""
    import torch

    vocab = tokenizer.get_vocab()
    mask = torch.ones(model.config.text_config.vocab_size, dtype=torch.bool)
    mask[list(vocab.values())] = False
    config = model.config
    mask[[config.vision_start_token_id, config.vision_end_token_id]] = True
    mask[[config.image_token_id, config.video_token_id]] = True
    if "<|vision_pad|>" in vocab:
        mask[vocab["<|vision_pad|>"]] = True
    return mask.to(model.device)


def qwen_trace(model, prompt, excluded, stop_ids, unlikely=False, chunk=None, long=False):
    """Score one prompt with a fresh cache, followed by one real decode per new input.

    The last target of one case is deliberately outside the top five. Substituting
    it only at the last score keeps the greedy and scored histories identical.
    """
    import torch

    ids = torch.tensor([prompt], device=model.device)
    # A different GEMM shape can change BF16 results before the first seam.
    # Keep single-shot HF as the baseline and allow a matched-chunk diagnostic.
    parts, cache = [], None
    for tokens in ids.split(chunk or len(prompt), dim=1):
        prefill = model.model(tokens, use_cache=True, past_key_values=cache)
        parts.append(prefill.last_hidden_state[0])
        cache = prefill.past_key_values
    hidden = torch.cat(parts)
    scores, tops, greedy, forced = [], [], [], []
    score_prompt(model.lm_head, hidden[:-1], ids[0, 1:], scores, tops)
    logits = model.lm_head(hidden[-1:])
    stop = None
    targets = LONG_TARGETS if long else MAX_NEW_TOKENS
    budget = LONG_TARGETS if long else QWEN_STOP_BUDGET
    for index in range(budget):
        logprobs = raw_scores(logits)
        token = logits.masked_fill(excluded, -torch.inf).argmax(-1)
        greedy.append(token.item())
        if stop is None and greedy[-1] in stop_ids:
            stop = index
        if index < targets:
            target = token
            if unlikely and index == targets - 1:
                # Keep the low-ID control in the text vocabulary too.
                choices = (~excluded).nonzero().flatten()
                if len(choices) > 20:
                    choices = choices[20:128]
                target = choices[logits[:, choices].argmin(-1)]
            forced.append(target.item())
            score_rows(logprobs, target, scores, tops)
        if (stop is not None and len(greedy) >= targets) or len(greedy) == budget:
            break
        step = model(token[:, None], past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache, logits = step.past_key_values, step.logits[0]
    if unlikely and forced[-1] in tops[-1][0]:
        raise ValueError("The unlikely-token control must be outside the top five")
    return {
        "logprobs": scores,
        "top_ids": [tokens for tokens, _ in tops[-TOP_WINDOW:]],
        "top_logprobs": [values for _, values in tops[-TOP_WINDOW:]],
        "greedy": greedy[:targets],
        "continuations": forced,
        "natural": greedy if stop is None else greedy[: stop + 1],
        "finish": ["length", len(greedy)] if stop is None else ["stop", stop],
    }


def dump_qwen_hf(model_path, dtype, chunk=None, long=False) -> dict:
    """Use the conditional model's text path and score raw logits with cached decode."""
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path, output_loading_info=True
    )
    if model.dtype != getattr(torch, dtype):
        raise ValueError("Reference checkpoint's default precision differs from the requested run")
    unexpected = [key for key in info["unexpected_keys"] if not key.startswith("mtp.")]
    if unexpected or info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise ValueError(f"Failed to load Qwen reference weights: {info}")
    model = model.cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    excluded = qwen_sampling_mask(model, tokenizer)
    stop_ids = model.generation_config.eos_token_id
    stop_ids = stop_ids if isinstance(stop_ids, list) else [stop_ids]
    texts = long_prompts(tokenizer) if long else prompt_texts(tokenizer)
    prompts = [tokenize(tokenizer, prompt) for prompt in texts]
    report = {
        "format_version": QWEN_FORMAT,
        "tokenized": prompts,
        "attention": model.config.text_config._attn_implementation,
    }
    with torch.inference_mode():
        for i, prompt in enumerate(prompts):
            row = qwen_trace(
                model, prompt, excluded, stop_ids, unlikely=i == 0, chunk=chunk, long=long
            )
            for name, values in row.items():
                report.setdefault(name, []).append(values)
    return report


def dump_hf(model_path, dtype, chunk=None, long=False) -> dict:
    """Record a reference report with Transformers, as for the tiny random checkpoints.

    Legacy fixtures recompute the whole sequence. Hybrid fixtures also test cached decode.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if AutoConfig.from_pretrained(model_path).model_type == "qwen3_5":
        return dump_qwen_hf(model_path, dtype, chunk, long)
    if chunk is not None or long:
        raise ValueError("HF chunking and long replay require Qwen3.5")

    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=getattr(torch, dtype))
    model = model.cuda().eval()
    stop_ids = model.generation_config.eos_token_id
    stop_ids = stop_ids if isinstance(stop_ids, list) else [stop_ids]
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    report = {key: [] for key in ("greedy", "logprobs", "top_ids", "top_logprobs")}
    report.update(natural=[], finish=[])
    report["tokenized"] = [tokenize(tokenizer, prompt) for prompt in prompt_texts(tokenizer)]
    with torch.inference_mode():
        for prompt in report["tokenized"]:
            ids = torch.tensor([prompt], device="cuda")
            for _ in range(MAX_NEW_TOKENS):  # No KV cache: each step recomputes everything.
                ids = torch.cat([ids, model(ids).logits[:, -1:].argmax(-1)], dim=1)
            report["greedy"].append(ids[0, len(prompt) :].tolist())
            # Input excludes the last target, so every continuation ID is scored.
            logprobs = model(ids[:, :-1]).logits[0].float().log_softmax(-1)  # [P+31, V]
            report["logprobs"].append(logprobs.gather(1, ids[0, 1:, None])[:, 0].tolist())
            values, tokens = logprobs[-TOP_WINDOW:].topk(TOP_K)
            report["top_ids"].append(tokens.tolist())
            report["top_logprobs"].append(values.tolist())
            natural = model.generate(
                ids[:, : len(prompt)], max_new_tokens=STOP_BUDGET, do_sample=False
            )[0, len(prompt) :].tolist()
            report["natural"].append(natural)
            stopped = natural[-1] in stop_ids
            report["finish"].append(["stop" if stopped else "length", len(natural) - stopped])
    return report


def dump_sglang(model_path, dtype) -> dict:
    """Record a reference report with SGLang: one scored request per prompt, then a free run."""
    import sglang

    engine = sglang.Engine(
        model_path=model_path,
        dtype=dtype,
        mem_fraction_static=0.85,  # Engines run one at a time; 30B MoE needs ~61 GB.
        disable_cuda_graph=True,
        disable_radix_cache=True,
        disable_overlap_schedule=True,
        random_seed=0,
        log_level="error",
    )
    report = {key: [] for key in ("greedy", "logprobs", "top_ids", "top_logprobs")}
    report.update(natural=[], finish=[])
    try:
        tokenizer = engine.tokenizer_manager.tokenizer
        report["tokenized"] = [tokenize(tokenizer, prompt) for prompt in prompt_texts(tokenizer)]
        greedy = {"temperature": 0, "max_new_tokens": MAX_NEW_TOKENS, "ignore_eos": True}
        for prompt in report["tokenized"]:
            # One request: prefill scores the prompt tokens, decode scores each new token.
            result = engine.generate(
                input_ids=prompt,
                sampling_params=greedy,
                return_logprob=True,
                logprob_start_len=0,
                top_logprobs_num=TOP_K,
            )
            meta = result["meta_info"]
            report["greedy"].append(result["output_ids"])
            scores = meta["input_token_logprobs"][1:] + meta["output_token_logprobs"]
            report["logprobs"].append([logprob for logprob, _, _ in scores])
            tops = (meta["input_top_logprobs"][1:] + meta["output_top_logprobs"])[-TOP_WINDOW:]
            report["top_ids"].append([[token for _, token, _ in row] for row in tops])
            report["top_logprobs"].append([[logprob for logprob, _, _ in row] for row in tops])
            result = engine.generate(
                input_ids=prompt,
                sampling_params={"temperature": 0, "max_new_tokens": STOP_BUDGET},
            )
            natural = result["output_ids"]  # Ends with the stop token, if one was hit.
            stopped = result["meta_info"]["finish_reason"]["type"] == "stop"
            report["natural"].append(natural)
            report["finish"].append(["stop" if stopped else "length", len(natural) - stopped])
    finally:
        engine.shutdown()
    return report


@contextmanager
def qwen_fault(engine, fault):
    """Install one deliberately wrong operation for an eager run, then restore it."""
    if fault not in QWEN_FAULTS:
        yield
        return

    from dataclasses import replace
    from unittest.mock import patch

    import torch
    from nanosgl.model import GemmaRMSNorm, RotaryEmbedding
    from torch.nn import functional as F

    config = engine.config
    shape = config.model_config
    if not shape.is_qwen3_5 or config.world.size != 1 or config.cuda_graph_bs != []:
        raise ValueError("Qwen fault controls require one eager hybrid model")
    applied = False
    if fault == "silu-gate":
        sigmoid = torch.Tensor.sigmoid

        def wrong_gate(x):
            """Target only the per-head output gate. The GDN beta has two dimensions."""
            nonlocal applied
            if x.ndim == 3 and x.shape[1:] == (shape.num_qo_heads, shape.head_dim):
                applied = True
                return F.silu(x)
            return sigmoid(x)

        change = patch.object(torch.Tensor, "sigmoid", wrong_gate)
    elif fault == "no-gemma-offset":

        def plain_norm(layer, x):
            """Leave every zero-centered scale uncorrected, preserving the GDN norm."""
            nonlocal applied
            applied = True
            return F.rms_norm(x.float(), layer.weight.shape, layer.weight.float(), layer.eps).to(
                x.dtype
            )

        change = patch.object(GemmaRMSNorm, "forward", plain_norm)
    elif fault == "full-rope":
        with torch.device(engine.device):
            wrong = RotaryEmbedding(replace(shape, partial_rotary_factor=1.0), engine.max_seq_len)

        def rotate_all(positions, query, key):
            """Rotate even the coordinates normally left untouched."""
            nonlocal applied
            applied = True
            return wrong.forward(positions, query, key)

        change = patch.object(engine.model.rope, "forward", rotate_all)
    else:

        def reset_history(_module, inputs):
            """Erase just the active requests' convolution history before each decode."""
            nonlocal applied
            batch = inputs[0]
            if batch.is_decode:
                applied = True
                slots = batch.linear_metadata.slots[: batch.size].long()
                engine.state_pool.conv.index_fill_(1, slots, 0)

        change = engine.model.register_forward_pre_hook(reset_history)
    with change:
        yield
    if not applied:
        raise ValueError(f"Fault {fault} never executed")


def replay_nanosgl(llm, prompt, targets, *, ignore_eos=True):
    """Score one text or visual prompt, then feed back the reference tokens in order.

    A prefill chunk's last row predicts the next prompt token. Only the final
    chunk starts the continuation. Decode graphs skip the hook but still call
    the sampler, so scoring continues there.
    """
    from unittest.mock import patch

    import nanosgl.engine as engine
    import torch
    from nanosgl.core import SamplingParams

    model = llm.scheduler.engine.model
    world = llm.scheduler.engine.config.world
    scores, tops = [], []
    unfinished = False
    original = engine.sample
    continuation = iter(targets)

    def score_chunk(_module, inputs, hidden):
        nonlocal unfinished
        batch = inputs[0]
        if hidden is None or not batch.is_prefill:  # Earlier PP stages have no head.
            return
        req = batch.reqs[0]
        unfinished = req.is_prefill_chunk
        ids = req.input_ids[req.cached_len + 1 : min(req.scheduled_len + 1, len(prompt))]
        if ids:  # Every TP rank participates in the vocabulary projection.
            labels = torch.tensor(ids, device=hidden.device)
            score_prompt(model.lm_head, hidden[: len(ids)], labels, scores, tops)

    def force(logits, args):
        if unfinished:
            return original(logits, args)  # The scheduler discards this sample.
        token = torch.tensor([next(continuation)], device=logits.device)
        score_rows(raw_scores(logits), token, scores, tops)
        return token

    params = SamplingParams(max_tokens=len(targets), ignore_eos=ignore_eos)
    with model.model.register_forward_hook(score_chunk), patch.object(engine, "sample", force):
        (output,) = llm.generate([prompt], params)
    if ignore_eos and output["token_ids"] != targets:
        raise ValueError("The engine did not consume the complete forced continuation")
    if world.rank == world.size - 1 and len(scores) != len(prompt) - 1 + len(targets):
        raise ValueError("Incomplete scoring: check the context limit and KV pool")
    return scores, tops, output["token_ids"]


def dump_nanosgl(model_path, dtype, reference, fault=None, **settings) -> dict:
    """Run freely as a batch, then replay each score and stop history separately."""
    from unittest.mock import patch

    import torch
    from nanosgl.core import SamplingParams
    from nanosgl.llm import LLM
    from nanosgl.server import tokenize as server_tokenize

    long = reference.get("long", False)
    targets = LONG_TARGETS if long else MAX_NEW_TOKENS
    options = {
        "num_page_override": 32768,
        "max_running_req": 8,
        "max_seq_len_override": 16384 if long else 8192,
        "cuda_graph_bs": [],
        "overlap": False,
        "cache_type": "naive",
    }
    options.update(settings)
    if options["cache_type"] != "naive":
        raise ValueError("Parity needs cache_type='naive' to score every prompt position")
    prompts = reference["prompts"]
    report = {key: [] for key in ("logprobs", "top_ids", "top_logprobs", "finish")}
    with (
        LLM(model_path, dtype=getattr(torch, dtype), **options) as llm,
        qwen_fault(llm.scheduler.engine, fault),
        ExitStack() as controls,
    ):
        engine = llm.scheduler.engine
        if fault == "no-topk-renorm":
            for module in engine.model.modules():
                if hasattr(module, "renormalize"):
                    controls.enter_context(patch.object(module, "renormalize", False))
        if fault == "decode-rope-shift":
            forward = engine.forward_batch

            def shift_decode(batch, args):
                """Shift every decode token one position too far, including graph replays."""
                if batch.is_decode:
                    batch.positions = batch.positions + 1
                return forward(batch, args)

            controls.enter_context(patch.object(engine, "forward_batch", shift_decode))

        tokenizer = llm.tokenizer
        texts = long_prompts(tokenizer) if long else prompt_texts(tokenizer)
        report["tokenized"] = [server_tokenize(tokenizer, p) for p in texts]
        params = SamplingParams(temperature=0, max_tokens=targets, ignore_eos=True)
        report["greedy"] = [result["token_ids"] for result in llm.generate(prompts, params)]
        if any(len(ids) != targets for ids in report["greedy"]):
            raise ValueError("Generation was clipped: increase the context limit or KV pool")
        given = zip(prompts, reference["continuations"], reference["natural"], strict=True)
        for prompt, forced, natural in given:
            scores, tops, _ = replay_nanosgl(llm, prompt, forced)
            report["logprobs"].append(scores)
            report["top_ids"].append([tokens for tokens, _ in tops[-TOP_WINDOW:]])
            report["top_logprobs"].append([values for _, values in tops[-TOP_WINDOW:]])

            # Replay through the first token Nano would stop on, or the last
            # reference token. A stopping token is consumed but never returned.
            stops = llm.scheduler.eos_token_ids
            end = next((i for i, t in enumerate(natural) if t in stops), len(natural) - 1)
            _, _, emitted = replay_nanosgl(
                llm, prompt + natural[:end], [natural[end]], ignore_eos=False
            )
            report["finish"].append(["length" if emitted else "stop", end + len(emitted)])
    return report


def _nanosgl_rank(rank, size, kind, results, model_path, dtype, reference, settings):
    """One rank's process of a TP or PP run. Only the sampling rank sends its report."""
    from nanosgl.distributed import DistributedInfo

    info = {f"{kind}_info": DistributedInfo(rank, size)}
    report = dump_nanosgl(model_path, dtype, reference, **info, **settings)
    if rank == size - 1:  # The sampling rank; see Engine.forward_batch.
        results.put(report)


def dump_nanosgl_ranks(model_path, dtype, reference, kind, size, **settings) -> dict:
    """Run dump_nanosgl as ``size`` TP or PP rank processes; return the last rank's report.

    A rank that fails, or 15 minutes without a report, raises. No worker is left running.
    """
    import multiprocessing as mp

    context = mp.get_context("spawn")
    results, workers = context.Queue(), []
    try:
        for rank in range(size):
            args = (rank, size, kind, results, model_path, dtype, reference, settings)
            worker = context.Process(target=_nanosgl_rank, args=args)
            worker.start()
            workers.append(worker)
        deadline = time.monotonic() + 900
        while True:
            try:
                report = results.get(timeout=1)
                break
            except queue.Empty:
                if any(worker.exitcode not in (None, 0) for worker in workers):
                    raise RuntimeError("A parity worker failed; see its traceback above")
                if all(worker.exitcode is not None for worker in workers):
                    # Queue's feeder can finish just after the timed get. Exited
                    # producers have flushed it, so check once more before failing.
                    try:
                        report = results.get(timeout=1)
                        break
                    except queue.Empty:
                        raise RuntimeError("All parity workers exited without a report") from None
                if time.monotonic() >= deadline:
                    raise TimeoutError("Parity workers did not finish within 15 minutes")
        for worker in workers:
            worker.join(timeout=10)
            if worker.exitcode != 0:
                raise RuntimeError("A parity worker failed or did not shut down")
        return report
    finally:
        for worker in workers:
            if worker.is_alive():
                try:
                    os.kill(worker.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
        for worker in workers:
            worker.join(timeout=5)
            if worker.is_alive():
                worker.kill()
                worker.join()
        results.close()
        results.join_thread()


def checkpoint_digest(model_path) -> str:
    """Fingerprint tokenizer, config and index, or the tiny fixture's whole weight file."""
    folder = Path(model_path)
    files = [
        "config.json",
        "generation_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "chat_template.jinja",
    ]
    index = "model.safetensors.index.json"
    files.append(index if (folder / index).exists() else "model.safetensors")
    digest = hashlib.sha256()
    for name in files:
        digest.update(name.encode())
        with (folder / name).open("rb") as fp:
            for chunk in iter(lambda: fp.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def replay_digest(report: dict) -> str:
    """The two engines must use the same weights, prompt IDs, targets and stop histories."""
    keys = (
        "model",
        "model_commit",
        "checkpoint_sha256",
        "dtype",
        "prompts",
        "continuations",
        "stop_histories",
        "score_domain",
        "stop_budget",
    )
    manifest = {key: report[key] for key in keys}
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def validate_report(report: dict) -> None:
    """Raise ValueError unless the report is complete, well formed, and consistent with itself."""
    if not isinstance(report, dict) or report.get("format_version") not in (
        FORMAT_VERSION,
        QWEN_FORMAT,
    ):
        raise ValueError("Unsupported report format: record it again with this tool")
    if report.get("dtype") not in ("bfloat16", "float16") or not report.get("model"):
        raise ValueError("Report must identify its model and dtype")
    prompts = report["prompts"]
    rows = ("tokenized", "continuations", "greedy", "logprobs", "top_ids", "top_logprobs")
    if not prompts or not all(len(report[key]) == len(prompts) for key in (*rows, "finish")):
        raise ValueError("Report must have one row per prompt in: finish, " + ", ".join(rows))
    for i, prompt in enumerate(prompts):
        forced, scores = report["continuations"][i], report["logprobs"][i]
        reason, count = report["finish"][i]
        if reason not in ("stop", "length") or type(count) is not int or count < 0:
            raise ValueError("A finish row is ['stop' or 'length', token count]")
        for ids in (prompt, forced, report["greedy"][i]):
            if not ids or any(type(token) is not int or token < 0 for token in ids):
                raise ValueError("Token sequences must contain nonnegative integer IDs")
        if len(scores) != len(prompt) - 1 + len(forced):
            raise ValueError(
                "Missing scores: every prompt target and continuation token must be scored"
            )
        top_ids, top_logprobs = report["top_ids"][i], report["top_logprobs"][i]
        if not len(top_ids) == len(top_logprobs) == min(len(scores), TOP_WINDOW):
            raise ValueError("Missing top-5 rows for the last positions of a sequence")
        if any(len(set(row)) != TOP_K for row in top_ids) or any(
            len(row) != TOP_K for row in top_logprobs
        ):
            raise ValueError(f"Every top-5 row needs {TOP_K} different tokens and their scores")
        if any(not math.isfinite(x) or x > 1e-5 for x in scores + sum(top_logprobs, [])):
            raise ValueError("Logprobs must be finite and nonpositive")
        if any(row != sorted(row, reverse=True) for row in top_logprobs):
            raise ValueError("Top-5 rows must list the likeliest token first")
        # A forced token's score must fit its position's top-5 row. Rows that are
        # shifted by one position fail here, before they can distort a comparison.
        targets = (prompt + forced)[-len(top_ids) :]
        for target, score, ids, values in zip(
            targets, scores[-len(top_ids) :], top_ids, top_logprobs, strict=True
        ):
            listed = dict(zip(ids, values)).get(target)
            off = score - min(values) if listed is None else abs(score - listed)
            if off > 2e-5:  # Unlisted tokens score at or below the fifth; listed ones match.
                raise ValueError("Top-5 rows do not line up with the forced-token scores")
    if report["format_version"] == QWEN_FORMAT:
        if report["manifest_sha256"] != replay_digest(report):
            raise ValueError("Qwen replay manifest does not match the scored history")
        long = report.get("long", False)
        budget = LONG_TARGETS if long else QWEN_STOP_BUDGET
        if report["score_domain"] != "raw_checkpoint" or report["stop_budget"] != budget:
            raise ValueError("Wrong score domain or stop budget")
        if long and tuple(map(len, prompts)) != LONG_LENGTHS:
            raise ValueError("Long replay requires both 4K and 8K prompts")
        targets = LONG_TARGETS if long else MAX_NEW_TOKENS
        if report["engine"] == "hf" and report["stop_histories"] != report["natural"]:
            raise ValueError("Stop replay differs from the reference's natural run")
        for greedy, forced, natural in zip(
            report["greedy"], report["continuations"], report["stop_histories"], strict=True
        ):
            if len(greedy) != targets or len(forced) != targets:
                raise ValueError("Incomplete cached continuation")
            if not 0 < len(natural) <= budget:
                raise ValueError("Missing or excessive stop history")
        if report["continuations"][0][-1] in report["top_ids"][0][-1]:
            raise ValueError("Expected a scored target outside the top five")


def exact_replay(report: dict) -> bool:
    """Apply the Qwen3.8 policy to both Hub and local copies of the checkpoint."""
    if report["format_version"] == QWEN_FORMAT:
        return report["model"] != QWEN_MODELS["tiny-qwen3-5"]["model"]
    return "media" in report or report["model"] == QWEN_MODELS["qwen3.8-27b"]["model"]


def logprob_errors(report: dict, reference: dict) -> tuple[list[float], list[float], list[float]]:
    """Errors at all positions, at uncertain positions, and at decode positions."""
    validate_report(reference)
    validate_report(report)
    # Red and blue images of the same size have identical token IDs. Compare
    # pixel, grid and position fingerprints before interpreting their logits.
    if report.get("media") != reference.get("media"):
        raise ValueError("Different media inputs or rotary positions")
    for key in ("model", "model_commit", "dtype", "prompts", "continuations", "manifest_sha256"):
        if report.get(key) != reference.get(key):
            raise ValueError(
                f"Different {key}: reports must score the same checkpoint, dtype, and IDs"
            )
    errors, uncertain, decode = [], [], []
    rows = zip(report["logprobs"], reference["logprobs"], reference["continuations"], strict=True)
    for ours, theirs, forced in rows:
        # The final prefill position scores forced[0]; each later token needs a decode step.
        first_decode = len(ours) - len(forced) + 1
        for position, (a, b) in enumerate(zip(ours, theirs, strict=True)):
            error = abs(a - b)
            errors.append(error)
            if position >= first_decode:
                decode.append(error)
            # Keep asymmetric confidence errors. NaNs have already failed validation.
            if min(a, b) < CERTAIN_LOGPROB:
                uncertain.append(error)
    return errors, uncertain, decode


def kl_lower_bound(theirs: dict[int, float], ours: dict[int, float]) -> float:
    """A lower bound on KL(reference || ours) from two top-five rows, at one position.

    Merging tokens into one outcome can only lower a KL. Keep each token that both rows
    list, and merge the others into two outcomes: the tokens that only the reference
    lists, and everything else. Ours gives the first outcome some chance x that no row
    records. A token outside its five is no likelier than the fifth, and x is part of
    what ours has left outside its five. Those two facts cap x. The KL is smallest when
    ours splits its chance between the two outcomes as the reference does, or as near
    to that as the cap allows. The same holds with the roles swapped, for the tokens
    that only ours lists. Both results are lower bounds, so return the larger.
    """

    def part(p: float, q: float) -> float:  # One outcome's share of a KL. 0 log 0 = 0.
        """p * log(p / q), with q kept above zero."""
        return p * math.log(p / max(q, 1e-300)) if p > 0 else 0.0

    p, q = ({token: math.exp(value) for token, value in row.items()} for row in (theirs, ours))
    shared = p.keys() & q.keys()
    known = sum(p[token] * (theirs[token] - ours[token]) for token in shared)
    alone = TOP_K - len(shared)  # How many tokens each row lists alone.
    p_alone, q_alone = (sum(row[token] for token in row.keys() - shared) for row in (p, q))
    # What each engine has left outside its five. Reports keep five decimals, so a sum
    # of probabilities is known to about 1e-5: allow for that much more.
    p_out, q_out = (max(1 - sum(row.values()), 0.0) + 1e-5 for row in (p, q))
    p_rest, q_rest = p_alone + p_out, q_alone + q_out  # Not on a shared token.
    x = min(alone * min(q.values()), q_out, q_rest * p_alone / p_rest)
    y = min(alone * min(p.values()), p_out, p_rest * q_alone / q_rest)  # The roles swapped.
    return max(
        known + part(p_alone, x) + part(p_out, q_rest - x),
        known + part(y, q_alone) + part(p_rest - y, q_out),
        0.0,
    )


def rank_metrics(rows, *, legacy=False):
    """Compare next-token distributions on the rows with recorded top-five predictions."""
    same, exact, flips, differences, divergences = 0, 0, [0.0], [], []
    for our_ids, our_values, their_ids, their_values in rows:
        exact += our_ids == their_ids and our_values == their_values
        ours, theirs = dict(zip(our_ids, our_values)), dict(zip(their_ids, their_values))
        shared = ours.keys() & theirs.keys()
        differences += [
            abs(ours[token] - theirs[token])
            for token in shared
            if not legacy
            or max(ours[token] - our_values[0], theirs[token] - their_values[0]) >= LIKELY
        ]
        if our_ids[0] == their_ids[0]:
            same += 1
        else:
            # How far the engines disagree about these two tokens: each one's preference
            # for its own choice. A token outside a top five scores at most the fifth
            # value there, so the flip is then at least this large.
            flips.append(
                ours[our_ids[0]]
                - ours.get(their_ids[0], our_values[-1])
                + theirs[their_ids[0]]
                - theirs.get(our_ids[0], their_values[-1])
            )
        divergences.append(kl_lower_bound(theirs, ours))
    missing = math.inf if legacy else None  # No shared token means no error estimate.
    return {
        "same_top": same / len(divergences),
        "top5_exact": exact,
        "top5_shared": len(differences),
        "flip_max": max(flips),
        "top5_mean": statistics.fmean(differences) if differences else missing,
        "top5_max": max(differences, default=missing),
        "kl_mean": statistics.fmean(divergences),
        "kl_max": max(divergences),
    }


def score_differences(hf, nano, hf_top, nano_top, prefill):
    """Summarize a fixed-history replay before rounding any log-probabilities."""
    errors = [abs(a - b) for a, b in zip(hf, nano, strict=True)]
    if not all(map(math.isfinite, errors)):
        raise ValueError("Nonfinite target log-probability")
    if len(hf_top) != min(TOP_WINDOW, len(hf)):
        raise ValueError("Incomplete top-five coverage")
    top = list(zip(nano_top, hf_top, strict=True))
    ranks = rank_metrics((*n, *h) for n, h in top)
    return {
        "prefill": prefill,
        "decode": len(errors) - prefill,
        "prefill_max": max(errors[:prefill]),
        "decode_max": max(errors[prefill:]),
        # The position counts above determine how many zeros to restore for the median.
        "nonzero": [error for error in errors if error],
        "ranked": len(top),
        "top1": sum(n[0][0] == h[0][0] for n, h in top),
        **ranks,
    }


def metrics(report: dict, reference: dict) -> dict:
    """Every number of the parity table, for one report against its reference."""
    errors, uncertain, decode = logprob_errors(report, reference)
    legacy = not exact_replay(reference)
    rows = zip(
        *(sum(r[key], []) for r in (report, reference) for key in ("top_ids", "top_logprobs")),
        strict=True,
    )
    greedy = list(zip(report["greedy"], reference["greedy"], strict=True))
    stops = list(zip(report["finish"], reference["finish"], strict=True))
    tokenized = zip(report["tokenized"], reference["prompts"], strict=True)
    return {
        "prompts": len(greedy),
        "median": statistics.median(uncertain or [0.0]) if legacy else statistics.median(errors),
        "max": max(errors),
        "decode_max": max(decode, default=0.0),
        **rank_metrics(rows, legacy=legacy),
        "prompt_id_mismatches": sum(a != b for a, b in tokenized),
        "greedy_identical": sum(a == b for a, b in greedy),
        "stop_mismatches": sum(a != b for a, b in stops),
        "stops_by_token": sum(theirs[0] == "stop" for _, theirs in stops),
    }


def verdict(report: dict, reference: dict, limits: str = "dense") -> tuple[dict, list[str]]:
    """Compare the stored Qwen3.8 values exactly, even when a small error rounds to zero in a table."""
    measured = metrics(report, reference)
    if exact_replay(reference):
        fields = ("logprobs", "top_ids", "top_logprobs", "greedy", "finish")
        different = [key for key in fields if report[key] != reference[key]]
        if measured["prompt_id_mismatches"]:
            different.append("tokenized")
        if "media" in reference:
            # The visual reference runs one request at a time. Check both Nano modes.
            def single(r):
                return r["single_greedy"] if r["engine"] == "nanosgl" else r["greedy"]

            if single(report) != single(reference):
                different.append("single_greedy")
        return measured, different
    return measured, [name for name, limit in LIMITS[limits].items() if measured[name] > limit]


def cells(m: dict, *, exact=False) -> list[str]:
    """One table cell per entry of COLUMNS."""
    n = m["prompts"]
    fmt = ".6g" if exact else ".3f"
    return [
        f"{n - m['prompt_id_mismatches']}/{n}",
        f"{m['median']:{fmt}} / {m['max']:{fmt}} / {m['decode_max']:{fmt}}",
        f"{m['same_top']:.1%} (largest flip {m['flip_max']:{fmt}})",
        "No shared tokens"
        if m["top5_mean"] is None
        else f"{m['top5_mean']:{fmt}} / {m['top5_max']:{fmt}}",
        f"{m['kl_mean']:.1e} / {m['kl_max']:.1e}",
        f"{m['greedy_identical']}/{n}",
        f"{n - m['stop_mismatches']}/{n} ({m['stops_by_token']} at a stop token)",
    ]


def compare(paths: list[str], limits: str = "dense") -> int:
    """Print a verdict for each candidate against the first report. Return 1 if any fails."""
    if len(paths) < 2:
        raise ValueError("Provide a reference report and at least one candidate")
    reference = json.loads(Path(paths[0]).read_text())
    try:
        validate_report(reference)
    except (KeyError, TypeError, ValueError) as error:
        print(f"{paths[0]}: FAIL {error}")
        return 1
    exact = exact_replay(reference)
    mode = "exact saved values" if exact else f"{limits} limits"
    print(f"reference: {paths[0]}, {mode}")
    failed = False
    for path in paths[1:]:
        try:
            measured, beyond = verdict(json.loads(Path(path).read_text()), reference, limits)
            labelled = "; ".join(f"{a}: {b}" for a, b in zip(COLUMNS, cells(measured, exact=exact)))
            print(f"{path}: {'FAIL on ' + ', '.join(beyond) if beyond else 'PASS'}\n  {labelled}")
            failed |= bool(beyond)
        except (OSError, KeyError, TypeError, ValueError) as error:
            print(f"{path}: FAIL {error}")
            failed = True
    return int(failed)


def continuation_scores(ref, report, sglang=None):
    """Align compact continuation-only reports to the published input IDs."""
    validate_report(ref)
    columns = [report["hf"], report["nanosgl"]]
    if sglang is not None:
        columns.append(sglang["continuation_logprobs"])
    for source in (report, sglang):
        if source is not None and source["manifest_sha256"] != ref["manifest_sha256"]:
            raise ValueError("Different replay histories")
    for targets, *rows in zip(ref["continuations"], *columns, strict=True):
        if any(len(row) != len(targets) or not all(map(math.isfinite, row)) for row in rows):
            raise ValueError("Incomplete or non-finite continuation scores")
        yield list(zip(*rows, strict=True))


def precision_gaps(ref, report):
    """Compare full-sequence HF and cached Nano at the same FP32 target positions."""
    for prompt, scores in zip(ref["prompts"], continuation_scores(ref, report), strict=True):
        gaps = [abs(a - b) for a, b in scores]
        yield len(prompt), len(gaps) - 1, gaps[0], max(gaps[1:])


def default_summary(defaults) -> tuple[list[str], float]:
    """Evaluate fixed-token scores separately from EOS-aware free generation."""
    if "scoring" not in defaults or "free" not in defaults:
        raise ValueError(
            "This report lacks unrounded score or generation data. Rerun tests/defaults.py."
        )
    inputs = []
    for key in ("hf", "hf-long"):
        ref = json.loads((REPORTS / "qwen3.8-27b" / f"{key}.json").read_text())
        for prompt, scores in zip(
            ref["prompts"], continuation_scores(ref, defaults[key]), strict=True
        ):
            inputs.append((len(prompt), scores))

    rows = []
    for (length, scores), stats, response in zip(
        inputs, defaults["scoring"], defaults["free"], strict=True
    ):
        positions = length + len(scores) - 1
        if (
            stats["prefill"] != length
            or stats["decode"] != len(scores) - 1
            or stats["ranked"] != min(TOP_WINDOW, positions)
        ):
            raise ValueError("Incomplete prefill or decode coverage")
        # Rounded scores can hide a difference, but an exact pair can never
        # become different when both scores are rounded to six places.
        gaps = [abs(h - n) for h, n in scores]
        if (
            (gaps[0] and not stats["prefill_max"])
            or (any(gaps[1:]) and not stats["decode_max"])
            or len(stats["nonzero"]) > positions
            or max(stats["nonzero"], default=0) != max(stats["prefill_max"], stats["decode_max"])
        ):
            raise ValueError("Saved log-probabilities disagree with the measured maxima")
        rows.append({**stats, **response})

    def column(group):
        def total(key):
            return sum(r[key] for r in group)

        def peak(key):
            return max(r[key] for r in group)

        def matches(key, field):
            count = sum(field(r, "hf") == field(r, key) for r in group)
            return f"{count}/{len(group)}"

        errors = [gap for r in group for gap in r["nonzero"]]
        errors += [0.0] * (total("prefill") + total("decode") - len(errors))
        top5 = "No shared tokens on at least one prompt"
        if all(r["top5_shared"] for r in group):
            mean = sum(r["top5_mean"] * r["top5_shared"] for r in group) / total("top5_shared")
            top5 = f"{mean:.6g} / {peak('top5_max'):.6g}"
        kl = sum(r["kl_mean"] * r["ranked"] for r in group) / total("ranked")
        metrics = {
            "Prompt count": len(group),
            "Targets scored, prefill / decode": f"{total('prefill'):,} / {total('decode'):,}",
            "Median absolute log-prob error": f"{statistics.median(errors):.6g}",
            "Max prefill log-prob error": f"{peak('prefill_max'):.6g}",
            "Max decode log-prob error": f"{peak('decode_max'):.6g}",
            "Top-1 token agreement": f"{total('top1'):,}/{total('ranked'):,}",
            "Exact top-5 IDs and log-probs": f"{total('top5_exact'):,}/{total('ranked'):,}",
            "Shared top-5 log-prob error, mean / max": top5,
            "KL lower bound, mean / max": f"{kl:.6g} / {peak('kl_max'):.6g}",
        }
        for label, key in (("single", "nanosgl"), ("batched", "batched")):
            metrics[f"Exact greedy token IDs, {label}"] = matches(key, lambda r, k: r[k])
            metrics[f"Output length agreement, {label}"] = matches(key, lambda r, k: len(r[k]))
            metrics[f"Stop reason agreement, {label}"] = matches(key, lambda r, k: r[k + "_stop"])
        return metrics

    columns = [column(group) for group in (rows[:-2], rows[-2:-1], rows[-1:], rows)]
    lines = [
        "| BF16 Nano vs Transformers | Standard | 4K | 8K | All |",
        "|---|---:|---:|---:|---:|",
        *(
            "| " + label + " | " + " | ".join(str(c[label]) for c in columns) + " |"
            for label in columns[0]
        ),
    ]
    return lines, max(max(r["prefill_max"], r["decode_max"]) for r in rows)


def native_metrics(hf, nano, native):
    """Compare only identical targets with identical preceding IDs, never a rejoined suffix."""
    if native["reference_manifest_sha256"] != hf["manifest_sha256"]:
        raise ValueError("Different SGLang reference inputs")
    if nano["manifest_sha256"] != hf["manifest_sha256"]:
        raise ValueError("Different Nano reference inputs")
    for i, (prompt, targets, row) in enumerate(
        zip(hf["prompts"], hf["continuations"], native["rows"], strict=True)
    ):
        tokens, scores = row["greedy"], row["scores"]
        if len(tokens) != len(targets) or len(scores) != len(prompt) - 1 + len(tokens):
            raise ValueError("Incomplete SGLang run")
        if not all(map(math.isfinite, scores)):
            raise ValueError("Non-finite SGLang score")
        # The first generated token is predicted at prefill. In two cases the
        # last forced ID is deliberately unlikely even if all greedy IDs match.
        shared = next((j for j, (x, y) in enumerate(zip(tokens, targets)) if x != y), len(tokens))
        end = len(prompt) - 1 + shared
        peaks = []
        for ref in (hf, nano):
            errors = [
                abs(a - b) for a, b in zip(scores[:end], ref["logprobs"][i][:end], strict=True)
            ]
            peaks.append((max(errors[: len(prompt)]), max(errors[len(prompt) :], default=None)))
        yield (
            max(0, shared - 1),
            peaks,
            tokens == hf["greedy"][i],
            tokens == nano["greedy"][i],
            row["finish"] == hf["finish"][i],
        )


def native_summary(sglang, read):
    """Report stock SGLang separately from the adapter that forces a continuation."""
    if sglang["settings"] != {}:
        raise ValueError("The native table requires SGLang engine defaults")
    lines = [
        "| Stock SGLang | Shared cached steps | vs HF prefill / cached | vs Nano prefill / cached | Greedy vs HF | Greedy vs Nano | Stops vs HF |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, candidate in [("hf", "nanosgl-2048"), ("hf-long-whole", "nanosgl-long")]:
        hf = read(key)
        runs = list(native_metrics(hf, read(candidate), sglang[key]))
        groups = [("Standard", runs)] if key == "hf" else [("4K", runs[:1]), ("8K", runs[1:])]
        for label, group in groups:
            n = len(group)
            shared = sum(r[0] for r in group)
            total = n * (len(hf["continuations"][0]) - 1)
            cells = [label, f"{shared}/{total}"]
            for i in (0, 1):
                prefill = max(r[1][i][0] for r in group)
                cached = max((r[1][i][1] for r in group if r[0]), default=None)
                p = f"{prefill:.6f}"
                c = f"{cached:.6f}" if cached is not None else "Untested"
                cells.append(f"{p} / {c}")
            cells.extend(f"{sum(r[i] for r in group)}/{n}" for i in (2, 3, 4))
            lines.append("| " + " | ".join(cells) + " |")
    return lines


def qwen_summary(sglang_path: Path | None = None) -> str:
    """Recompute the README from published reports without loading a model."""
    folder = REPORTS / "qwen3.8-27b"

    def read(stem):
        return json.loads((folder / f"{stem}.json").read_text())

    sglang = json.loads(sglang_path.read_text()) if sglang_path else read("sglang-default")
    lines, _ = default_summary(read("defaults"))
    lines += ["", *native_summary(sglang, read)]
    lines += [
        "",
        "| FP32 Nano vs full-sequence HF | Cached steps | Max decode gap (nats) |",
        "|---|---:|---:|",
    ]
    for length, count, _, peak in precision_gaps(read("hf-long"), read("fp32")):
        lines.append(f"| {length:,} tokens | {count} | {peak:.6f} |")
    lines += [
        "",
        "| BF16, Nano vs whole-prompt HF | Scores | Peak gap | Cached peak | Greedy | Stops | Different fields |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for label, ref, candidate in [
        ("Standard text, 2K", "hf", "nanosgl-2048"),
        ("4K and 8K text", "hf-long-whole", "nanosgl-long"),
        ("Controlled images and video", "multimodal/hf", "multimodal/nanosgl"),
        ("Photo and rover video", "multimodal/hf-natural", "multimodal/nanosgl-natural"),
        ("Visual stress, 17", "multimodal/hf", "multimodal/nanosgl-17"),
        ("Standard text, FA2, 512", "hf", "nanosgl-512"),
        ("Standard text, FA2, 2K", "hf", "nanosgl-combined"),
        ("4K and 8K text, FA2", "hf-long-whole", "nanosgl-long-graphs"),
    ]:
        nano = read(candidate)
        metrics, failed = verdict(nano, read(ref))
        count = sum(map(len, nano["logprobs"]))
        greedy = f"{metrics['greedy_identical']}/{metrics['prompts']}"
        result = ", ".join(failed) or "None"
        stops = f"{metrics['prompts'] - metrics['stop_mismatches']}/{metrics['prompts']}"
        lines.append(
            f"| {label} | {count:,} | {metrics['max']:.6f} | {metrics['decode_max']:.6f} | {greedy} | {stops} | {result} |"
        )

    return "\n".join(lines)


def candidates(spec: dict) -> dict[str, list[str]]:
    """A model's reports besides the reference: file name -> extra `dump` arguments."""
    variants = spec.get("variants", {}).items()
    return {
        "nanosgl": [],
        **{f"nanosgl-{label}": ["--options", json.dumps(options)] for label, options in variants},
        **{f"broken-{fault}": ["--fault", fault] for fault in spec.get("faults", [])},
    }


def tables() -> tuple[str, str, bool]:
    """README's block, docs/parity/README.md's block, and whether all is as expected."""
    head = " | ".join(COLUMNS) + " | Result |\n" + "|---" * (len(COLUMNS) + 2) + "|"
    summary, details, setups, ok = [f"| Model | {head}"], [f"| Report | {head}"], set(), True
    for name, spec in MODELS.items():
        rows, passed, caught, faults = [], 0, 0, len(spec.get("faults", []))
        try:
            path = REPORTS / name / f"{spec.get('reference', 'sglang')}.json"
            reference = json.loads(path.read_text())
            validate_report(reference)  # Here, so that the error names this file.
            for stem in candidates(spec):
                path = REPORTS / name / f"{stem}.json"
                measured, beyond = verdict(json.loads(path.read_text()), reference, spec["limits"])
                rows.append(" | ".join(cells(measured)))
                if stem.startswith("broken"):  # A deliberate fault must be caught.
                    result = f"FAIL, as intended ({', '.join(beyond)})" if beyond else "NOT CAUGHT"
                    caught += bool(beyond)
                else:
                    result = f"FAIL ({', '.join(beyond)})" if beyond else "PASS"
                    passed += not beyond
                details.append(f"| `{name}/{stem}.json` | {rows[-1]} | {result} |")
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}: {error!r}. To record it: parity.py run {name}") from None
        healthy = len(rows) - faults
        good = passed == healthy and caught == faults
        ok &= good
        if reference["engine"] == "sglang":  # rows[0] is the default configuration.
            result = f"{'PASS' if good else 'FAIL'}: {passed} of {healthy} runs"
            result += f", {caught} of {faults} faults caught" if faults else ""
            summary.append(f"| {spec['model']} | {rows[0]} | {result} |")
            version = reference["packages"]["sglang"]
            setups.add(f"SGLang {version}, {reference['dtype']}, {reference['gpu']}")
    summary.append(f"\nMeasured against {'; '.join(sorted(setups))}.")
    for kind, limits in LIMITS.items():
        details.append(f"\nLimits, {kind}: " + ", ".join(f"`{k}` ≤ {v}" for k, v in limits.items()))
    return "\n".join(summary), "\n".join(details), ok


def write_tables() -> int:
    """Rewrite the block between the parity markers of both READMEs. Return 0 if all is well."""
    summary, details, ok = tables()
    for path, body in ((ROOT / "README.md", summary), (REPORTS / "README.md", details)):
        head, start, rest = path.read_text().partition("<!-- parity:start -->\n")
        _, end, tail = rest.partition("<!-- parity:end -->")
        if not start or not end:
            raise ValueError(f"{path} needs <!-- parity:start --> and <!-- parity:end --> lines")
        path.write_text(f"{head}{start}{body}\n{end}{tail}")
    print(details)
    return int(not ok)


def run_qwen(name: str, faults: bool) -> int:
    """Stage the pinned HF and Nano runs together. Never replace a published report."""
    spec = QWEN_MODELS[name]
    base = ROOT / ".parity"
    base.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=base, prefix=f"{name}-"))
    print(f"Staging {name} in {folder}", flush=True)
    script = Path(__file__).resolve()
    command = [sys.executable, script, "dump", "--model", spec["model"]]
    hf = folder / "hf.json"
    reference = [*command, "--engine", "hf", "--out", hf]
    if "revision" in spec:
        reference.extend(["--revision", spec["revision"]])
    elif not Path(spec["model"]).is_dir():
        make = script.with_name("make_tiny_checkpoints.py")
        subprocess.run([sys.executable, make, Path(spec["model"]).parent, "--qwen3-5"], check=True)
    subprocess.run(reference, check=True)
    expected = json.loads(hf.read_text())
    if expected["format_version"] != QWEN_FORMAT:
        raise ValueError("Expected a cached Qwen reference")
    optimized = {"max_extend_tokens": spec["chunk"], "cuda_graph_bs": [4, 8], "overlap": True}
    # Change one thing at a time. A shorter chunk alone can move BF16 scores,
    # so every deliberate fault uses the same single-shot schedule as the control.
    eager = {"max_extend_tokens": max(map(len, expected["prompts"]))}
    cases = candidates({"variants": {"combined": optimized}})
    cases["nanosgl"] = ["--options", json.dumps(eager)]
    if faults:
        for fault in QWEN_FAULTS:
            cases[f"broken-{fault}"] = [*cases["nanosgl"], "--fault", fault]
    nano = [*command, "--engine", "nanosgl", "--reference", hf]
    clean = folder / "nanosgl.json"
    failed = False
    for stem, args in cases.items():
        path = folder / f"{stem}.json"
        subprocess.run([*nano, *args, "--out", path], check=True)
        result = json.loads(path.read_text())
        # Test a deliberate fault against the healthy Nano run with identical
        # settings. A pre-existing difference from HF must never count as a catch.
        control = json.loads(clean.read_text()) if stem.startswith("broken-") else expected
        measured, beyond = verdict(result, control)
        if stem == "nanosgl-combined":
            failed |= bool(compare([str(clean), str(path)]))
        if stem.startswith("broken-"):
            # A crash, a malformed report, or a tokenizer mismatch never counts as a catch.
            numeric = set(beyond) - {
                "prompt_id_mismatches",
                "stop_mismatches",
                "tokenized",
                "greedy",
                "finish",
            }
            detected = bool(numeric) and result["fault"] == stem.removeprefix("broken-")
            status = f"caught on {', '.join(sorted(numeric))}" if detected else "NOT CAUGHT"
            failed |= not detected
        else:
            status = f"FAIL on {', '.join(beyond)}" if beyond else "PASS"
            failed |= bool(beyond)
        print(
            f"{path}: {status}\n  {' | '.join(cells(measured, exact=exact_replay(expected)))}",
            flush=True,
        )
    return int(failed)


def run(names: list[str], *, faults: bool = False) -> int:
    """Record every report of the named models (default: all), then rewrite the tables."""
    if unknown := set(names) - set(MODELS) - set(QWEN_MODELS):
        raise ValueError(f"Not in MODELS: {', '.join(sorted(unknown))}")
    os.chdir(ROOT)  # Local checkpoints are named relative to the repository.
    if any(name in QWEN_MODELS for name in names):
        if any(name not in QWEN_MODELS for name in names):
            raise ValueError("Run staged Qwen cases separately from published reports")
        return max(run_qwen(name, faults) for name in names)
    if faults:
        raise ValueError("--faults applies to staged Qwen cases only")
    for name in names or MODELS:
        spec = MODELS[name]
        engine = spec.get("reference", "sglang")
        folder = REPORTS / name
        folder.mkdir(parents=True, exist_ok=True)
        reference = folder / f"{engine}.json"
        script = Path(__file__).resolve()
        dump = [script, "dump", "--model", spec["model"]]
        if engine == "hf":
            if not Path(spec["model"]).is_dir():
                tiny = script.with_name("make_tiny_checkpoints.py")
                subprocess.run([sys.executable, tiny, Path(spec["model"]).parent], check=True)
            command = [sys.executable, *dump, "--engine", engine, "--out", reference]
            command += ["--dtype", spec.get("dtype", "bfloat16")]
            if reference.exists():  # Keep the checkpoint revision the last run recorded.
                revision = json.loads(reference.read_text()).get("model_commit")
                command += ["--revision", revision] if revision else []
            subprocess.run(command, check=True)
        elif not reference.exists():
            raise SystemExit(f"Missing {reference}. Restore it or use dump --engine sglang.")
        else:
            print(f"{name}: using the saved SGLang reference {reference}")
        nanosgl = [sys.executable, *dump, "--engine", "nanosgl", "--reference", reference]
        for stem, arguments in candidates(spec).items():
            subprocess.run([*nanosgl, *arguments, "--out", folder / f"{stem}.json"], check=True)
    return write_tables()


def write_report(path, report: dict) -> None:
    """Save compact Qwen text and visual scores to six decimals, leaving replay data exact."""
    qwen = report["format_version"] == QWEN_FORMAT or "media" in report
    digits = 6 if qwen else 5  # Preserve the earlier tables' five-decimal reports.
    output = report.copy()
    for key in ("logprobs", "top_logprobs"):
        text = json.dumps(report[key], allow_nan=False)
        output[key] = json.loads(text, parse_float=lambda number: round(float(number), digits))
    validate_report(output)
    separators = (",", ":") if qwen else None
    Path(path).write_text(json.dumps(output, allow_nan=False, separators=separators) + "\n")


def dump(args) -> None:
    """Record one report file: pin the checkpoint, run the chosen engine, validate, and write."""
    import torch
    from huggingface_hub import snapshot_download

    reference = json.loads(Path(args.reference).read_text()) if args.reference else None
    if (args.engine == "nanosgl") != bool(args.reference):
        raise ValueError("nanosgl needs --reference; hf and sglang record one")
    if args.reference:
        validate_report(reference)
        if args.model != reference["model"] or "natural" not in reference:
            raise ValueError("--reference must be an hf or sglang report of the same --model")
    elif args.fault or args.options != "{}":
        raise ValueError("--options and --fault configure nanosgl only")
    dtype = reference["dtype"] if reference else args.dtype
    pinned = reference["model_commit"] if reference else args.revision
    model_path, revision = args.model, None  # A local directory has no revision to record.
    if not Path(model_path).is_dir():
        # Freeze weights, config, and tokenizer together, even if the Hub name moves.
        model_path = snapshot_download(
            args.model,
            revision=pinned,
            allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.model", "*.txt", "*.tiktoken"],
        )
        # The Hub returns snapshots/<commit>: record the files that were actually used.
        revision = Path(model_path).name
    if reference and revision != pinned:
        raise ValueError("The checkpoint is not the revision that the reference scored")
    options = json.loads(args.options)
    if getattr(args, "long", False):
        if args.engine != "hf":
            raise ValueError("--long selects HF inputs. Nano follows its --reference.")
        options["long"] = True
    if getattr(args, "hf_prefill_length", None) is not None:
        if args.engine != "hf" or args.hf_prefill_length < 1:
            raise ValueError("--hf-prefill-length requires a positive HF chunk size")
        options["chunk"] = args.hf_prefill_length
    if args.engine == "nanosgl":
        settings = {**options, "fault": args.fault}
        if "pp" in settings and "tp" in settings:
            raise ValueError("Choose TP or PP, not both")
        kind = "pp" if "pp" in settings else "tp"
        size = settings.pop(kind, 1)
        if type(size) is not int or size < 1:
            raise ValueError("Parallel size must be a positive integer")
        measured = (
            dump_nanosgl_ranks(model_path, dtype, reference, kind, size, **settings)
            if size > 1
            else dump_nanosgl(model_path, dtype, reference, **settings)
        )
        measured.update(prompts=reference["prompts"], continuations=reference["continuations"])
    else:
        measured = {"hf": dump_hf, "sglang": dump_sglang}[args.engine](model_path, dtype, **options)
        measured["prompts"] = measured["tokenized"]
        measured.setdefault("continuations", measured["greedy"])
    packages = {}
    for name in ("torch", "transformers", "flashinfer-python", "sglang", "fla-core", "triton"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    report = {
        "format_version": FORMAT_VERSION,
        "engine": args.engine,
        "model": args.model,
        "model_commit": revision,
        "dtype": dtype,
        "gpu": torch.cuda.get_device_name(0),  # The first device that the engine sees.
        "packages": packages,
        "options": options,
        "fault": args.fault,
        **measured,
    }
    if (reference or report)["format_version"] == QWEN_FORMAT:
        long = (reference or options).get("long", False)
        report.update(
            format_version=QWEN_FORMAT,
            score_domain="raw_checkpoint",
            long=long,
            stop_budget=LONG_TARGETS if long else QWEN_STOP_BUDGET,
            stop_histories=(reference or report)["natural"],
            checkpoint_sha256=checkpoint_digest(model_path),
        )
        report["manifest_sha256"] = replay_digest(report)
        if reference and reference["manifest_sha256"] != report["manifest_sha256"]:
            raise ValueError("The reference scored a different checkpoint or replay manifest")
    write_report(args.out, report)
    print(f"{args.engine}: wrote {args.out}")


def main() -> int:
    """Parse the command line and run one command. The return value is the exit status."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run", help="Record reports for models in MODELS")
    runner.add_argument("names", nargs="*", help=f"Default: all of {', '.join(MODELS)}")
    runner.add_argument("--faults", action="store_true", help="Include deliberate Qwen faults")
    summary = commands.add_parser("summary", help="Print Qwen3.8 results from saved reports")
    sources = summary.add_mutually_exclusive_group()
    sources.add_argument("--sglang", type=Path, help="Use a fresh sglang_default.py run")
    sources.add_argument(
        "--defaults",
        type=Path,
        nargs="?",
        const=REPORTS / "qwen3.8-27b/defaults.json",
        help="Show the BF16 comparison from the saved report or a fresh defaults.py run",
    )
    commands.add_parser("table", help="Rewrite the earlier models' tables from saved reports")
    comparer = commands.add_parser("compare", help="Check reports against a reference")
    comparer.add_argument("reports", nargs="+", help="The reference, then candidates")
    comparer.add_argument(
        "--limits",
        choices=list(LIMITS),
        default="dense",
        help="Earlier models only. Qwen3.8 always checks exact saved values.",
    )
    dumper = commands.add_parser("dump", help="Record one report; `run` calls this")
    dumper.add_argument("--engine", choices=["hf", "nanosgl", "sglang"], required=True)
    dumper.add_argument("--model", required=True)
    dumper.add_argument("--out", required=True)
    dumper.add_argument("--reference", help="nanosgl: the report whose token IDs to score")
    dumper.add_argument("--hf-prefill-length", type=int, help="Diagnostic HF prompt chunk size")
    dumper.add_argument(
        "--long", action="store_true", help="HF: 4K and 8K prompts, 512 decode steps"
    )
    dumper.add_argument("--options", default="{}", help="nanosgl LLM options as JSON")
    dumper.add_argument("--fault", choices=["decode-rope-shift", "no-topk-renorm", *QWEN_FAULTS])
    dumper.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    dumper.add_argument("--revision", help="Hub revision for a new reference")
    args = parser.parse_args()
    try:
        if args.command == "run":
            return run(args.names, faults=args.faults)
        if args.command == "summary":
            if args.defaults:
                lines, _ = default_summary(json.loads(args.defaults.read_text()))
                print("\n".join(lines))
            else:
                print(qwen_summary(args.sglang))
            return 0
        if args.command == "table":
            return write_tables()
        if args.command == "compare":
            return compare(args.reports, args.limits)
        dump(args)
        return 0
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
