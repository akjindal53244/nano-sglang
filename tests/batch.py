"""Reproduce the BF16 batch difference using the original seven text prompts."""

import json
from statistics import median
from time import perf_counter
from unittest.mock import patch

import parity
import torch
from huggingface_hub import snapshot_download
from nanosgl import gdn, model
from nanosgl.core import SamplingParams
from nanosgl.llm import LLM
from smoke import generate_recording_logits

split = model.per_request


def packed(op, x, lengths):
    """Recreate the old path. Feed all requests to one kernel."""
    return op(x)


def projections_only(op, x, lengths):
    """Keep projections separate but normalize all residual rows together."""
    if isinstance(getattr(op, "__self__", None), model.ResidualGemmaRMSNorm):
        return op(x)
    return split(op, x, lengths)


def time_chats(llm, chats):
    """Alternate the two modes on the same four short chats without recording logits."""
    params = SamplingParams(temperature=0, max_tokens=24, ignore_eos=True)
    times = {packed: [], split: []}
    for trial in range(4):
        for mode in reversed(times) if trial % 2 else times:
            with patch.object(model, "per_request", mode), patch.object(gdn, "per_request", mode):
                torch.cuda.synchronize()
                start = perf_counter()
                llm.generate(chats, params)
                torch.cuda.synchronize()
                elapsed = perf_counter() - start
                if trial:  # One warm-up per mode.
                    times[mode].append(elapsed)
    for mode, samples in times.items():
        print(f"{mode.__name__}: {median(samples):.3f} seconds for four chats")


def compare_batch(llm, prompts):
    """Count changed logits before the first token divergence, using the same input IDs."""
    # Cover the original mismatch at token 21 even if another request hits EOS.
    params = SamplingParams(temperature=0, max_tokens=21, ignore_eos=True)
    index = 3  # First chat, "What is 2+2?"
    (alone,), reference, _ = generate_recording_logits(llm, [prompts[index]], [params])
    print("Mode | Changed logits at prefill | At first decode | First differing token")
    for mode in (packed, projections_only, split):
        with patch.object(model, "per_request", mode), patch.object(gdn, "per_request", mode):
            outputs, rows, _ = generate_recording_logits(llm, prompts, [params] * len(prompts))
        pairs = zip(alone["token_ids"], outputs[index]["token_ids"], strict=True)
        first = next((i for i, (a, b) in enumerate(pairs, 1) if a != b), None)
        changed = [
            (rows[index, i] != reference[0, i]).sum().item()
            for i in range(first or params.max_tokens)
        ]
        print(mode.__name__, changed[0], changed[1] if first != 1 else "—", first, sep=" | ")
        if mode is split and (first or any(changed)):
            raise AssertionError("Batching changed the reference path")


if __name__ == "__main__":
    ref = json.loads((parity.REPORTS / "qwen3.8-27b/hf.json").read_text())
    path = snapshot_download(ref["model"], revision=ref["model_commit"])
    with torch.inference_mode(), LLM(path, max_running_req=8, num_page_override=8192) as llm:
        time_chats(llm, ref["prompts"][3:])
        compare_batch(llm, ref["prompts"])
