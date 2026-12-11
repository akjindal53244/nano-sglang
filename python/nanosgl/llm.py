"""Offline inference: submit every prompt, step the scheduler until idle, collect tokens."""

from __future__ import annotations

import torch
from nanosgl.config import Config
from nanosgl.core import SamplingParams
from nanosgl.scheduler import Scheduler
from nanosgl.utils import load_tokenizer


class LLM:
    def __init__(self, model_path: str, dtype: torch.dtype = torch.bfloat16, **kwargs):
        self.tokenizer = load_tokenizer(model_path)
        self.scheduler = Scheduler(Config(model_path, dtype=dtype, **kwargs))

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: list[SamplingParams] | SamplingParams,
    ) -> list[dict]:
        """A string is a raw prompt. Pass chat-template token IDs for a chat."""
        if self.scheduler is None:
            raise RuntimeError("LLM is closed")
        if not self.scheduler.idle:  # An interrupted call left requests numbered like ours.
            raise RuntimeError("An earlier generate() did not finish; create a new LLM")
        if isinstance(sampling_params, SamplingParams):
            sampling_params = [sampling_params] * len(prompts)
        if len(sampling_params) != len(prompts):
            raise ValueError("Provide exactly one SamplingParams per prompt")
        # Tokenize every prompt first: one that fails must not leave the others queued.
        prompts = [self.tokenizer.encode(p) if isinstance(p, str) else list(p) for p in prompts]
        for uid, (ids, params) in enumerate(zip(prompts, sampling_params)):
            self.scheduler.submit(uid, ids, params)
        outputs, errors = [[] for _ in prompts], []
        while not self.scheduler.idle:
            for output in self.scheduler.step():
                if output.error:
                    errors.append(output.error)
                elif output.finish_reason != "stop":  # A stopping EOS is not output.
                    outputs[output.uid].append(output.token_id)
        if errors:  # Raised after the valid prompts finish, so this LLM stays usable.
            raise ValueError(errors[0])
        return [{"text": self.tokenizer.decode(ids), "token_ids": ids} for ids in outputs]

    def shutdown(self) -> None:
        if self.scheduler is not None:
            self.scheduler.shutdown()
            self.scheduler = None  # Release model, KV pool, and graph buffers together.
            torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.shutdown()
