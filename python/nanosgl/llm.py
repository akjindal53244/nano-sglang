"""Offline inference: submit every prompt, step the scheduler until idle, collect tokens."""

from __future__ import annotations

import torch
from nanosgl.config import Config
from nanosgl.core import SamplingParams
from nanosgl.media import MediaPrompt, PromptEncoder
from nanosgl.scheduler import Scheduler
from nanosgl.utils import resolve_model_path


class LLM:
    """A model loaded in this process: generate for a list of prompts, with no server.

    Use it as a context manager, or call shutdown(), to release the GPU memory.
    """

    def __init__(self, model_path: str, dtype: torch.dtype = torch.bfloat16, **kwargs):
        """Load the tokenizer and the engine. Other keyword arguments are Config fields."""
        model_path = resolve_model_path(model_path)
        self.encoder = PromptEncoder(model_path)
        self.tokenizer = self.encoder.tokenizer
        self.scheduler = Scheduler(Config(model_path, dtype=dtype, **kwargs), self.tokenizer)

    def chat(
        self,
        conversations: list[list[dict]],
        sampling_params: list[SamplingParams] | SamplingParams,
        **template_options,
    ) -> list[dict]:
        """Render chats with optional image and video blocks, then generate in a batch."""
        if self.scheduler is None:
            raise RuntimeError("LLM is closed")
        prepared_prompts = [
            self.encoder.encode(conversation, **template_options) for conversation in conversations
        ]
        return self._generate_batch(prepared_prompts, sampling_params)

    def generate(
        self,
        prompts: list[str | list[int] | MediaPrompt],
        sampling_params: list[SamplingParams] | SamplingParams,
    ) -> list[dict]:
        """Return one {"text", "token_ids"} dict per prompt in input order.

        A string is a raw prompt. Pass chat-template token IDs for a chat. One
        SamplingParams serves every prompt; a list gives each prompt its own.
        """
        if self.scheduler is None:
            raise RuntimeError("LLM is closed")
        # chat() already validated the processor output. Here the caller
        # can also supply a MediaPrompt built or modified by hand.
        prepared_prompts = []
        for prompt in prompts:
            if isinstance(prompt, MediaPrompt):
                prompt.validate(self.scheduler.config.hf_config)
            elif isinstance(prompt, str):
                prompt = self.tokenizer.encode(prompt)
            else:
                prompt = list(prompt)
            prepared_prompts.append(prompt)
        return self._generate_batch(prepared_prompts, sampling_params)

    def _generate_batch(self, prepared_prompts, sampling_params):
        """Submit only after every prompt has been prepared successfully."""
        if not self.scheduler.idle:  # An interrupted call left requests numbered like ours.
            raise RuntimeError("An earlier generate() did not finish; create a new LLM")
        if isinstance(sampling_params, SamplingParams):
            sampling_params = [sampling_params] * len(prepared_prompts)
        if len(sampling_params) != len(prepared_prompts) or not all(
            isinstance(params, SamplingParams) for params in sampling_params
        ):
            raise ValueError("Provide exactly one SamplingParams per prompt")
        for request_id, request_params in enumerate(sampling_params):
            self.scheduler.submit(request_id, prepared_prompts[request_id], request_params)
        # This list belongs to chat() or generate(). Only the scheduler needs
        # the expanded images now, and it can release each one after prefill.
        prepared_prompts.clear()
        # Requests can finish out of order. Each ID is the original prompt index.
        generated_ids_by_request = [[] for _ in sampling_params]
        first_error = None
        while not self.scheduler.idle:
            for output in self.scheduler.step():
                if output.error:
                    first_error = first_error or output.error
                elif output.finish_reason != "stop":  # A stopping EOS is not output.
                    generated_ids_by_request[output.uid].append(output.token_id)
        if first_error:  # Raised after the valid prompts finish, so this LLM stays usable.
            raise ValueError(first_error)
        return [
            {"text": self.tokenizer.decode(token_ids), "token_ids": token_ids}
            for token_ids in generated_ids_by_request
        ]

    def shutdown(self) -> None:
        """Release the model, the KV pool, and the CUDA graphs. A second call does nothing."""
        if self.scheduler is not None:
            self.scheduler.shutdown()
            self.scheduler = None  # Release model, KV pool, and graph buffers together.
            torch.cuda.empty_cache()

    def __enter__(self):
        """Return this LLM. Leaving the with block shuts it down."""
        return self

    def __exit__(self, *exc):
        """Shut down, whether or not the block raised."""
        self.shutdown()
