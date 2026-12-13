"""Small helpers for shapes, model downloads, logging, and memory."""

from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import contextmanager

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import (
    AutoTokenizer,
    GenerationConfig,
    PretrainedConfig,
    PreTrainedTokenizerBase,
)


def load_tokenizer(model_path: str) -> PreTrainedTokenizerBase:
    """The checkpoint's tokenizer, with its chat template found and its decode() left exact."""
    # Llama 3 tokenizers ask decode() to delete spaces before punctuation. Text would
    # then differ from its tokens, and text streamed in pieces would lose letters.
    tokenizer = AutoTokenizer.from_pretrained(model_path, clean_up_tokenization_spaces=False)
    # Some Mistral models store chat_template in a separate JSON file
    if not getattr(tokenizer, "chat_template", None):
        try:
            template_path = (
                os.path.join(model_path, "chat_template.json")
                if os.path.isdir(model_path)
                else hf_hub_download(repo_id=model_path, filename="chat_template.json")
            )
            with open(template_path, "r", encoding="utf-8") as template_file:
                tokenizer.chat_template = json.load(template_file)["chat_template"]
        except OSError:
            pass
    return tokenizer


def load_eos_token_ids(model_path: str, hf_config: PretrainedConfig) -> set[int]:
    """Stop tokens from both configs: generation_config.json often lists more."""
    # A multimodal checkpoint may name its stop token only in the text decoder's config.
    text_config = getattr(hf_config, "text_config", None) or hf_config
    stop_token_sources = [
        getattr(config, "eos_token_id", None) for config in (hf_config, text_config)
    ]
    try:
        stop_token_sources.append(GenerationConfig.from_pretrained(model_path).eos_token_id)
    except OSError:  # The file is optional.
        pass
    stop_token_ids = {
        token_id
        for source in stop_token_sources
        for token_id in (source if isinstance(source, list) else [source])
        if token_id is not None
    }
    vocab_size = getattr(text_config, "vocab_size", None)
    if any(
        type(token_id) is not int
        or token_id < 0
        or (vocab_size is not None and token_id >= vocab_size)
        for token_id in stop_token_ids
    ):
        raise ValueError("Stop token outside the checkpoint vocabulary")
    return stop_token_ids


def resolve_model_path(model_path: str) -> str:
    """Resolve model, index, config and tokenizer to one local snapshot."""
    if os.path.isdir(model_path):
        return model_path
    # Mistral repos add consolidated.safetensors: the same weights, other names.
    return snapshot_download(
        model_path,
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.model", "*.txt", "*.tiktoken"],
        ignore_patterns=["consolidated*"],
    )


def div_even(a: int, b: int, allow_replicate: bool = False) -> int:
    """Split a items evenly across b ranks and return the local count.

    With replication, four KV heads can serve eight ranks. Each rank keeps
    one head and each head appears on two ranks.
    """
    if allow_replicate and b > a:
        assert b % a == 0, f"{b = } must be divisible by {a = } for KV head replication"
        return 1
    assert a % b == 0, f"{a = } must be divisible by {b = }"
    return a // b


def div_ceil(a: int, b: int) -> int:
    """Divide a by b, rounding up."""
    return (a + b - 1) // b


def align_ceil(a: int, b: int) -> int:
    """Round a up to a multiple of b, leaving aligned values unchanged."""
    return div_ceil(a, b) * b


def align_down(a: int, b: int) -> int:
    """Round a down to a multiple of b, leaving aligned values unchanged."""
    return (a // b) * b


@contextmanager
def use_default_dtype(dtype: torch.dtype):
    """Create new floating-point tensors, such as model parameters, in this dtype."""
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous_dtype)


def init_logger(name: str):
    """Plain logging; suppress routine duplicate messages from non-primary ranks."""
    logger = logging.getLogger(name)
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    logger.propagate = False
    if logger.handlers:
        return logger

    def filter_by_rank(record):
        """Tag each record with its rank. Below WARNING, only rank 0 logs."""
        from nanosgl.distributed import get_world_info

        world = get_world_info()
        record.rank = f" rank={world.rank}" if world.size > 1 else ""
        return world.rank == 0 or record.levelno >= logging.WARNING

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.addFilter(filter_by_rank)
    stream_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s [%(name)s%(rank)s] %(message)s", datefmt="%H:%M:%S"
        )
    )
    logger.addHandler(stream_handler)
    return logger


def format_memory(size: int) -> str:
    """A byte count as text, e.g. "1.50 GiB"."""
    return f"{size / (1024**3):.2f} GiB"
