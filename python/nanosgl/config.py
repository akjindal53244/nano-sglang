"""Every setting in one place: the checkpoint's shape, the engine's knobs, and the CLI."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import torch
from nanosgl.distributed import DistributedInfo
from transformers import AutoConfig, PretrainedConfig

# attention.py: force FlashInfer decode tensor cores on/off; unset decides by GQA ratio.
_TENSOR_CORES = os.getenv("NANOSGL_FLASHINFER_USE_TENSOR_CORES")
FLASHINFER_USE_TENSOR_CORES = (
    None if _TENSOR_CORES is None else _TENSOR_CORES.lower() in ("1", "true")
)


@dataclass(frozen=True)
class ModelConfig:
    """The numbers a decoder is built from, read from a Transformers config."""

    num_layers: int
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    vocab_size: int
    intermediate_size: int
    rms_norm_eps: float
    max_position: int
    rope_theta: float
    rope_scaling: dict[str, Any] | None
    tie_word_embeddings: bool
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    norm_topk_prob: bool
    architecture: str

    @classmethod
    def from_hf(cls, config: PretrainedConfig) -> ModelConfig:
        """Read the decoder's shape, and reject a model this engine cannot compute."""
        architectures = getattr(config, "architectures", None) or ["LlamaForCausalLM"]
        if getattr(config, "text_config", None) is not None:
            config = config.text_config  # A multimodal checkpoint: serve its text decoder.

        # Both kernels attend to the whole prefix. A window as long as the context
        # changes nothing, and Transformers clears one that a Qwen config turns off.
        window = getattr(config, "sliding_window", None)
        if window is not None and window < config.max_position_embeddings:
            raise ValueError(f"Sliding-window attention ({window} tokens) is not supported")
        if config.hidden_act != "silu":  # Dense and expert feed-forwards both compute SwiGLU.
            raise ValueError(f"Unsupported activation: {config.hidden_act}")

        # Transformers 5 groups the base and scaling policy under rope_parameters.
        rope = getattr(config, "rope_parameters", None) or {}
        theta = rope.get("rope_theta", getattr(config, "rope_theta", None))
        if theta is None or theta <= 0:
            raise ValueError("Expected a positive RoPE base (rope_theta)")
        return cls(
            num_layers=config.num_hidden_layers,
            num_qo_heads=config.num_attention_heads,
            num_kv_heads=getattr(config, "num_key_value_heads", config.num_attention_heads),
            head_dim=getattr(config, "head_dim", None)
            or config.hidden_size // config.num_attention_heads,
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
            intermediate_size=config.intermediate_size,
            rms_norm_eps=config.rms_norm_eps,
            tie_word_embeddings=getattr(config, "tie_word_embeddings", False),
            max_position=config.max_position_embeddings,
            rope_theta=theta,
            rope_scaling=rope or getattr(config, "rope_scaling", None),
            num_experts=getattr(config, "num_experts", 0),
            num_experts_per_tok=getattr(config, "num_experts_per_tok", 0),
            moe_intermediate_size=getattr(config, "moe_intermediate_size", 0),
            norm_topk_prob=getattr(config, "norm_topk_prob", False),
            architecture=architectures[0],
        )


@dataclass(frozen=True)
class Config:
    """One run's settings: the checkpoint, parallelism, GPU execution, and serving.

    Frozen. The engine resolves hardware defaults into a copy: see resolve_engine_config.
    """

    model_path: str
    dtype: torch.dtype = torch.bfloat16
    tp_info: DistributedInfo = field(default_factory=lambda: DistributedInfo(0, 1))
    pp_info: DistributedInfo = field(default_factory=lambda: DistributedInfo(0, 1))

    # GPU execution. A page is the allocator's unit; attention may expose a
    # different page layout over the same physical K/V storage.
    attention_backend: str = "auto"
    page_size: int = 1
    memory_ratio: float = 0.9  # Share of free GPU memory for weights, activations, and KV.
    max_running_req: int = 256
    max_extend_tokens: int = 8192  # Prompt tokens per prefill batch.
    cache_type: str = "radix"  # "naive" shares no prefixes.
    overlap: bool = True  # Schedule the next batch while the GPU runs this one.
    cuda_graph_bs: list[int] | None = None  # Decode batch sizes to capture; [] disables.
    max_seq_len_override: int | None = None
    num_page_override: int | None = None

    # Serving. One exception: TP and PP ranks, offline too, meet on server_port + 1.
    server_host: str = "127.0.0.1"
    server_port: int = 1919
    shell: bool = False

    def __post_init__(self):
        """Reject values that no engine can run with."""
        for name in ("page_size", "max_running_req", "max_extend_tokens"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        for name in ("max_seq_len_override", "num_page_override"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be positive")
        if not 0 < self.memory_ratio <= 1:
            raise ValueError("memory_ratio must be in (0, 1]")
        if self.cache_type not in ("radix", "naive"):
            raise ValueError("cache_type must be radix or naive")
        if self.dtype not in (torch.bfloat16, torch.float16):
            # FlashInfer's RoPE, norm, and attention kernels dispatch on 16-bit floats.
            raise ValueError("dtype must be bfloat16 or float16")
        if self.tp_info.size > 1 and self.pp_info.size > 1:
            raise ValueError("TP and PP are alternatives here: use --tp or --pp, not both")

    @property
    def world(self) -> DistributedInfo:
        """Every rank in this job. TP and PP are alternatives, so one of them is trivial."""
        return self.pp_info if self.pp_info.size > 1 else self.tp_info

    @cached_property
    def hf_config(self) -> PretrainedConfig:
        """The checkpoint's Transformers config, read once from disk or the Hub."""
        return AutoConfig.from_pretrained(self.model_path)

    @cached_property
    def model_config(self) -> ModelConfig:
        """The decoder's shape, derived once from hf_config."""
        return ModelConfig.from_hf(self.hf_config)

    @property
    def max_seq_len(self) -> int:
        """Longest prompt plus output, in tokens: the model's limit, or a smaller override."""
        # RoPE is indexed by position with no GPU bounds check: stay inside its table.
        limit = self.model_config.max_position
        return min(self.max_seq_len_override or limit, limit)

    @property
    def distributed_addr(self) -> str:
        """Where the ranks of a TP or PP job meet: the port after the server's."""
        return f"tcp://127.0.0.1:{self.server_port + 1}"


def cuda_graph_sizes(max_bs: int) -> list[int]:
    """1, 2, 4, then every multiple of 8: a batch pads to the next captured size."""
    return [bs for bs in [1, 2, 4, *range(8, max_bs + 1, 8)] if bs <= max_bs]


def parse_args(args: list[str]) -> Config:
    """Build a Config from command-line arguments, given without the program name."""
    from nanosgl.attention import validate_attn_backend

    parser = argparse.ArgumentParser(description="Nano-SGLang inference", allow_abbrev=False)
    parser.add_argument("--model", dest="model_path", required=True)
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--tp", type=int, default=1, help="Tensor-parallel ranks")
    parser.add_argument("--pp", type=int, default=1, help="Pipeline-parallel stages")
    parser.add_argument("--host", dest="server_host", default=Config.server_host)
    parser.add_argument("--port", dest="server_port", type=int, default=Config.server_port)
    parser.add_argument("--shell", action="store_true", help="Chat in the terminal instead")
    parser.add_argument(
        "--max-running-requests", dest="max_running_req", type=int, default=Config.max_running_req
    )
    parser.add_argument(
        "--max-prefill-length",
        dest="max_extend_tokens",
        type=int,
        default=Config.max_extend_tokens,
        help="Tokens per prefill batch",
    )
    parser.add_argument("--max-seq-len-override", type=int, help="Cap prompt + generated tokens")
    parser.add_argument(
        "--num-pages",
        dest="num_page_override",
        type=int,
        help="Use a fixed-size KV pool instead of a memory ratio",
    )
    parser.add_argument("--page-size", type=int, default=Config.page_size)
    parser.add_argument("--memory-ratio", type=float, default=Config.memory_ratio)
    parser.add_argument(
        "--cuda-graph-max-bs", type=int, help="Largest captured decode batch; 0 disables graphs"
    )
    parser.add_argument(
        "--disable-overlap",
        dest="overlap",
        action="store_false",
        default=Config.overlap,
        help="Process each result before the next forward",
    )
    parser.add_argument("--cache", dest="cache_type", choices=["radix", "naive"], default="radix")
    parser.add_argument(
        "--attn",
        dest="attention_backend",
        type=validate_attn_backend,
        default="auto",
        help="auto (default), fi, trtllm, or prefill,decode (e.g. fi,trtllm)",
    )
    options = vars(parser.parse_args(args))
    if min(options["tp"], options["pp"]) < 1:
        parser.error("--tp and --pp must be at least 1")
    options["model_path"] = os.path.expanduser(options["model_path"])
    options["dtype"] = getattr(torch, options["dtype"])
    options["tp_info"] = DistributedInfo(0, options.pop("tp"))
    options["pp_info"] = DistributedInfo(0, options.pop("pp"))
    max_graph_bs = options.pop("cuda_graph_max_bs")
    if options["shell"]:  # One conversation: one request row, and at most the size-1 graph.
        options["max_running_req"] = 1
        max_graph_bs = 1 if max_graph_bs is None else min(max_graph_bs, 1)
    if max_graph_bs is not None:
        options["cuda_graph_bs"] = cuda_graph_sizes(max_graph_bs)
    return Config(**options)
