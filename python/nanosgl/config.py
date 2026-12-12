"""Every setting in one place: the checkpoint's shape, the engine's knobs, and the CLI."""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass, field, replace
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
    layer_types: tuple[str, ...] = ()
    partial_rotary_factor: float = 1.0
    attn_output_gate: bool = False
    linear_conv_kernel_dim: int = 0
    linear_num_key_heads: int = 0
    linear_num_value_heads: int = 0
    linear_key_head_dim: int = 0
    linear_value_head_dim: int = 0
    vision_config: PretrainedConfig | None = None

    @property
    def is_qwen3_5(self) -> bool:
        """Qwen3.8-27B uses the Qwen3.5 conditional generation architecture."""
        return self.architecture == "Qwen3_5ForConditionalGeneration"

    @property
    def rotary_dim(self) -> int:
        """Only this many leading coordinates of a head participate in RoPE."""
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def num_linear_layers(self) -> int:
        """Number of recurrent layers, each needing one matrix per request and value head."""
        return self.layer_types.count("linear_attention")

    @property
    def num_full_layers(self) -> int:
        """Number of layers writing keys and values for every token."""
        return self.num_layers - self.num_linear_layers

    @classmethod
    def from_hf(cls, config: PretrainedConfig) -> ModelConfig:
        """Read the decoder's shape, and reject a model this engine cannot compute."""
        architectures = getattr(config, "architectures", None) or []
        qwen = getattr(config, "model_type", None) in ("qwen3_5", "qwen3_5_text")
        if qwen != (architectures == ["Qwen3_5ForConditionalGeneration"]):
            raise ValueError("Qwen3.5 requires a Qwen3_5ForConditionalGeneration checkpoint")
        vision = getattr(config, "vision_config", None) if qwen else None
        tied = qwen and getattr(config, "tie_word_embeddings", False)
        if qwen and vision is None:
            raise ValueError("Expected a Qwen3.5 vision_config")
        if getattr(config, "text_config", None) is not None:
            config = config.text_config
        if (getattr(config, "model_type", None) == "qwen3_5_text") != qwen:
            raise ValueError("Expected a nested qwen3_5_text config")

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
            tie_word_embeddings=tied or getattr(config, "tie_word_embeddings", False),
            max_position=config.max_position_embeddings,
            rope_theta=theta,
            rope_scaling=rope or getattr(config, "rope_scaling", None),
            num_experts=getattr(config, "num_experts", 0),
            num_experts_per_tok=getattr(config, "num_experts_per_tok", 0),
            moe_intermediate_size=getattr(config, "moe_intermediate_size", 0),
            norm_topk_prob=getattr(config, "norm_topk_prob", False),
            architecture=architectures[0] if architectures else "LlamaForCausalLM",
            vision_config=vision,
            **(_qwen_fields(config, rope) if qwen else {}),
        )


def _qwen_fields(text: PretrainedConfig, rope: dict) -> dict:
    """Validate the hybrid decoder before allocating any weights or GPU state."""
    if (
        text.attention_bias
        or not getattr(text, "attn_output_gate", True)
        or getattr(text, "num_experts", 0)
        or getattr(text, "mamba_ssm_dtype", "float32") != "float32"
    ):
        raise ValueError("Expected dense, gated, bias-free Qwen with FP32 state")
    groups = (
        (text.num_attention_heads, text.num_key_value_heads),
        (text.linear_num_value_heads, text.linear_num_key_heads),
    )
    if any(min(heads, keys) < 1 or heads % keys for heads, keys in groups):
        raise ValueError("Expected integer query/KV and value/key head ratios")
    if text.linear_conv_kernel_dim != 4 or any(
        d not in (16, 32, 64, 128) for d in (text.linear_key_head_dim, text.linear_value_head_dim)
    ):
        raise ValueError("Unsupported GDN dimensions or convolution width")

    layers = getattr(text, "layer_types", None)
    interval = getattr(text, "full_attention_interval", None)
    if interval is not None:
        if interval < 1:
            raise ValueError("full_attention_interval must be positive")
        pattern = [
            "full_attention" if (i + 1) % interval == 0 else "linear_attention"
            for i in range(text.num_hidden_layers)
        ]
        if layers is not None and list(layers) != pattern:
            raise ValueError("layer_types disagrees with full_attention_interval")
        layers = pattern
    if (
        not layers
        or len(layers) != text.num_hidden_layers
        or set(layers) != {"linear_attention", "full_attention"}
    ):
        raise ValueError("Expected one layer type per layer and both kinds of attention")

    factor = rope.get("partial_rotary_factor", getattr(text, "partial_rotary_factor", None))
    if (
        rope.get("rope_type") != "default"
        or not factor
        or factor != getattr(text, "partial_rotary_factor", factor)
    ):
        raise ValueError("Expected default RoPE with a consistent partial_rotary_factor")
    width = text.head_dim * factor
    if not 0 < width <= text.head_dim or width % 2 or text.head_dim not in (64, 128, 256):
        raise ValueError("Unsupported head dimension or rotary width")
    sections = rope.get("mrope_section")
    if not rope.get("mrope_interleaved", True):
        raise ValueError("Qwen3.5 requires interleaved M-RoPE")
    if not sections or len(sections) != 3 or min(sections) <= 0 or 2 * sum(sections) != width:
        raise ValueError("M-RoPE sections must cover all rotated pairs")
    return {
        "layer_types": tuple(layers),
        "partial_rotary_factor": factor,
        "attn_output_gate": True,
        "linear_conv_kernel_dim": text.linear_conv_kernel_dim,
        "linear_num_key_heads": text.linear_num_key_heads,
        "linear_num_value_heads": text.linear_num_value_heads,
        "linear_key_head_dim": text.linear_key_head_dim,
        "linear_value_head_dim": text.linear_value_head_dim,
    }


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
    fp32_decoder: bool = False  # Expand one block at a time from BF16 storage.
    page_size: int = 1
    memory_ratio: float = 0.9  # Share of free GPU memory for weights, activations, and KV.
    max_running_req: int | None = None
    max_extend_tokens: int | None = None  # Prompt tokens per prefill batch.
    cache_type: str | None = None  # "naive" shares no prefixes.
    overlap: bool = True  # Schedule the next batch while the GPU runs this one.
    cuda_graph_bs: list[int] | None = None  # Decode batch sizes to capture; [] disables.
    max_seq_len_override: int | None = None
    num_page_override: int | None = None

    # Serving. One exception: TP and PP ranks, offline too, meet on server_port + 1.
    server_host: str = "127.0.0.1"
    server_port: int = 1919
    shell: bool = False
    served_model_name: str | None = None  # Public name before resolving a Hub snapshot.
    enable_thinking: bool | None = None
    reasoning_effort: str | None = None
    preserve_thinking: bool | None = None

    def __post_init__(self):
        """Reject values that no engine can run with."""
        if self.reasoning_effort is not None and (
            self.enable_thinking is False or self.reasoning_effort not in ("low", "medium", "xhigh")
        ):
            raise ValueError("reasoning_effort requires thinking and must be low, medium or xhigh")
        if self.page_size < 1:
            raise ValueError("page_size must be positive")
        for name in (
            "max_running_req",
            "max_extend_tokens",
            "max_seq_len_override",
            "num_page_override",
        ):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be positive")
        if not 0 < self.memory_ratio <= 1:
            raise ValueError("memory_ratio must be in (0, 1]")
        if self.cache_type not in (None, "radix", "naive"):
            raise ValueError("cache_type must be radix or naive")
        if self.dtype not in (torch.bfloat16, torch.float16):
            # FlashInfer's RoPE, norm, and attention kernels dispatch on 16-bit floats.
            raise ValueError("dtype must be bfloat16 or float16")
        if self.tp_info.size > 1 and self.pp_info.size > 1:
            raise ValueError("TP and PP are alternatives here: use --tp or --pp, not both")

    @property
    def decoder_dtype(self) -> torch.dtype:
        """Precision of the residual stream, convolution history and KV cache."""
        return torch.float32 if self.fp32_decoder else self.dtype

    def resolve_model_defaults(self) -> Config:
        """Choose capacity and cache policy once the checkpoint architecture is known."""
        model = self.model_config
        hybrid = model.is_qwen3_5
        backend, graphs = self.attention_backend, self.cuda_graph_bs
        if self.fp32_decoder and (not hybrid or graphs or backend not in ("auto", "sdpa")):
            raise ValueError("FP32 decoder requires Qwen3.5 with eager SDPA")
        if hybrid:
            if self.dtype != torch.bfloat16:
                raise ValueError("Qwen3.5 requires bfloat16 weights")
            if self.cache_type == "radix":
                raise ValueError("Reusing KV pages requires a matching recurrent state. Use naive.")
            # Eager SDPA matches the cached Transformers reference. Paged
            # decode can accumulate larger BF16 differences on long prompts.
            if backend == "auto":
                backend = "sdpa,fi" if graphs else "sdpa"
            elif backend == "fi":
                backend = "sdpa,fi"  # Keep prompt attention on the reference path.
            elif backend not in ("sdpa", "sdpa,fi"):
                raise ValueError("Qwen3.5 requires sdpa or sdpa,fi")
            if backend == "sdpa":
                if graphs:
                    raise ValueError("SDPA needs eager decode. Use sdpa,fi for CUDA graphs.")
                graphs = []
            else:
                logging.getLogger(__name__).warning(
                    "Qwen uses experimental sdpa,fi (SDPA prefill, FlashInfer decode). "
                    "Use sdpa without graphs for the reference path."
                )
            tp, kv = self.tp_info.size, model.num_kv_heads
            # KV heads can be split across ranks or replicated onto equal groups of ranks.
            if (
                self.pp_info.size > model.num_layers
                or model.num_qo_heads % tp
                or (kv % tp and tp % kv)
                or model.linear_num_key_heads % tp
                or model.linear_num_value_heads % tp
                or model.intermediate_size % tp
            ):
                raise ValueError("Incompatible parallel layout for Qwen3.5")
        elif "sdpa" in backend:
            raise ValueError("SDPA is currently supported for Qwen3.5 only")
        return replace(
            self,
            attention_backend=backend,
            cuda_graph_bs=graphs,
            cache_type=self.cache_type or ("naive" if hybrid else "radix"),
            max_running_req=self.max_running_req or (32 if hybrid else 256),
            max_extend_tokens=self.max_extend_tokens or (2048 if hybrid else 8192),
        )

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
    parser.add_argument(
        "--fp32-decoder",
        action="store_true",
        help="Slow Qwen precision check with FP32 activations",
    )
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
    parser.add_argument("--cache", dest="cache_type", choices=["radix", "naive"])
    parser.add_argument(
        "--attn",
        dest="attention_backend",
        type=validate_attn_backend,
        default="auto",
        help="auto (default), sdpa, fi, trtllm, or prefill,decode (e.g. sdpa,fi)",
    )
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        help="Shell chat template thinking mode",
    )
    parser.add_argument("--no-thinking", dest="enable_thinking", action="store_false", default=None)
    parser.add_argument(
        "--preserve-thinking",
        action=argparse.BooleanOptionalAction,
        help="Keep previous reasoning in the shell chat template",
    )
    parser.add_argument(
        "--reasoning-effort", choices=["low", "medium", "xhigh"], help="Shell reasoning effort"
    )
    options = vars(parser.parse_args(args))
    if not options["shell"] and any(
        options[key] is not None
        for key in ("enable_thinking", "reasoning_effort", "preserve_thinking")
    ):
        parser.error("Thinking flags are for --shell. For HTTP use request fields.")
    if min(options["tp"], options["pp"]) < 1:
        parser.error("--tp and --pp must be at least 1")
    options["model_path"] = os.path.expanduser(options["model_path"])
    options["dtype"] = getattr(torch, options["dtype"])
    options["tp_info"] = DistributedInfo(0, options.pop("tp"))
    options["pp_info"] = DistributedInfo(0, options.pop("pp"))
    max_graph_bs = options.pop("cuda_graph_max_bs")
    if options["shell"]:  # One conversation: one request row, and at most the size-1 graph.
        options["max_running_req"] = 1
        if max_graph_bs is not None:
            max_graph_bs = min(max_graph_bs, 1)
    if max_graph_bs is not None:
        options["cuda_graph_bs"] = cuda_graph_sizes(max_graph_bs)
    return Config(**options)
