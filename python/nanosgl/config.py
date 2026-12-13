"""Every setting in one place: the checkpoint's shape, the engine's knobs, and the CLI."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, Literal, get_args

import torch
from nanosgl.distributed import DistributedInfo
from transformers import AutoConfig, PretrainedConfig

ReasoningEffort = Literal["low", "medium", "xhigh"]
REASONING_EFFORTS = get_args(ReasoningEffort)


def validate_reasoning_effort(enable_thinking, reasoning_effort):
    """The CLI, HTTP and offline chat agree on which thinking settings can coexist."""
    if reasoning_effort is None:
        return
    if enable_thinking is False:
        raise ValueError("Cannot set reasoning_effort with thinking disabled")
    if reasoning_effort not in REASONING_EFFORTS:
        raise ValueError(f"Unknown reasoning_effort. Choose one of {REASONING_EFFORTS}")


# Without an override, the number of query heads per KV head guides the choice.
_TENSOR_CORE_OVERRIDE = os.getenv("NANOSGL_FLASHINFER_USE_TENSOR_CORES")
FLASHINFER_USE_TENSOR_CORES = (
    None if _TENSOR_CORE_OVERRIDE is None else _TENSOR_CORE_OVERRIDE.lower() in ("1", "true")
)


@dataclass(frozen=True)
class ModelConfig:
    """Checkpoint geometry and the numerical mode used by decoder layers."""

    num_layers: int
    num_qo_heads: int  # Query and output heads, before splitting across ranks.
    num_kv_heads: int  # Key and value heads shared by groups of query heads.
    head_dim: int
    hidden_size: int
    vocab_size: int
    intermediate_size: int
    rms_norm_eps: float
    max_position: int
    rope_theta: float
    rope_parameters: dict[str, Any] | None
    tie_word_embeddings: bool
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    norm_topk_prob: bool
    architecture: str
    layer_types: tuple[str, ...] = ()
    partial_rotary_factor: float = 1.0
    linear_conv_kernel_dim: int = 0
    linear_num_key_heads: int = 0
    linear_num_value_heads: int = 0
    linear_key_head_dim: int = 0
    linear_value_head_dim: int = 0
    vision_config: PretrainedConfig | None = None
    reference: bool = False
    fp32_decoder: bool = False

    @property
    def is_qwen3_5(self) -> bool:
        """Qwen3.8-27B uses the Qwen3.5 conditional generation architecture."""
        return self.architecture == "Qwen3_5ForConditionalGeneration"

    @property
    def rotary_dim(self) -> int:
        """Only this many leading coordinates of a head participate in RoPE."""
        return int(self.head_dim * self.partial_rotary_factor)

    @classmethod
    def from_hf(cls, config: PretrainedConfig) -> ModelConfig:
        """Read the decoder's shape, and reject a model this engine cannot compute."""
        architectures = getattr(config, "architectures", None) or []
        is_qwen3_5 = getattr(config, "model_type", None) in ("qwen3_5", "qwen3_5_text")
        if is_qwen3_5 != (architectures == ["Qwen3_5ForConditionalGeneration"]):
            raise ValueError("Qwen3.5 requires a Qwen3_5ForConditionalGeneration checkpoint")
        vision_config = getattr(config, "vision_config", None) if is_qwen3_5 else None
        tied_embeddings = is_qwen3_5 and getattr(config, "tie_word_embeddings", False)
        if is_qwen3_5 and vision_config is None:
            raise ValueError("Expected a Qwen3.5 vision_config")
        text_config = getattr(config, "text_config", None)
        if text_config is None:
            text_config = config
        if (getattr(text_config, "model_type", None) == "qwen3_5_text") != is_qwen3_5:
            raise ValueError("Expected a nested qwen3_5_text config")

        # All backends attend to the whole prefix. A window as long as the context
        # changes nothing, and Transformers clears one that a Qwen config turns off.
        sliding_window = getattr(text_config, "sliding_window", None)
        if sliding_window is not None and sliding_window < text_config.max_position_embeddings:
            raise ValueError(f"Sliding-window attention ({sliding_window} tokens) is not supported")
        if text_config.hidden_act != "silu":  # Dense and expert feed-forwards both compute SwiGLU.
            raise ValueError(f"Unsupported activation: {text_config.hidden_act}")

        # Transformers 5 groups the base and scaling policy under rope_parameters.
        rope_parameters = getattr(text_config, "rope_parameters", None) or {}
        if is_qwen3_5:
            # Qwen3_5TextRotaryEmbedding supplies these sections when omitted.
            rope_parameters = {"mrope_section": [11, 11, 10], **rope_parameters}
        rope_theta = rope_parameters.get("rope_theta", getattr(text_config, "rope_theta", None))
        if rope_theta is None or rope_theta <= 0:
            raise ValueError("Expected a positive RoPE base (rope_theta)")
        return cls(
            num_layers=text_config.num_hidden_layers,
            num_qo_heads=text_config.num_attention_heads,
            num_kv_heads=getattr(
                text_config, "num_key_value_heads", text_config.num_attention_heads
            ),
            head_dim=getattr(text_config, "head_dim", None)
            or text_config.hidden_size // text_config.num_attention_heads,
            hidden_size=text_config.hidden_size,
            vocab_size=text_config.vocab_size,
            intermediate_size=text_config.intermediate_size,
            rms_norm_eps=text_config.rms_norm_eps,
            tie_word_embeddings=tied_embeddings
            or getattr(text_config, "tie_word_embeddings", False),
            max_position=text_config.max_position_embeddings,
            rope_theta=rope_theta,
            rope_parameters=rope_parameters or getattr(text_config, "rope_scaling", None),
            num_experts=getattr(text_config, "num_experts", 0),
            num_experts_per_tok=getattr(text_config, "num_experts_per_tok", 0),
            moe_intermediate_size=getattr(text_config, "moe_intermediate_size", 0),
            norm_topk_prob=getattr(text_config, "norm_topk_prob", False),
            architecture=architectures[0] if architectures else "LlamaForCausalLM",
            vision_config=vision_config,
            **(_parse_qwen_decoder_fields(text_config, rope_parameters) if is_qwen3_5 else {}),
        )


def _parse_qwen_decoder_fields(text_config: PretrainedConfig, rope_parameters: dict) -> dict:
    """Validate the hybrid decoder before allocating any weights or GPU state."""
    if (
        text_config.attention_bias
        or not getattr(text_config, "attn_output_gate", True)
        or getattr(text_config, "num_experts", 0)
        or getattr(text_config, "mamba_ssm_dtype", "float32") != "float32"
    ):
        raise ValueError("Expected dense, gated, bias-free Qwen with FP32 state")
    # Full attention groups queries per KV head (24 / 4 on 27B).
    # DeltaNet groups value heads per key head (48 / 16).
    grouped_head_counts = (
        (text_config.num_attention_heads, text_config.num_key_value_heads),
        (text_config.linear_num_value_heads, text_config.linear_num_key_heads),
    )
    if any(
        min(output_heads, key_heads) < 1 or output_heads % key_heads
        for output_heads, key_heads in grouped_head_counts
    ):
        raise ValueError("Expected integer query/KV and value/key head ratios")
    if text_config.linear_conv_kernel_dim != 4 or any(
        head_dim not in (16, 32, 64, 128)
        for head_dim in (text_config.linear_key_head_dim, text_config.linear_value_head_dim)
    ):
        raise ValueError("Unsupported GDN dimensions or convolution width")

    # Transformers expands full_attention_interval when layer_types is omitted.
    layer_types = text_config.layer_types
    if (
        not layer_types
        or len(layer_types) != text_config.num_hidden_layers
        or set(layer_types) != {"linear_attention", "full_attention"}
    ):
        raise ValueError("Expected one layer type per layer and both kinds of attention")

    rotary_fraction = rope_parameters.get(
        "partial_rotary_factor", getattr(text_config, "partial_rotary_factor", None)
    )
    if (
        rope_parameters.get("rope_type") != "default"
        or not rotary_fraction
        or rotary_fraction != getattr(text_config, "partial_rotary_factor", rotary_fraction)
    ):
        raise ValueError("Expected default RoPE with a consistent partial_rotary_factor")
    rotary_dim = text_config.head_dim * rotary_fraction
    if (
        not 0 < rotary_dim <= text_config.head_dim
        or rotary_dim % 2
        or text_config.head_dim not in (64, 128, 256)
    ):
        raise ValueError("Unsupported head dimension or rotary width")
    rotary_sections = rope_parameters.get("mrope_section")
    if not rope_parameters.get("mrope_interleaved", True):
        raise ValueError("Qwen3.5 requires interleaved M-RoPE")
    if (
        not rotary_sections
        or len(rotary_sections) != 3
        or min(rotary_sections) <= 0
        or 2 * sum(rotary_sections) != rotary_dim
    ):
        raise ValueError("M-RoPE sections must cover all rotated pairs")
    return {
        "layer_types": tuple(layer_types),
        "partial_rotary_factor": rotary_fraction,
        "linear_conv_kernel_dim": text_config.linear_conv_kernel_dim,
        "linear_num_key_heads": text_config.linear_num_key_heads,
        "linear_num_value_heads": text_config.linear_num_value_heads,
        "linear_key_head_dim": text_config.linear_key_head_dim,
        "linear_value_head_dim": text_config.linear_value_head_dim,
    }


@dataclass(frozen=True)
class Config:
    """One run's settings: the checkpoint, parallelism, GPU execution, and serving.

    Frozen. The engine resolves hardware defaults into a copy: see resolve_engine_config.
    """

    model_path: str
    dtype: torch.dtype = torch.bfloat16
    tp_info: DistributedInfo = DistributedInfo(0, 1)
    pp_info: DistributedInfo = DistributedInfo(0, 1)

    # GPU execution. A page is the allocator's unit; attention may expose a
    # different page layout over the same physical K/V storage.
    attention_backend: str = "auto"
    reference: bool | None = None  # Auto uses the accurate BF16 path for Qwen3.5.
    fp32_decoder: bool = False  # Expand one block at a time from BF16 storage.
    page_size: int = 1
    memory_ratio: float = 0.9  # Share of free GPU memory for weights, activations, and KV.
    max_running_req: int | None = None
    max_extend_tokens: int | None = None  # Prompt tokens per prefill batch.
    cache_type: str | None = None  # "naive" shares no prefixes.
    offline_batching: bool = False  # LLM.generate can gather multiple SDPA histories at once.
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
    reasoning_effort: ReasoningEffort | None = None
    preserve_thinking: bool | None = None

    def __post_init__(self):
        """Reject values that no engine can run with."""
        validate_reasoning_effort(self.enable_thinking, self.reasoning_effort)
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
        model_config = self.model_config
        attention_backend, graph_batch_sizes = self.attention_backend, self.cuda_graph_bs
        reference = model_config.reference
        if reference and self.fp32_decoder:
            raise ValueError("Choose either --reference or --fp32-decoder")
        if (reference or self.fp32_decoder) and (
            not model_config.is_qwen3_5
            or graph_batch_sizes
            or attention_backend not in ("auto", "sdpa")
        ):
            raise ValueError("Reference and FP32 modes require Qwen3.5 with eager SDPA")
        if model_config.is_qwen3_5:
            if self.dtype != torch.bfloat16:
                raise ValueError("Qwen3.5 requires bfloat16 weights")
            if self.cache_type == "radix":
                raise ValueError("Reusing KV pages requires a matching recurrent state. Use naive.")
            if reference or self.fp32_decoder:
                attention_backend = "sdpa"
            elif attention_backend in ("auto", "fi"):
                attention_backend = "sdpa,fi"
            elif attention_backend not in ("sdpa", "sdpa,fi"):
                raise ValueError("Qwen3.5 requires sdpa or sdpa,fi")
            if attention_backend == "sdpa":
                if graph_batch_sizes:
                    raise ValueError("SDPA needs eager decode. Use sdpa,fi for CUDA graphs.")
                graph_batch_sizes = []
            tp_size, num_kv_heads = self.tp_info.size, model_config.num_kv_heads
            # KV heads can be split across ranks or replicated onto equal groups of ranks.
            if (
                self.pp_info.size > model_config.num_layers
                or model_config.num_qo_heads % tp_size
                or (num_kv_heads % tp_size and tp_size % num_kv_heads)
                or model_config.linear_num_key_heads % tp_size
                or model_config.linear_num_value_heads % tp_size
                or model_config.intermediate_size % tp_size
            ):
                raise ValueError("Incompatible parallel layout for Qwen3.5")
        elif "sdpa" in attention_backend:
            raise ValueError("SDPA is currently supported for Qwen3.5 only")
        return replace(
            self,
            attention_backend=attention_backend,
            reference=reference,
            cuda_graph_bs=graph_batch_sizes,
            cache_type=self.cache_type or ("naive" if model_config.is_qwen3_5 else "radix"),
            max_running_req=self.max_running_req or (32 if model_config.is_qwen3_5 else 256),
            max_extend_tokens=self.max_extend_tokens or (2048 if model_config.is_qwen3_5 else 8192),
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
        """Resolve the same numerical mode for direct model construction and Engine."""
        model = ModelConfig.from_hf(self.hf_config)
        reference = self.reference
        if reference is None:
            # Paged decode and CUDA graphs opt out of eager reference math.
            reference = (
                model.is_qwen3_5
                and not self.fp32_decoder
                and self.attention_backend in ("auto", "sdpa")
                and not self.cuda_graph_bs
            )
        return replace(model, reference=reference, fp32_decoder=self.fp32_decoder)

    @cached_property
    def max_visual_tokens_per_item(self) -> int:
        """Upper bound on merged tokens per attachment from the checkpoint pixel budgets."""
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(self.model_path)
        image_processor, video_processor = processor.image_processor, processor.video_processor
        # longest_edge is a pixel budget per image or across all video frames.
        # A merged 2 × 2 grid of
        # 16 × 16 patches gives one token per 32 × 32 area, or per pair
        # of such areas when the video processor combines two frames.
        return max(
            image_processor.size["longest_edge"]
            // (image_processor.patch_size * image_processor.merge_size) ** 2,
            video_processor.size["longest_edge"]
            // (
                video_processor.temporal_patch_size
                * (video_processor.patch_size * video_processor.merge_size) ** 2
            ),
        )

    @property
    def max_seq_len(self) -> int:
        """Longest prompt plus output, in tokens: the model's limit, or a smaller override."""
        # RoPE is indexed by position with no GPU bounds check: stay inside its table.
        model_limit = self.model_config.max_position
        return min(self.max_seq_len_override or model_limit, model_limit)


def get_cuda_graph_sizes(max_batch_size: int) -> list[int]:
    """1, 2, 4, then every multiple of 8: a batch pads to the next captured size."""
    return [
        batch_size
        for batch_size in [1, 2, 4, *range(8, max_batch_size + 1, 8)]
        if batch_size <= max_batch_size
    ]


def add_thinking_args(parser: argparse.ArgumentParser) -> None:
    """Share the same chat options between the shell and the smoke test."""

    def parse_bool(value: str) -> bool:
        if value.lower() not in ("true", "false"):
            raise argparse.ArgumentTypeError("expected true or false")
        return value.lower() == "true"

    parser.add_argument(
        "--enable-thinking",
        nargs="?",
        const=True,
        type=parse_bool,
        metavar="true|false",
        help="Enable reasoning (true by default for Qwen3.8)",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=REASONING_EFFORTS,
        help="Reasoning effort (medium by default for Qwen3.8)",
    )


def parse_args(args: list[str]) -> Config:
    """Build a Config from command-line arguments, given without the program name."""
    from nanosgl.attention import validate_attn_backend

    parser = argparse.ArgumentParser(description="Nano-SGLang inference", allow_abbrev=False)
    parser.add_argument("--model", dest="model_path", required=True)
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument(
        "--reference",
        action="store_true",
        default=None,
        help=(
            "Qwen3.5 family only (default for Qwen3.8). Use eager SDPA "
            "and full-width TP math. Offline groups batch aligned rows. Continuous requests "
            "run projections individually. Each chunk pads gate projections to the "
            "full prompt length, so their cost grows quadratically for long prompts. "
            "Use --attn sdpa,fi for experimental batched decode with different scores."
        ),
    )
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
    add_thinking_args(parser)
    parser.add_argument(
        "--preserve-thinking",
        action=argparse.BooleanOptionalAction,
        help="Keep previous reasoning in the shell chat template",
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
    max_graph_batch_size = options.pop("cuda_graph_max_bs")
    if options["shell"]:  # One conversation: one request row, and at most the size-1 graph.
        options["max_running_req"] = 1
        if max_graph_batch_size is not None:
            max_graph_batch_size = min(max_graph_batch_size, 1)
    if max_graph_batch_size is not None:
        options["cuda_graph_bs"] = get_cuda_graph_sizes(max_graph_batch_size)
    return Config(**options)
