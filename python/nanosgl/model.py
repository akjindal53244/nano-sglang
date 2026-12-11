"""The transformer: Llama-like decoders, their building blocks, and the checkpoint loader.

Read RotaryAttention -> DecoderLayer -> DecoderModel -> DecoderForCausalLM.
T is the number of new tokens across the batch; decode has one per request.
The model receives its batch and attention backend explicitly, as in a normal
PyTorch forward pass. Scheduling and KV allocation stay outside the model.

Tensor parallelism cuts every layer by width: each rank holds a shard of the heads,
the feed-forward features, and the vocabulary. Pipeline parallelism cuts the decoder
by depth: a stage holds only some layers and their KV, then hands hidden states to
the next stage.

Weights are ordinary nn.Parameter objects. A sharded or packed parameter carries a
``weight_loader(param, tensor, shard)`` that copies its part of a checkpoint tensor
into place and returns the number of elements written. The layer that knows a
layout is the one that loads it.
"""

from __future__ import annotations

import glob
import math
import os
import re
from functools import partial
from typing import TYPE_CHECKING

import safetensors
import torch
from nanosgl.config import ModelConfig
from nanosgl.core import Batch
from nanosgl.distributed import (
    DistributedInfo,
    all_gather,
    all_reduce,
    get_tp_info,
    get_world_info,
    stage_layers,
)
from nanosgl.utils import div_ceil, div_even, download_hf_weight
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

if TYPE_CHECKING:
    from nanosgl.attention import AttentionBackend


# ---------------------------------------------------------------------------
# Building blocks: RoPE and RMSNorm, on FlashInfer's fused kernels.
# ---------------------------------------------------------------------------


def silu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None):
    """x packs [gate, up] along the last dimension. Return silu(gate) * up."""
    from flashinfer import silu_and_mul

    return silu_and_mul(x, out=out)


def rope_frequencies(config: ModelConfig) -> tuple[torch.Tensor, float]:
    """Inverse frequencies [head_dim // 2] and the Q/K amplitude, as Transformers defines them."""
    dim, base = config.head_dim, config.rope_theta
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    scaling = config.rope_scaling or {"rope_type": "default"}
    match scaling.get("rope_type", scaling.get("type")):  # "type" is the older key.
        case "default":
            return inv_freq, 1.0

        case "llama3":  # Slow down only the low frequencies, with a smooth transition band.
            factor, old_context = scaling["factor"], scaling["original_max_position_embeddings"]
            low, high = scaling["low_freq_factor"], scaling["high_freq_factor"]
            wave_len = 2 * math.pi / inv_freq
            if low == high:  # No transition band, and no 0/0 where a wave fits it exactly.
                return torch.where(wave_len < old_context / high, inv_freq, inv_freq / factor), 1.0
            smooth = torch.clamp((old_context / wave_len - low) / (high - low), 0, 1)
            return ((1 - smooth) / factor + smooth) * inv_freq, 1.0

        case "yarn":  # Interpolate low frequencies, keep high ones, and scale attention.
            factor = scaling["factor"]
            old_context = scaling.get("original_max_position_embeddings") or config.max_position

            def mscale(multiplier: float = 1.0) -> float:
                """YaRN's amplitude for a scaling factor: 1 + 0.1 * multiplier * ln(factor)."""
                return 1.0 if factor <= 1 else 1.0 + 0.1 * multiplier * math.log(factor)

            amplitude = scaling.get("attention_factor")
            if amplitude is None:
                m, m_all = scaling.get("mscale"), scaling.get("mscale_all_dim")
                amplitude = mscale(m) / mscale(m_all) if m and m_all else mscale()

            def correction_dim(rotations: float) -> float:
                """The dimension whose wave turns this many times over the original context."""
                return (
                    dim * math.log(old_context / (rotations * 2 * math.pi)) / (2 * math.log(base))
                )

            low = correction_dim(scaling.get("beta_fast") or 32.0)
            high = correction_dim(scaling.get("beta_slow") or 1.0)
            if scaling.get("truncate", True):
                low, high = math.floor(low), math.ceil(high)
            low, high = max(low, 0), min(high, dim - 1)
            ramp = (torch.arange(dim // 2, dtype=torch.float32) - low) / (
                high - low if high != low else 1e-3
            )
            ramp = torch.clamp(ramp, 0, 1)
            return (inv_freq / factor) * ramp + inv_freq * (1 - ramp), amplitude

    raise ValueError(f"Unsupported rope_scaling: {scaling}")


class RotaryEmbedding:
    """Rotate Q and K in place by position, using one FP32 cos/sin table per model."""

    def __init__(self, config: ModelConfig):
        """Precompute the cosine and sine of every (position, frequency) pair."""
        assert config.head_dim in (64, 128, 256, 512), "FlashInfer RoPE head sizes"
        self.head_dim = config.head_dim
        inv_freq, amplitude = rope_frequencies(config)
        positions = torch.arange(config.max_position, dtype=torch.float)
        freqs = torch.outer(positions, inv_freq)  # [max_position, head_dim // 2]
        # Cos, then sin, for each frequency. YaRN scales Q and K through this table:
        # omitting its amplitude changes attention scores even at position zero.
        self.cos_sin_cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1) * amplitude

    def forward(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate query and key [T, heads * head_dim] in place by positions [T]; return both."""
        from flashinfer import apply_rope_with_cos_sin_cache_inplace

        apply_rope_with_cos_sin_cache_inplace(
            positions=positions,
            query=query,
            key=key,
            head_size=self.head_dim,
            cos_sin_cache=self.cos_sin_cache,
        )
        return query, key


class RMSNorm(nn.Module):
    """weight * x / sqrt(mean(x^2) + eps), over the last dimension."""

    def __init__(self, size: int, eps: float):
        """One learned scale per feature, filled from the checkpoint."""
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return a normalized copy of x."""
        from flashinfer import rmsnorm

        return rmsnorm(x, self.weight, self.eps)

    def forward_inplace(self, x: torch.Tensor) -> None:
        """Normalize x where it lies. x may be a view, such as the Q part of fused QKV."""
        from flashinfer import rmsnorm

        rmsnorm(x, self.weight, self.eps, out=x)


class ResidualRMSNorm(RMSNorm):
    """Return (normalized branch, accumulated residual).

    First call: preserve x as the residual. Later calls: the fused kernel
    updates residual += x and overwrites x with RMSNorm(residual).
    """

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        """x [T, H]: a branch output. residual: the running sum, or None before the first layer."""
        from flashinfer import fused_add_rmsnorm

        if residual is None:
            return super().forward(x), x
        fused_add_rmsnorm(x, residual, self.weight, self.eps)
        return x, residual


# ---------------------------------------------------------------------------
# Tensor-parallel layers, and the loaders that place each rank's shard.
# With one rank, every shard is the whole tensor and no collective runs.
# ---------------------------------------------------------------------------


def copy_into(
    dest: torch.Tensor,
    value: torch.Tensor,
    tp: DistributedInfo = DistributedInfo(0, 1),
    dim: int = 0,
) -> int:
    """Validate the checkpoint shape, copy this rank's slice, and return the element count."""
    # The layer sets the slice boundaries. Using the checkpoint's size could let one
    # projection overwrite part of the next, even when their total size is correct.
    expected = list(dest.shape)
    expected[dim] *= tp.size
    if value.shape != tuple(expected):
        raise ValueError(f"checkpoint shape {tuple(value.shape)} != {tuple(expected)}")
    dest.copy_(value.narrow(dim, tp.rank * dest.size(dim), dest.size(dim)))
    return dest.numel()


def load_whole(param: nn.Parameter, value: torch.Tensor, shard=None) -> int:
    """The default loader: the checkpoint tensor is the whole parameter."""
    return copy_into(param.data, value)


def load_column_shard(param: nn.Parameter, value: torch.Tensor, shard: int, local_size: int) -> int:
    """gate_up: each rank keeps rows tp.rank of gate and of up, packed [gate, up]."""
    if shard not in (0, 1):
        raise ValueError("Expected separate gate_proj and up_proj tensors")
    dest = param.data.narrow(0, shard * local_size, local_size)
    return copy_into(dest, value, get_tp_info())


def load_row_shard(param: nn.Parameter, value: torch.Tensor, shard=None) -> int:
    """o_proj and down_proj: each rank keeps its slice of the input columns."""
    return copy_into(param.data, value, get_tp_info(), dim=1)


def vocab_range(vocab_size: int) -> tuple[int, int, int]:
    """Return (rows per rank, first owned ID, exclusive end). A rank may own no IDs."""
    tp = get_tp_info()
    local_size = div_ceil(vocab_size, tp.size)
    start = min(local_size * tp.rank, vocab_size)  # A shard can be entirely padding.
    return local_size, start, min(start + local_size, vocab_size)


def load_vocab_shard(param: nn.Parameter, value: torch.Tensor, shard, vocab_size: int) -> int:
    """Embedding and LM head: each rank keeps its range of vocabulary rows, padded with zeros."""
    if len(value) != vocab_size:
        raise ValueError(f"checkpoint vocabulary {len(value)} != config {vocab_size}")
    _, start, end = vocab_range(vocab_size)
    param.data[end - start :].zero_()  # Padding rows: zero embeddings, trimmed logits.
    copy_into(param.data[: end - start], value[start:end])
    return param.numel()


class RowParallelLinear(nn.Linear):
    """Each rank multiplies its input shard; the partial outputs are summed."""

    def __init__(self, input_size: int, output_size: int):
        """A bias-free projection whose weight keeps 1/TP of the input columns."""
        super().__init__(div_even(input_size, get_tp_info().size), output_size, bias=False)
        self.weight.weight_loader = load_row_shard

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[T, input_size / TP] -> [T, output_size], summed across ranks."""
        return all_reduce(F.linear(x, self.weight))


class VocabParallelEmbedding(nn.Embedding):
    """Ranks own disjoint vocabulary rows; each zeros the IDs it does not own."""

    def __init__(self, vocab_size: int, hidden_size: int):
        """Allocate this rank's ceil(vocab / TP) rows; rows past the vocabulary are padding."""
        local_size, self.start, self.end = vocab_range(vocab_size)
        super().__init__(local_size, hidden_size)
        self.weight.weight_loader = partial(load_vocab_shard, vocab_size=vocab_size)
        self.tp_size = get_tp_info().size

    @torch.cuda.nvtx.range("Embedding")  # A named span in GPU profilers such as Nsight.
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """[T] -> [T, H]. Exactly one rank owns each ID, so the sum recovers its row."""
        if self.tp_size == 1:
            return F.embedding(input_ids, self.weight)
        owned = (input_ids >= self.start) & (input_ids < self.end)
        output = F.embedding((input_ids - self.start) * owned, self.weight)
        return all_reduce(output * owned.unsqueeze(1))


class ParallelLMHead(nn.Linear):
    """Project to a vocabulary shard, then restore batch-major vocabulary order."""

    def __init__(self, vocab_size: int, hidden_size: int):
        """A bias-free projection onto this rank's vocabulary rows."""
        self.tp_size = get_tp_info().size
        self.vocab_size = vocab_size
        super().__init__(hidden_size, vocab_range(vocab_size)[0], bias=False)
        self.weight.weight_loader = partial(load_vocab_shard, vocab_size=vocab_size)

    @torch.cuda.nvtx.range("LMHead")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Hidden states [N, H] -> logits [N, vocab], gathered from every rank."""
        logits = F.linear(x, self.weight)  # [token, H] -> [token, local_vocab]
        if self.tp_size == 1:
            return logits
        # all_gather stacks [rank, token, local_vocab]. Sampling needs
        # [token, rank, local_vocab], with any padded vocabulary rows removed.
        gathered = all_gather(logits).view(self.tp_size, *logits.shape)
        return gathered.transpose(0, 1).reshape(len(x), -1)[:, : self.vocab_size]


# ---------------------------------------------------------------------------
# The decoder.
# ---------------------------------------------------------------------------


class GatedFeedForward(nn.Module):
    """SwiGLU: down(silu(gate(x)) * up(x))."""

    def __init__(self, config: ModelConfig):
        """Pack gate and up into one projection: a single matmul feeds the fused activation."""
        super().__init__()
        local_size = div_even(config.intermediate_size, get_tp_info().size)
        # Packed [local gate, local up]: the loader shards each before placing it.
        self.gate_up_proj = nn.Linear(config.hidden_size, 2 * local_size, bias=False)
        self.gate_up_proj.weight.weight_loader = partial(load_column_shard, local_size=local_size)
        self.down_proj = RowParallelLinear(config.intermediate_size, config.hidden_size)

    @torch.cuda.nvtx.range("MLP")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[T, H] -> [T, H]."""
        return self.down_proj(silu_and_mul(self.gate_up_proj(x)))


class RotaryAttention(nn.Module):
    """Self-attention with rotary positions, over one fused QKV projection.

    The backend does the attention itself, and writes the new K and V to the cache.
    """

    def __init__(self, config: ModelConfig, layer_id: int, attention_bias: bool, qk_norm: bool):
        """Size the fused projection for this rank's heads, and attach its checkpoint loader."""
        super().__init__()
        tp_size = get_tp_info().size
        self.num_q_heads = div_even(config.num_qo_heads, tp_size)
        # TP may exceed the number of KV heads: adjacent ranks then replicate a head.
        self.num_kv_heads = div_even(config.num_kv_heads, tp_size, allow_replicate=True)
        self.head_dim, self.layer_id = config.head_dim, layer_id
        self.total_kv_heads = config.num_kv_heads
        q_size, kv_size = self.num_q_heads * self.head_dim, self.num_kv_heads * self.head_dim
        self.qkv_proj = nn.Linear(config.hidden_size, q_size + 2 * kv_size, bias=attention_bias)
        for param in self.qkv_proj.parameters():
            param.weight_loader = self._load_qkv
        self.o_proj = RowParallelLinear(config.num_qo_heads * self.head_dim, config.hidden_size)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps) if qk_norm else None

    def _load_qkv(self, param: nn.Parameter, value: torch.Tensor, shard: str) -> int:
        """Place this rank's heads of q_proj, k_proj, or v_proj in the packed [Q | K | V]."""
        tp = get_tp_info()
        q_size, kv_size = self.num_q_heads * self.head_dim, self.num_kv_heads * self.head_dim
        if shard == "q":
            return copy_into(param.data[:q_size], value, tp)
        if shard not in ("k", "v"):
            raise ValueError("Expected separate q_proj, k_proj, and v_proj tensors")
        if self.total_kv_heads < tp.size:  # Adjacent ranks replicate one KV head.
            head = tp.rank * self.total_kv_heads // tp.size
            tp = DistributedInfo(head, self.total_kv_heads)
        start = q_size + (kv_size if shard == "v" else 0)
        return copy_into(param.data.narrow(0, start, kv_size), value, tp)

    @torch.cuda.nvtx.range("Attention")
    def forward(
        self, x: torch.Tensor, batch: Batch, backend: AttentionBackend, rope: RotaryEmbedding
    ) -> torch.Tensor:
        """x [T, H] -> [T, H]: project, rotate Q and K, then attend over each request's prefix."""
        q_size, kv_size = self.num_q_heads * self.head_dim, self.num_kv_heads * self.head_dim
        # [T, H] -> [T, Q + K + V] -> strided views of [T, Q], [T, K], [T, V].
        # K and V may be smaller than Q: that is grouped-query attention. Q/K norm is per head.
        q, k, v = self.qkv_proj(x).split([q_size, kv_size, kv_size], dim=-1)
        if self.q_norm is not None:
            self.q_norm.forward_inplace(q.view(-1, self.num_q_heads, self.head_dim))
            self.k_norm.forward_inplace(k.view(-1, self.num_kv_heads, self.head_dim))
        q, k = rope.forward(batch.positions, q, k)
        q = q.view(-1, self.num_q_heads, self.head_dim)  # [T, q_heads, head_dim]
        # The backend writes K/V at batch.out_loc, then attends over each prefix.
        output = backend.forward(q, k, v, self.layer_id, batch)  # [T, q_heads, head_dim]
        return self.o_proj(output.view(-1, q_size))  # [T, H]


class DecoderLayer(nn.Module):
    """A pre-norm block: x + attention(norm(x)), then x + feed_forward(norm(x))."""

    def __init__(
        self,
        config: ModelConfig,
        layer_id: int,
        *,  # What differs between model families: see _ARCHITECTURES.
        attention_bias: bool = False,
        qk_norm: bool = False,
        use_moe: bool = False,
    ):
        """Build attention, a dense or a routed feed-forward, and the two fused norms."""
        super().__init__()
        self.self_attn = RotaryAttention(config, layer_id, attention_bias, qk_norm)
        if use_moe:  # Routed experts replace the feed-forward; moe.py is a side trip.
            from nanosgl.moe import MoEFeedForward

            self.mlp = MoEFeedForward(config)
        else:
            self.mlp = GatedFeedForward(config)
        self.input_layernorm = ResidualRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = ResidualRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.layer_id = layer_id

    def forward(self, x, residual, batch, backend, rope):
        """Return (feed-forward output, residual): the next norm adds them, in one kernel."""
        with torch.cuda.nvtx.range(f"Layer_{self.layer_id}"):
            # The residual travels separately so addition + the next RMSNorm
            # share one kernel. ResidualRMSNorm documents the in-place updates.
            x, residual = self.input_layernorm(x, residual)
            x = self.self_attn(x, batch, backend, rope)
            x, residual = self.post_attention_layernorm(x, residual)
            return self.mlp(x), residual


class DecoderModel(nn.Module):
    """The part of the decoder stack that one pipeline stage holds.

    The first stage embeds the tokens and the last applies the final norm. Between
    stages, hidden states travel over NCCL. A single stage holds everything.
    """

    def __init__(self, config: ModelConfig, pp: DistributedInfo, **options):
        """Build only what this stage owns. ``options`` are DecoderLayer's family switches."""
        super().__init__()
        self.pp = pp
        first, last = pp.rank == 0, pp.rank == pp.size - 1
        num_local_layers = len(stage_layers(config.num_layers, pp))
        self.embed_tokens = (
            VocabParallelEmbedding(config.vocab_size, config.hidden_size) if first else None
        )
        # Local indices: each stage's KV pool holds only these layers.
        self.layers = nn.ModuleList(
            [DecoderLayer(config, i, **options) for i in range(num_local_layers)]
        )
        self.norm = ResidualRMSNorm(config.hidden_size, config.rms_norm_eps) if last else None

    def forward(self, batch: Batch, backend: AttentionBackend, rope: RotaryEmbedding):
        """Final hidden states [T, H] on the last stage; None after sending them onward."""
        rank, last = self.pp.rank, self.pp.size - 1
        if rank == 0:
            x, residual = self.embed_tokens(batch.input_ids), None
        else:
            # Every rank runs the same scheduler, so T needs no shape exchange.
            weight = self.layers[0].input_layernorm.weight
            x = weight.new_empty(len(batch.positions), len(weight))  # [T, H]
            residual = weight.new_empty(len(batch.positions), len(weight))  # [T, H]
            torch.distributed.recv(x, rank - 1)
            torch.distributed.recv(residual, rank - 1)
        for layer in self.layers:
            x, residual = layer(x, residual, batch, backend, rope)
        if rank < last:
            torch.distributed.send(x, rank + 1)
            torch.distributed.send(residual, rank + 1)
            return None
        return self.norm(x, residual)[0]


class DecoderForCausalLM(nn.Module):
    """The decoder and its vocabulary head: a batch in, next-token logits out."""

    def __init__(self, config: ModelConfig, *, pp: DistributedInfo, **options):
        """Build the stage's decoder, the head on the last stage, and the shared RoPE table."""
        super().__init__()
        self.model = DecoderModel(config, pp, **options)
        is_last = pp.rank == pp.size - 1
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size) if is_last else None
        embedding = self.model.embed_tokens
        if config.tie_word_embeddings and self.lm_head is not None and embedding is not None:
            self.lm_head.weight = embedding.weight  # One parameter, loaded once.
        # Built inside the model's torch.device context and shared by every layer.
        self.rope = RotaryEmbedding(config)

    def forward(self, batch: Batch, backend: AttentionBackend) -> torch.Tensor | None:
        """Logits [requests, vocab] for the next token; None on all but the last pipeline stage."""
        x = self.model(batch, backend, self.rope)
        if x is None:  # A later pipeline stage produces the logits.
            return None
        if batch.is_prefill:
            # Prefill produces T hidden states, but only the last token of each
            # request needs a vocabulary projection. Intermediate chunks discard it.
            x = x[batch.last_token_indices]
        return self.lm_head(x)


# All supported families share the same pre-norm decoder. Keep the actual
# differences visible here instead of scattering identical model classes.
_ARCHITECTURES = {
    "LlamaForCausalLM": {},
    "Qwen2ForCausalLM": {"attention_bias": True},
    "Qwen3ForCausalLM": {"qk_norm": True},
    "Qwen3MoeForCausalLM": {"qk_norm": True, "use_moe": True},
    "MistralForCausalLM": {},
    "Mistral3ForConditionalGeneration": {},  # text decoder only
}


def create_model(
    model_config: ModelConfig, pp_info: DistributedInfo = DistributedInfo(0, 1)
) -> DecoderForCausalLM:
    """An unloaded decoder for the checkpoint's architecture: eval mode, no gradients."""
    architecture = model_config.architecture
    if architecture not in _ARCHITECTURES:
        raise ValueError(f"Unsupported model architecture: {architecture}")
    options = _ARCHITECTURES[architecture]
    model = DecoderForCausalLM(model_config, pp=pp_info, **options)
    return model.eval().requires_grad_(False)


# ---------------------------------------------------------------------------
# Checkpoint loading. Keys follow Transformers; this decoder packs some of them.
# ---------------------------------------------------------------------------

# Checkpoint projections that this decoder packs into one parameter.
_PACKED = {
    "q_proj": ("qkv_proj", "q"),
    "k_proj": ("qkv_proj", "k"),
    "v_proj": ("qkv_proj", "v"),
    "gate_proj": ("gate_up_proj", 0),
    "up_proj": ("gate_up_proj", 1),
}
_EXPERT_PATTERN = re.compile(
    r"^(?P<prefix>.+\.experts)\.(?P<idx>\d+)\.(?P<proj>gate|up|down)_proj\.weight$"
)
_LAYER_PATTERN = re.compile(r"^model\.layers\.(?P<idx>\d+)\.(?P<name>.+)$")


def _stage_key(key: str, config: ModelConfig, pp: DistributedInfo) -> str | None:
    """Map a checkpoint key to this pipeline stage, or None if this stage skips it."""
    if (match := _LAYER_PATTERN.match(key)) is not None:
        layers = stage_layers(config.num_layers, pp)
        index = int(match.group("idx"))
        return (
            f"model.layers.{index - layers.start}.{match.group('name')}"
            if index in layers
            else None
        )
    first, last = pp.rank == 0, pp.rank == pp.size - 1
    tied = config.tie_word_embeddings
    if "embed_tokens" in key:
        if first:  # With one stage, a tied head shares this very parameter.
            return key
        return "lm_head.weight" if last and tied else None
    if key.startswith("lm_head") and tied:
        return None  # Tied: the head was loaded from embed_tokens.
    return key if last else None  # The final norm and lm_head.


def _packed_target(key: str) -> tuple[str, object]:
    """Checkpoint key -> (parameter name, shard passed to its weight_loader)."""
    if (match := _EXPERT_PATTERN.match(key)) is not None:
        expert, proj = int(match.group("idx")), match.group("proj")
        if proj == "down":
            return f"{match.group('prefix')}.down_proj", (expert, None)
        return f"{match.group('prefix')}.gate_up_proj", (expert, 0 if proj == "gate" else 1)
    for part, (packed, shard) in _PACKED.items():
        if f".{part}." in key:
            return key.replace(f".{part}.", f".{packed}."), shard
    return key, None


def load_weights(model: nn.Module, model_path: str, config: ModelConfig, pp: DistributedInfo):
    """Copy each checkpoint tensor's shard into its parameter, then check none was missed."""
    model_folder = download_hf_weight(model_path)
    files = glob.glob(f"{model_folder}/*.safetensors")
    # Mistral's consolidated.safetensors repeats the weights under other names.
    files = [f for f in files if not os.path.basename(f).startswith("consolidated")]
    params = dict(model.named_parameters())
    written, seen = dict.fromkeys(params, 0), set()
    device = str(next(model.parameters()).device)
    for file in tqdm(files, desc="Loading weights", disable=not get_world_info().is_primary()):
        with safetensors.safe_open(file, framework="pt", device=device) as f:
            for name in f.keys():
                # Multimodal checkpoints: keep the language model, skip vision weights.
                if name.startswith(("vision_tower.", "multi_modal_projector.")):
                    continue
                key = _stage_key(name.removeprefix("language_model."), config, pp)
                if key is None:
                    continue
                target, shard = _packed_target(key)
                if target not in params:
                    raise KeyError(f"Checkpoint tensor {name} has no parameter {target}")
                # A repeated slice could stand in for a missing one of equal size.
                if (target, shard) in seen:
                    raise ValueError(f"Checkpoint tensor {name} is loaded twice")
                seen.add((target, shard))
                loader = getattr(params[target], "weight_loader", load_whole)
                try:
                    written[target] += loader(params[target], f.get_tensor(name), shard)
                except ValueError as error:
                    raise ValueError(f"{name}: {error}") from error
    missing = [name for name, param in params.items() if written[name] != param.numel()]
    if missing:
        raise ValueError(f"Checkpoint did not fill {len(missing)} parameters, e.g. {missing[:3]}")
