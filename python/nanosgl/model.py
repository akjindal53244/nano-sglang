"""Dense and hybrid decoders, their building blocks, and the checkpoint loader.

Start at DecoderForCausalLM.forward, then follow DecoderLayer into GatedDeltaNet or RotaryAttention.
T counts new token rows across the batch. Each decode request contributes one.
H is the decoder hidden size. Each attention head has its own width D.
The model receives its batch and attention backend explicitly, as in a normal
PyTorch forward pass. Scheduling and KV allocation stay outside the model.

Tensor parallelism cuts every layer by width: each rank holds a shard of the heads,
the feed-forward features, and the vocabulary. Pipeline parallelism cuts the decoder
by depth: a stage holds only some layers and their KV, then hands hidden states to
the next stage.

Weights are ordinary nn.Parameter objects. A sharded or packed parameter carries a
``weight_loader(parameter, tensor, projection)`` that copies its part of a checkpoint tensor
into place and returns the number of elements written. The layer that knows a
layout is the one that loads it.
"""

from __future__ import annotations

import json
import math
import re
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import safetensors
import torch
from nanosgl.config import ModelConfig
from nanosgl.core import Batch
from nanosgl.distributed import (
    DistributedInfo,
    all_reduce,
    gather_features,
    get_stage_layers,
    get_tp_info,
    get_world_info,
)
from nanosgl.utils import div_ceil, div_even, resolve_model_path
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

if TYPE_CHECKING:
    from nanosgl.attention import AttentionBackend


# ---------------------------------------------------------------------------
# Building blocks: Qwen3.5 uses PyTorch for RoPE and RMSNorm, other decoders use FlashInfer.
# ---------------------------------------------------------------------------


def compute_rope_frequencies(config: ModelConfig) -> tuple[torch.Tensor, float]:
    """Return one frequency per rotated pair, plus the Q/K amplitude."""
    dim, base = config.rotary_dim, config.rope_theta
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    scaling = config.rope_parameters or {"rope_type": "default"}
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

    raise ValueError(f"Unsupported rope_parameters: {scaling}")


class RotaryEmbedding:
    """Rotate Q and K in place by position, using one FP32 cos/sin table per model."""

    def __init__(self, config: ModelConfig, max_seq_len: int | None = None):
        """Cache only the positions the engine serves and the coordinates it rotates."""
        assert config.head_dim in (64, 128, 256, 512), "FlashInfer RoPE head sizes"
        self.head_dim = config.head_dim
        self.mrope_sections = config.rope_parameters["mrope_section"] if config.is_qwen3_5 else None
        inv_freq, amplitude = compute_rope_frequencies(config)
        positions = torch.arange(max_seq_len or config.max_position, dtype=torch.float)
        # Each position multiplies every frequency, one per pair of rotated features.
        angles = torch.outer(positions, inv_freq)  # [max_seq_len, rotary_dim // 2]
        # Cos, then sin, for each frequency. YaRN scales Q and K through this table:
        # omitting its amplitude changes attention scores even at position zero.
        self.cos_sin_cache = torch.cat((angles.cos(), angles.sin()), dim=-1) * amplitude

    def rotate(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate by text positions [T] or time, height and width positions [3, T]."""
        if self.mrope_sections is not None:
            # Looking up all three axes gives [3, T, rotary_dim]. A text-only
            # lookup gives [T, rotary_dim] because its three positions coincide.
            table = self.cos_sin_cache[positions]
            if positions.ndim == 2:
                # Each axis has shape [T, 2, rotary_dim / 2]. Interleave time,
                # height and width in the same columns of both cos and sin.
                time_table, height_table, width_table = table.view(3, len(query), 2, -1).unbind()
                for axis, source in enumerate((height_table, width_table), start=1):
                    # Interleave T,H,W. For [11,11,10], height uses 1,4,…,31 and width
                    # uses 2,5,…,29. All other frequency pairs keep the time axis.
                    columns = slice(axis, 3 * self.mrope_sections[axis], 3)
                    time_table[..., columns] = source[..., columns]
                table = time_table.flatten(1)  # [T, rotary_dim]
            # HF rounds both trigonometric factors and each product to the model dtype.
            cos, sin = table.to(query.dtype).chunk(2, dim=-1)  # each [T, rotary_dim / 2]
            rotary_dim = cos.size(-1) * 2
            for tensor in (query, key):
                # Pair corresponding features across the two halves of each head's
                # rotary region. cos[:, None] broadcasts the same angles to all heads.
                rotary_part = tensor.view(len(query), -1, self.head_dim)[..., :rotary_dim]
                a, b = rotary_part.chunk(2, -1)  # Each [T, heads, rotary_dim / 2].
                rotary_part.copy_(
                    torch.cat(
                        [a * cos[:, None] - b * sin[:, None], b * cos[:, None] + a * sin[:, None]],
                        -1,
                    )
                )
            return query, key

        from flashinfer import apply_rope_with_cos_sin_cache_inplace

        apply_rope_with_cos_sin_cache_inplace(
            positions=positions,
            query=query,
            key=key,
            head_size=self.head_dim,
            cos_sin_cache=self.cos_sin_cache,
            is_neox=True,
        )
        return query, key


def apply_per_request(operation, x, request_lengths):
    """Preserve the single-request reduction order on the BF16 reference path.

    Even independent rows can round differently when a larger matrix changes
    PyTorch's kernel. Split only the affected math. Request slots, attention
    metadata and the recurrent update still belong to one scheduler batch.
    """
    if request_lengths is None:
        return operation(x)
    # Split the packed token axis, then restore the original request order.
    return torch.cat([operation(rows) for rows in x.split(request_lengths)])


class GemmaRMSNorm(nn.RMSNorm):
    """Qwen3.5 stores the offset from unit scale. Add one in FP32 at runtime."""

    def __init__(self, size: int, eps: float, *, total_heads: int | None = None):
        """Allocate the raw checkpoint scale, leaving the offset implicit."""
        super().__init__(size, eps)
        self.total_heads = total_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize the last axis of [T, H] or [T, heads, D], retaining the input dtype."""
        values = x.float()
        squares = values.square()
        # Each Q/K head has its own mean, but PyTorch chooses how to sum it
        # from the whole tensor shape. Restore the head count for that sum
        # alone so a shard of 12 heads rounds like the original 24.
        if self.total_heads and x.size(1) < self.total_heads:
            local_heads = x.size(1)
            # [T, local, D] -> [T, total, D] -> mean -> keep [T, local, 1].
            squares = F.pad(squares, (0, 0, 0, self.total_heads - local_heads))
            mean_square = squares.mean(-1, keepdim=True)[:, :local_heads]
        else:
            mean_square = squares.mean(-1, keepdim=True)
        # Keeping the reduced axis at size 1 broadcasts each RMS over its own features.
        normalized = values * torch.rsqrt(mean_square + self.eps)
        return (normalized * (1.0 + self.weight.float())).to(x.dtype)


def add_and_normalize(
    norm: nn.RMSNorm, x: torch.Tensor, residual: torch.Tensor | None, request_lengths=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the normalized input and the running sum, both [T, hidden]."""
    if isinstance(norm, GemmaRMSNorm):
        # Qwen3.5 rounds the addition to the model dtype before normalizing.
        residual = x if residual is None else residual + x
        return apply_per_request(norm, residual, request_lengths), residual

    from flashinfer import fused_add_rmsnorm, rmsnorm

    # The first branch starts the residual. Later calls update residual += x
    # and overwrite x with RMSNorm(residual) in the same kernel.
    if residual is None:
        return rmsnorm(x, norm.weight, norm.eps), x
    fused_add_rmsnorm(x, residual, norm.weight, norm.eps)
    return x, residual


# ---------------------------------------------------------------------------
# Tensor-parallel layers, and the loaders that place each rank's shard.
# With one rank, every shard is the whole tensor and no collective runs.
# ---------------------------------------------------------------------------


@torch.no_grad()
def load_shard(
    destination: torch.Tensor,
    value: torch.Tensor,
    projection=None,
    *,
    tp: DistributedInfo = DistributedInfo(0, 1),
    dim: int = 0,
) -> int:
    """Copy all weights by default, or take this rank's rows (dim=0) or columns (dim=1)."""
    if projection is not None:
        raise ValueError("Only packed weights take a projection index")
    # The layer sets the slice boundaries. Using the checkpoint's size could let one
    # projection overwrite part of the next, even when their total size is correct.
    expected_shape = list(destination.shape)
    expected_shape[dim] *= tp.size
    if value.shape != tuple(expected_shape):
        raise ValueError(f"checkpoint shape {tuple(value.shape)} != {tuple(expected_shape)}")
    # A linear weight is [output, input]. Narrow rows for output shards or
    # columns for input shards, taking just this rank's contiguous range.
    shard_size = destination.size(dim)
    destination.copy_(value.narrow(dim, tp.rank * shard_size, shard_size))
    return destination.numel()


def load_gate_up_shard(parameter: torch.Tensor, value: torch.Tensor, projection: int) -> int:
    """Place this rank's gate or up rows in the matching half of [gate, up]."""
    if projection not in (0, 1):
        raise ValueError("Expected separate gate_proj and up_proj tensors")
    return load_shard(parameter.chunk(2)[projection], value, tp=get_tp_info())


def get_shard_range(rows: int) -> tuple[int, int, int]:
    """Return (rows per rank, first owned row, exclusive end). The last shard can be short."""
    tp = get_tp_info()
    size = div_ceil(rows, tp.size)
    start = min(size * tp.rank, rows)
    return size, start, min(start + size, rows)


@torch.no_grad()
def load_padded_shard(
    parameter: nn.Parameter, value: torch.Tensor, projection=None, *, rows: int
) -> int:
    """Give each rank an equal number of rows for all-gather. Zero any padding."""
    if len(value) != rows:
        raise ValueError(f"checkpoint rows {len(value)} != config {rows}")
    _, start, end = get_shard_range(rows)
    # Keep padded output rows defined when the final shard is short.
    parameter[end - start :].zero_()
    load_shard(parameter[: end - start], value[start:end], projection)
    return parameter.numel()


class ColumnParallelLinear(nn.Linear):
    """Keep one shard of the output rows and the full input to every dot product."""

    def __init__(self, input_size: int, local_size: int, tp=None, *, reference=False):
        super().__init__(input_size, local_size, bias=False)
        tp = tp or get_tp_info()
        self.reference_width = local_size * tp.size if reference else local_size
        self.weight.weight_loader = partial(load_shard, tp=tp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Reference only. cuBLAS can change reduction order at smaller widths.
        # [local, in] -> [global, in] -> project, then retain [T, local].
        if self.reference_width > self.out_features:
            padding_rows = self.reference_width - self.out_features
            padded_weight = F.pad(self.weight, (0, 0, 0, padding_rows))
            return F.linear(x, padded_weight)[:, : self.out_features].contiguous()
        return F.linear(x, self.weight)


class RowParallelLinear(nn.Linear):
    """Each rank multiplies its input shard; the partial outputs are summed."""

    def __init__(self, input_size: int, output_size: int):
        """A bias-free projection whose weight keeps 1/TP of the input columns."""
        super().__init__(div_even(input_size, get_tp_info().size), output_size, bias=False)
        self.weight.weight_loader = partial(load_shard, tp=get_tp_info(), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[T, input_size / TP] -> [T, output_size], summed across ranks."""
        return all_reduce(F.linear(x, self.weight))


class VocabParallelEmbedding(nn.Embedding):
    """Ranks own disjoint vocabulary rows; each zeros the IDs it does not own."""

    def __init__(self, vocab_size: int, hidden_size: int):
        """Allocate this rank's ceil(vocab / TP) rows; rows past the vocabulary are padding."""
        local_size, self.start, self.end = get_shard_range(vocab_size)
        super().__init__(local_size, hidden_size)
        self.weight.weight_loader = partial(load_padded_shard, rows=vocab_size)
        self.tp_size = get_tp_info().size

    @torch.cuda.nvtx.range("Embedding")  # A named span in GPU profilers such as Nsight.
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """[T] -> [T, H]. Exactly one rank owns each ID, so the sum recovers its row."""
        if self.tp_size == 1:
            return F.embedding(input_ids, self.weight)
        # Look up row zero for IDs owned elsewhere, then mask those embeddings
        # to zero. The [T, 1] mask covers all H features of each token.
        owned = (input_ids >= self.start) & (input_ids < self.end)
        embeddings = F.embedding((input_ids - self.start) * owned, self.weight)
        return all_reduce(embeddings * owned.unsqueeze(1))


class GatheredLinear(ColumnParallelLinear):
    """Qwen output projection. Each rank computes complete dot products for its rows.

    Summing BF16 partial dot products rounds twice. Gather the input features
    first, then gather the projected rows for the residual. This costs another
    collective but keeps the weights sharded and rounds each dot product once.
    """

    def __init__(self, input_size: int, output_size: int):
        super().__init__(input_size, get_shard_range(output_size)[0], reference=True)
        self.output_size = output_size
        self.weight.weight_loader = partial(load_padded_shard, rows=output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = gather_features(x)  # [T, input_size]
        local_output = super().forward(x)  # [T, ceil(output_size / TP)]
        return gather_features(local_output)[:, : self.output_size]


class ParallelLMHead(nn.Linear):
    """The vocabulary projection already receives all the input features."""

    def __init__(self, vocab_size: int, hidden_size: int):
        super().__init__(hidden_size, get_shard_range(vocab_size)[0], bias=False)
        self.vocab_size = vocab_size
        self.weight.weight_loader = partial(load_padded_shard, rows=vocab_size)

    @torch.cuda.nvtx.range("LMHead")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = F.linear(x, self.weight.to(x.dtype))
        # Gather [T, ceil(V/TP)] per rank, then drop padded vocabulary columns.
        return gather_features(logits)[:, : self.vocab_size]


# ---------------------------------------------------------------------------
# The decoder.
# ---------------------------------------------------------------------------


class GatedFeedForward(nn.Module):
    """SwiGLU: down(silu(gate(x)) * up(x))."""

    def __init__(self, config: ModelConfig):
        """Qwen keeps HF's two GEMM shapes because fusing can change BF16 rounding."""
        super().__init__()
        local_size = div_even(config.intermediate_size, get_tp_info().size)
        self.gate_up_proj = None
        if config.is_qwen3_5:
            self.gate_proj = ColumnParallelLinear(
                config.hidden_size, local_size, reference=config.reference
            )
            self.up_proj = ColumnParallelLinear(
                config.hidden_size, local_size, reference=config.reference
            )
        else:
            self.gate_up_proj = nn.Linear(config.hidden_size, 2 * local_size, bias=False)
            self.gate_up_proj.weight.weight_loader = load_gate_up_shard
        projection = GatheredLinear if config.reference else RowParallelLinear
        self.down_proj = projection(config.intermediate_size, config.hidden_size)

    @torch.cuda.nvtx.range("MLP")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Multiply the gate and up activations in [T, intermediate / TP], then return [T, H]."""
        if self.gate_up_proj is None:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        from flashinfer import silu_and_mul

        return self.down_proj(silu_and_mul(self.gate_up_proj(x)))


class RotaryAttention(nn.Module):
    """Self-attention with rotary positions and an optional sigmoid output gate per feature.

    The backend does the attention itself, and writes the new K and V to the cache.
    """

    def __init__(self, config: ModelConfig, cache_id: int):
        """Shard whole heads so a query and its gate always live on the same rank."""
        super().__init__()
        tp = get_tp_info()
        self.num_q_heads = div_even(config.num_qo_heads, tp.size)
        self.num_kv_heads = div_even(config.num_kv_heads, tp.size, allow_replicate=True)
        self.head_dim, self.cache_id = config.head_dim, cache_id
        self.gated = config.is_qwen3_5
        self.q_width = self.num_q_heads * self.head_dim
        self.kv_width = self.num_kv_heads * self.head_dim
        # When ranks outnumber KV heads, adjacent ranks replicate one head.
        total_kv_heads = config.num_kv_heads
        self.kv_tp = (
            DistributedInfo(tp.rank * total_kv_heads // tp.size, total_kv_heads)
            if total_kv_heads < tp.size
            else tp
        )
        if self.gated:
            self.q_proj = ColumnParallelLinear(
                config.hidden_size, 2 * self.q_width, reference=config.reference
            )
            self.k_proj = ColumnParallelLinear(
                config.hidden_size, self.kv_width, self.kv_tp, reference=config.reference
            )
            self.v_proj = ColumnParallelLinear(
                config.hidden_size, self.kv_width, self.kv_tp, reference=config.reference
            )
            self.q_norm = GemmaRMSNorm(
                self.head_dim,
                config.rms_norm_eps,
                total_heads=config.num_qo_heads if config.reference else None,
            )
            self.k_norm = GemmaRMSNorm(
                self.head_dim,
                config.rms_norm_eps,
                total_heads=config.num_kv_heads if config.reference else None,
            )
        else:
            self.qkv_proj = nn.Linear(
                config.hidden_size,
                self.q_width + 2 * self.kv_width,
                bias=config.architecture == "Qwen2ForCausalLM",
            )
            for parameter in self.qkv_proj.parameters():
                parameter.weight_loader = self._load_qkv
            qk_norm = config.architecture in ("Qwen3ForCausalLM", "Qwen3MoeForCausalLM")
            self.q_norm = nn.RMSNorm(self.head_dim, config.rms_norm_eps) if qk_norm else None
            self.k_norm = nn.RMSNorm(self.head_dim, config.rms_norm_eps) if qk_norm else None
        projection = GatheredLinear if config.reference else RowParallelLinear
        self.o_proj = projection(config.num_qo_heads * self.head_dim, config.hidden_size)

    def _load_qkv(self, parameter: nn.Parameter, value: torch.Tensor, projection: str) -> int:
        """Place this rank's heads of q_proj, k_proj, or v_proj in the packed [Q | K | V]."""
        if projection == "q":
            return load_shard(parameter[: self.q_width], value, tp=get_tp_info())
        if projection not in ("k", "v"):
            raise ValueError("Expected separate q_proj, k_proj, and v_proj tensors")
        start = self.q_width + (self.kv_width if projection == "v" else 0)
        return load_shard(parameter.narrow(0, start, self.kv_width), value, tp=self.kv_tp)

    @torch.cuda.nvtx.range("Attention")
    def forward(
        self,
        x: torch.Tensor,
        batch: Batch,
        backend: AttentionBackend,
        rope: RotaryEmbedding,
        request_lengths=None,
    ) -> torch.Tensor:
        """x [T, H] -> [T, H]: project, rotate Q and K, then attend over each request's prefix."""
        if self.gated:
            # Keep the padded GEMM height, then select T real rows with KV slots.
            # Query and gate share [T, 2 * Hq * D]. K and V are each [T, Hkv * D].
            query_and_gate, k, v = (
                apply_per_request(projection, x, request_lengths)[: len(batch.positions)]
                for projection in (self.q_proj, self.k_proj, self.v_proj)
            )
            # The checkpoint interleaves [Q0, gate0, Q1, gate1, ...]. Expose
            # that pair axis, then unbind it into two [T, query_heads, D] views.
            q, gate = query_and_gate.view(-1, self.num_q_heads, 2, self.head_dim).unbind(2)
            k = k.view(-1, self.num_kv_heads, self.head_dim)
            # Normalize within each head, then fold the head axis into the feature width.
            q = apply_per_request(self.q_norm, q.contiguous(), request_lengths).flatten(1)
            k = apply_per_request(self.k_norm, k, request_lengths).flatten(1)
        else:
            sizes = [self.q_width, self.kv_width, self.kv_width]
            q, k, v = self.qkv_proj(x).split(sizes, dim=-1)
            if self.q_norm is not None:
                from flashinfer import rmsnorm

                # Normalize Q and K directly in their views of the packed projection.
                for tensor, norm in ((q, self.q_norm), (k, self.k_norm)):
                    heads = tensor.view(len(x), -1, self.head_dim)
                    rmsnorm(heads, norm.weight, norm.eps, out=heads)
        # [3,T] for media, [B] shifted by rope_delta after media, otherwise [T].
        positions = (
            batch.rotary_positions if batch.rotary_positions is not None else batch.positions
        )
        q, k = rope.rotate(positions, q, k)
        q = q.view(-1, self.num_q_heads, self.head_dim)  # [T, q_heads, head_dim]
        # The backend writes K/V at batch.kv_write_slots, then attends over each prefix.
        output = backend.forward(q, k, v, self.cache_id, batch)  # [T, q_heads, head_dim]
        if self.gated:
            # Each attention feature has its own sigmoid gate. Qwen3.8 joins
            # 24 heads of width 256 here, then o_proj maps 6144 features to 5120.
            output = output * gate.sigmoid()
            if batch.prefill_padding:
                # Restore [T + pad, Hq, D] before flattening for the output projection.
                output = F.pad(output, (0, 0, 0, 0, 0, batch.prefill_padding))
        return apply_per_request(self.o_proj, output.flatten(1), request_lengths)  # [T, H]


class DecoderLayer(nn.Module):
    """A pre-norm block: x + attention(norm(x)), then x + feed_forward(norm(x))."""

    def __init__(self, config: ModelConfig, layer_id: int, cache_id: int, *, linear: bool):
        """Build attention, a dense or a routed feed-forward, and the two residual norms."""
        super().__init__()
        self.linear_attn = None
        if linear:
            from nanosgl.gdn import GatedDeltaNet

            self.linear_attn = GatedDeltaNet(config, cache_id)
        else:
            self.self_attn = RotaryAttention(config, cache_id)
        if config.architecture == "Qwen3MoeForCausalLM":
            from nanosgl.moe import MoEFeedForward

            self.mlp = MoEFeedForward(config)
        else:
            self.mlp = GatedFeedForward(config)
        norm = GemmaRMSNorm if config.is_qwen3_5 else nn.RMSNorm
        self.input_layernorm = norm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = norm(config.hidden_size, config.rms_norm_eps)
        self.layer_id = layer_id

    def forward(self, x, residual, batch, backend, rope, request_lengths=None):
        """Return the branch output and residual separately for the next normalization."""
        with torch.cuda.nvtx.range(f"Layer_{self.layer_id}"):
            x, residual = add_and_normalize(self.input_layernorm, x, residual, request_lengths)
            if self.linear_attn is not None:
                x = self.linear_attn(x, batch, request_lengths)
            else:
                x = self.self_attn(x, batch, backend, rope, request_lengths)
            x, residual = add_and_normalize(
                self.post_attention_layernorm, x, residual, request_lengths
            )
            return apply_per_request(self.mlp, x, request_lengths), residual


class DecoderForCausalLM(nn.Module):
    """The decoder and its vocabulary head: a batch in, next-token logits out."""

    def __init__(
        self,
        config: ModelConfig,
        pp: DistributedInfo = DistributedInfo(0, 1),
        *,
        max_seq_len: int | None = None,
    ):
        """Build only this stage's layers and share one RoPE table across them."""
        super().__init__()
        if config.architecture not in (
            "LlamaForCausalLM",
            "Qwen2ForCausalLM",
            "Qwen3ForCausalLM",
            "Qwen3MoeForCausalLM",
            "Qwen3_5ForConditionalGeneration",
            "MistralForCausalLM",
            "Mistral3ForConditionalGeneration",
        ):
            raise ValueError(f"Unsupported model architecture: {config.architecture}")
        self.reference = config.reference
        self.pp = pp
        self.fp32_decoder = config.fp32_decoder
        first, last = pp.rank == 0, pp.rank == pp.size - 1
        self.embed_tokens = (
            VocabParallelEmbedding(config.vocab_size, config.hidden_size) if first else None
        )
        self.visual = None
        if first and config.is_qwen3_5:
            # HF owns the patch encoder and merger. Their output already has
            # decoder width, so TP ranks can each use a complete copy.
            from transformers import AutoModel
            from transformers.initialization import no_init_weights

            if config.vision_config.out_hidden_size != config.hidden_size:
                raise ValueError("Vision merger must output the decoder hidden size")
            # Match HF's CPU initialization of the non-checkpointed FP32
            # vision RoPE frequencies. Even a one-ULP change can alter BF16
            # attention in the first block. The loader fills all parameters.
            with torch.device("cpu"), no_init_weights():
                vision = AutoModel.from_config(config.vision_config, attn_implementation="sdpa")
            self.visual = vision.to(device=self.embed_tokens.weight.device).eval()
        # Layer kind is global, module names are local, and each cache starts at zero.
        self.layers = nn.ModuleList()
        self.num_full_layers = self.num_linear_layers = 0
        for i in get_stage_layers(config.num_layers, pp):
            linear = bool(config.layer_types) and config.layer_types[i] == "linear_attention"
            if linear:
                cache_id = self.num_linear_layers
                self.num_linear_layers += 1
            else:
                cache_id = self.num_full_layers
                self.num_full_layers += 1
            self.layers.append(DecoderLayer(config, i, cache_id, linear=linear))
        norm = GemmaRMSNorm if config.is_qwen3_5 else nn.RMSNorm
        self.norm = norm(config.hidden_size, config.rms_norm_eps) if last else None
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size) if last else None
        embedding = self.embed_tokens
        if config.tie_word_embeddings and self.lm_head is not None and embedding is not None:
            self.lm_head.weight = embedding.weight  # One parameter, loaded once.
        # Built inside the model's torch.device context and shared by every layer.
        self.rope = RotaryEmbedding(config, max_seq_len) if self.num_full_layers else None
        self.eval().requires_grad_(False)

    def _insert_visual_features(self, x: torch.Tensor, batch: Batch) -> None:
        """Replace placeholder embeddings with the matching rows of HF's merged features.

        Each modality is packed in prompt order. Encode it once per request,
        then copy only the features whose placeholders fall in this chunk.
        """
        for modality_id, pixel_key, grid_key in (
            (1, "pixel_values", "image_grid_thw"),
            (2, "pixel_values_videos", "video_grid_thw"),
        ):
            # For a fixed group, encode all patches together in request order.
            # The split restores private feature ranges even for unequal grids.
            if batch.uniform and not batch.requests[0].cached_len:
                owners = [
                    r for r in batch.requests if r.media is not None and pixel_key in r.media.inputs
                ]
                if owners:
                    inputs = [r.media.inputs for r in owners]
                    pixels = torch.cat([item[pixel_key].to(x) for item in inputs])
                    grids = torch.cat([item[grid_key] for item in inputs]).to(x.device)
                    counts = [
                        int((item["mm_token_type_ids"] == modality_id).sum()) for item in inputs
                    ]
                    features = self.visual(pixels, grid_thw=grids).pooler_output
                    for request, rows in zip(owners, features.split(counts), strict=True):
                        request.visual_features[modality_id] = rows
            batch_start = 0
            for request in batch.requests:
                start = batch_start
                batch_start += request.num_new_tokens
                if request.media is None or pixel_key not in request.media.inputs:
                    continue
                inputs = request.media.inputs
                placeholders = inputs["mm_token_type_ids"][0] == modality_id
                if request.left_padding:
                    placeholders = F.pad(placeholders, (request.left_padding, 0))
                chunk_rows = (
                    placeholders[request.cached_len : request.scheduled_len].nonzero().flatten()
                )
                if not len(chunk_rows):
                    continue
                if modality_id not in request.visual_features:
                    request.visual_features[modality_id] = self.visual(
                        inputs[pixel_key].to(x), grid_thw=inputs[grid_key].to(x.device)
                    ).pooler_output
                # Skip features already consumed by earlier chunks.
                offset = int(placeholders[: request.cached_len].sum())
                features = request.visual_features[modality_id][offset : offset + len(chunk_rows)]
                x[start:batch_start].index_copy_(0, chunk_rows.to(x.device), features)

    def forward(self, batch: Batch, backend: AttentionBackend) -> torch.Tensor | None:
        """Logits [requests, vocab] for the next token; None on all but the last pipeline stage."""
        rope = self.rope
        request_lengths = None
        if self.reference and batch.size > 1 and not batch.uniform:
            request_lengths = [request.num_new_tokens for request in batch.requests]
        rank, last = self.pp.rank, self.pp.size - 1
        if rank == 0:
            x, residual = self.embed_tokens(batch.input_ids), None
            if self.visual is not None and batch.is_prefill and batch.rotary_positions is not None:
                self._insert_visual_features(x, batch)
            if self.fp32_decoder:
                x = x.float()
        else:
            # Every stage knows T from the scheduler and H from the norm scale,
            # so it can receive both [T, H] tensors without a shape exchange.
            norm_weight = self.layers[0].input_layernorm.weight
            dtype = torch.float32 if self.fp32_decoder else norm_weight.dtype
            x = norm_weight.new_empty((len(batch.positions), len(norm_weight)), dtype=dtype)
            residual = torch.empty_like(x)
            torch.distributed.recv(x, rank - 1)
            torch.distributed.recv(residual, rank - 1)
        # A shorter matrix can select a different BF16 reduction. Keep the
        # activation shapes [T + pad, H] fixed. KV and recurrent state see T real rows.
        pad = batch.prefill_padding
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
            if residual is not None:
                residual = F.pad(residual, (0, 0, 0, pad))
        for layer in self.layers:
            if self.fp32_decoder:
                # A full FP32 copy of 27B weights exceeds 96 GB. Substitute
                # just this block's weights for the duration of this call.
                parameters = {name: p.float() for name, p in layer.named_parameters()}
                x, residual = torch.func.functional_call(
                    layer, parameters, (x, residual, batch, backend, rope)
                )
                del parameters
            else:
                x, residual = layer(x, residual, batch, backend, rope, request_lengths)
        if pad:
            x, residual = x[:-pad], residual[:-pad]
        if rank < last:
            torch.distributed.send(x, rank + 1)
            torch.distributed.send(residual, rank + 1)
            return None
        x = add_and_normalize(self.norm, x, residual, request_lengths)[0]
        if batch.is_prefill:
            # Prefill produces T hidden states, but only the last token of each
            # request needs a vocabulary projection. Intermediate chunks discard it.
            x = x[batch.last_token_indices]  # [T, H] -> [requests, H]
        return apply_per_request(self.lm_head, x, 1 if request_lengths else None)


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
    r"^(?P<prefix>.+\.experts)\.(?P<idx>\d+)\.(?P<projection>gate|up|down)_proj\.weight$"
)
_LAYER_PATTERN = re.compile(r"^model\.layers\.(?P<idx>\d+)\.(?P<name>.+)$")


def _map_key_to_stage(key: str, config: ModelConfig, pp: DistributedInfo) -> str | None:
    """Map a checkpoint name to this stage's local key before reading its tensor."""
    if config.is_qwen3_5:
        if key.startswith("mtp."):
            return None
        if key.startswith("model.language_model."):
            key = "model." + key.removeprefix("model.language_model.")
        elif not key.startswith("model.visual.") and key != "lm_head.weight":
            raise KeyError(f"Unexpected Qwen checkpoint tensor {key}")
    else:
        if key.startswith(("vision_tower.", "multi_modal_projector.")):
            return None
        key = key.removeprefix("language_model.")

    if (match := _LAYER_PATTERN.match(key)) is not None:
        layers = get_stage_layers(config.num_layers, pp)
        index = int(match.group("idx"))
        if index >= config.num_layers:
            raise ValueError(f"Checkpoint layer outside the decoder: {key}")
        return (
            f"model.layers.{index - layers.start}.{match.group('name')}"
            if index in layers
            else None
        )
    first, last = pp.rank == 0, pp.rank == pp.size - 1
    tied = config.tie_word_embeddings
    if key.startswith("model.visual."):
        return key if first else None
    if key == "model.embed_tokens.weight":
        if first:  # With one stage, a tied head shares this very parameter.
            return key
        return "lm_head.weight" if last and tied else None
    if key.startswith("lm_head") and tied:
        return None  # Tied: the head was loaded from embed_tokens.
    return key if last else None  # The final norm and lm_head.


def _resolve_packed_parameter(key: str) -> tuple[str, object]:
    """Identify the packed parameter and the projection within it."""
    if (match := _EXPERT_PATTERN.match(key)) is not None:
        expert, projection = int(match.group("idx")), match.group("projection")
        if projection == "down":
            return f"{match.group('prefix')}.down_proj", (expert, None)
        return f"{match.group('prefix')}.gate_up_proj", (expert, 0 if projection == "gate" else 1)
    for part, (packed, projection) in _PACKED.items():
        if f".{part}." in key:
            return key.replace(f".{part}.", f".{packed}."), projection
    return key, None


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    """Reject duplicate index entries before the JSON decoder can discard one."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in checkpoint index")
    return result


def _list_checkpoint_files(folder: Path, config: ModelConfig) -> dict[Path, set[str] | None]:
    """Expected keys per file. Check each header while the loader has the shard open."""
    files = sorted(folder.glob("*.safetensors"))
    if not config.is_qwen3_5:
        # Mistral's consolidated.safetensors repeats weights under other names.
        return {path: None for path in files if not path.name.startswith("consolidated")}

    index = folder / "model.safetensors.index.json"
    if not index.exists():
        if len(files) != 1:
            raise ValueError("Expected a single safetensors file or a checkpoint index")
        return {files[0]: None}
    data = json.loads(index.read_text(), object_pairs_hook=_reject_duplicate_keys)
    weights = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(weights, dict) or not all(
        isinstance(filename, str) for filename in weights.values()
    ):
        raise ValueError("Invalid weight_map in checkpoint index")
    if not weights or set(weights.values()) != {file.name for file in files}:
        raise ValueError("Checkpoint shards do not match the checkpoint index")
    return {
        path: {key for key, filename in weights.items() if filename == path.name} for path in files
    }


def load_weights(model: nn.Module, model_path: str, config: ModelConfig, pp: DistributedInfo):
    """Copy each checkpoint tensor's shard into its parameter, then check none was missed."""
    files = _list_checkpoint_files(Path(resolve_model_path(model_path)), config)
    parameters = dict(model.named_parameters())
    loaded_elements, loaded_projections = dict.fromkeys(parameters, 0), set()
    device = str(next(model.parameters()).device)
    for file in tqdm(files, desc="Loading weights", disable=get_world_info().rank != 0):
        with safetensors.safe_open(file, framework="pt", device=device) as checkpoint:
            names = checkpoint.keys()
            if files[file] is not None and files[file] != set(names):
                raise ValueError(f"{file.name} disagrees with index")
            for name in names:
                key = _map_key_to_stage(name, config, pp)
                if key is None:
                    continue
                target, projection = (
                    (key, None) if config.is_qwen3_5 else _resolve_packed_parameter(key)
                )
                target = target.removeprefix("model.")
                if target not in parameters:
                    raise KeyError(f"Checkpoint tensor {name} has no parameter {target}")
                # A repeated slice could stand in for a missing one of equal size.
                if (target, projection) in loaded_projections:
                    raise ValueError(f"Checkpoint tensor {name} is loaded twice")
                loaded_projections.add((target, projection))
                parameter = parameters[target]
                loader = getattr(parameter, "weight_loader", load_shard)
                if config.is_qwen3_5 and checkpoint.get_slice(name).get_dtype() not in (
                    "BF16",
                    "F32",
                ):
                    raise ValueError(f"Expected a BF16 or F32 checkpoint tensor for {name}")
                try:
                    loaded_elements[target] += loader(
                        parameter, checkpoint.get_tensor(name), projection
                    )
                except ValueError as error:
                    raise ValueError(f"{name}: {error}") from error
    missing = [
        name for name, parameter in parameters.items() if loaded_elements[name] != parameter.numel()
    ]
    if missing:
        raise ValueError(f"Checkpoint did not fill {len(missing)} parameters, e.g. {missing[:3]}")
