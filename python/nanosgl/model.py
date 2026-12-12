"""Dense and hybrid decoders, their building blocks, and the checkpoint loader.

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
    """Return one frequency per rotated pair, plus the Q/K amplitude."""
    dim, base = config.rotary_dim, config.rope_theta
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

    def __init__(self, config: ModelConfig, max_seq_len: int | None = None):
        """Cache only the positions the engine serves and the coordinates it rotates."""
        assert config.head_dim in (64, 128, 256, 512), "FlashInfer RoPE head sizes"
        self.head_dim = config.head_dim
        self.partial = getattr(config, "is_qwen3_5", False)
        if self.partial:
            self.sections = config.rope_scaling["mrope_section"]
        inv_freq, amplitude = rope_frequencies(config)
        positions = torch.arange(max_seq_len or config.max_position, dtype=torch.float)
        freqs = torch.outer(positions, inv_freq)  # [max_seq_len, rotary_dim // 2]
        # Cos, then sin, for each frequency. YaRN scales Q and K through this table:
        # omitting its amplitude changes attention scores even at position zero.
        self.cos_sin_cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1) * amplitude

    def forward(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate by text positions [T] or time, height and width positions [3, T]."""
        if self.partial:
            # HF rounds both trigonometric factors and each product to BF16.
            table = self.cos_sin_cache[positions]
            if positions.ndim == 2:
                # Interleaved M-RoPE. Each frequency pair takes its angle from
                # one axis. Start with time, then interleave height and width
                # in both halves of the [cos | sin] table.
                time, height, width_axis = table.view(3, len(query), 2, -1).unbind()
                for axis, source in enumerate((height, width_axis), start=1):
                    columns = slice(axis, 3 * self.sections[axis], 3)
                    time[..., columns] = source[..., columns]
                table = time.flatten(1)
            cos, sin = table.to(query.dtype).chunk(2, dim=-1)
            width = cos.size(-1) * 2
            for tensor in (query, key):
                prefix = tensor.view(len(query), -1, self.head_dim)[..., :width]
                a, b = prefix.chunk(2, -1)
                prefix.copy_(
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


def per_request(op, x, lengths):
    """Preserve the single-request reduction order on the BF16 reference path.

    Even independent rows can round differently when a larger matrix changes
    PyTorch's kernel. Split only the affected math. Request slots, attention
    metadata and the recurrent update still belong to one scheduler batch.
    """
    if lengths is None:
        return op(x)
    return torch.cat([op(part) for part in x.split(lengths)])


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

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None, lengths=None):
        """x [T, H]: a branch output. residual: the running sum, or None before the first layer."""
        from flashinfer import fused_add_rmsnorm

        if residual is None:
            return super().forward(x), x
        fused_add_rmsnorm(x, residual, self.weight, self.eps)
        return x, residual


class GemmaRMSNorm(nn.Module):
    """Qwen3.5 stores the offset from unit scale. Add one in FP32 at runtime."""

    def __init__(self, size: int, eps: float):
        """Allocate the raw checkpoint scale, leaving the offset implicit."""
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize each row, retaining the input dtype."""
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return (normalized * (1.0 + self.weight.float())).to(x.dtype)


class ResidualGemmaRMSNorm(GemmaRMSNorm):
    """Keep the running residual in the model dtype, as in the reference decoder."""

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None, lengths=None):
        """Round the residual addition before normalization, and return both results."""
        residual = x if residual is None else residual + x
        return per_request(super().forward, residual, lengths), residual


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


def load_output_shard(param: nn.Parameter, value: torch.Tensor, shard=None, *, tp=None) -> int:
    """Split by output feature. Each rank keeps the corresponding weight rows."""
    return copy_into(param.data, value, tp or get_tp_info())


def column_linear(input_size: int, local_size: int, tp=None) -> nn.Linear:
    """One output shard of a bias-free linear layer. Keep the checkpoint's name and shape."""
    layer = nn.Linear(input_size, local_size, bias=False)
    layer.weight.weight_loader = partial(load_output_shard, tp=tp)
    return layer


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
        logits = F.linear(x, self.weight.to(x.dtype))  # [token, H] -> [token, local_vocab]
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
        """Qwen keeps HF's two GEMM shapes because fusing can change BF16 rounding."""
        super().__init__()
        local_size = div_even(config.intermediate_size, get_tp_info().size)
        self.gate_up_proj = None
        if config.is_qwen3_5:
            self.gate_proj = column_linear(config.hidden_size, local_size)
            self.up_proj = column_linear(config.hidden_size, local_size)
        else:
            self.gate_up_proj = nn.Linear(config.hidden_size, 2 * local_size, bias=False)
            self.gate_up_proj.weight.weight_loader = partial(
                load_column_shard, local_size=local_size
            )
        self.down_proj = RowParallelLinear(config.intermediate_size, config.hidden_size)

    @torch.cuda.nvtx.range("MLP")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[T, H] -> [T, H]."""
        if self.gate_up_proj is None:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return self.down_proj(silu_and_mul(self.gate_up_proj(x)))


class RotaryAttention(nn.Module):
    """Self-attention with rotary positions and an optional per-head output gate.

    The backend does the attention itself, and writes the new K and V to the cache.
    """

    def __init__(self, config: ModelConfig, layer_id: int, attention_bias: bool, qk_norm: bool):
        """Shard whole heads so a query and its gate always live on the same rank."""
        super().__init__()
        tp = get_tp_info()
        self.num_q_heads = div_even(config.num_qo_heads, tp.size)
        self.num_kv_heads = div_even(config.num_kv_heads, tp.size, allow_replicate=True)
        self.head_dim, self.layer_id = config.head_dim, layer_id
        self.gated = config.attn_output_gate
        self.query_rows = self.num_q_heads * self.head_dim
        self.kv_rows = self.num_kv_heads * self.head_dim
        # When ranks outnumber KV heads, adjacent ranks replicate one head.
        heads = config.num_kv_heads
        self.kv_tp = DistributedInfo(tp.rank * heads // tp.size, heads) if heads < tp.size else tp
        if self.gated:
            self.q_proj = column_linear(config.hidden_size, 2 * self.query_rows)
            self.k_proj = column_linear(config.hidden_size, self.kv_rows, self.kv_tp)
            self.v_proj = column_linear(config.hidden_size, self.kv_rows, self.kv_tp)
        else:
            self.qkv_proj = nn.Linear(
                config.hidden_size, self.query_rows + 2 * self.kv_rows, bias=attention_bias
            )
            for param in self.qkv_proj.parameters():
                param.weight_loader = self._load_qkv
        self.o_proj = RowParallelLinear(config.num_qo_heads * self.head_dim, config.hidden_size)
        norm = GemmaRMSNorm if self.gated else RMSNorm
        self.q_norm = norm(self.head_dim, config.rms_norm_eps) if qk_norm else None
        self.k_norm = norm(self.head_dim, config.rms_norm_eps) if qk_norm else None

    def _load_qkv(self, param: nn.Parameter, value: torch.Tensor, shard: str) -> int:
        """Place this rank's heads of q_proj, k_proj, or v_proj in the packed [Q | K | V]."""
        tp = get_tp_info()
        if shard == "q":
            return copy_into(param.data[: self.query_rows], value, tp)
        if shard not in ("k", "v"):
            raise ValueError("Expected separate q_proj, k_proj, and v_proj tensors")
        start = self.query_rows + (self.kv_rows if shard == "v" else 0)
        return copy_into(param.data.narrow(0, start, self.kv_rows), value, self.kv_tp)

    @torch.cuda.nvtx.range("Attention")
    def forward(
        self,
        x: torch.Tensor,
        batch: Batch,
        backend: AttentionBackend,
        rope: RotaryEmbedding,
        lengths=None,
    ) -> torch.Tensor:
        """x [T, H] -> [T, H]: project, rotate Q and K, then attend over each request's prefix."""
        if self.gated:
            q, k, v = (
                per_request(op, x, lengths) for op in (self.q_proj, self.k_proj, self.v_proj)
            )
            if batch.prefill_padding:
                # Only real rows have positions and destinations in the KV pool.
                q, k, v = (t[: -batch.prefill_padding] for t in (q, k, v))
            # [Q0, gate0, Q1, gate1, ...]. Only Q and K are normalized and rotated.
            q, gate = q.view(-1, self.num_q_heads, 2, self.head_dim).unbind(2)
            q = per_request(self.q_norm, q.contiguous(), lengths).view(len(q), -1)
            k = per_request(self.k_norm, k.view(len(k), -1, self.head_dim), lengths).view(
                len(k), -1
            )
        else:
            sizes = [self.query_rows, self.kv_rows, self.kv_rows]
            q, k, v = self.qkv_proj(x).split(sizes, dim=-1)
            if self.q_norm is not None:
                self.q_norm.forward_inplace(q.view(-1, self.num_q_heads, self.head_dim))
                self.k_norm.forward_inplace(k.view(-1, self.num_kv_heads, self.head_dim))
        coords = batch.rotary_positions if batch.rotary_positions is not None else batch.positions
        q, k = rope.forward(coords, q, k)
        q = q.view(-1, self.num_q_heads, self.head_dim)  # [T, q_heads, head_dim]
        # The backend writes K/V at batch.out_loc, then attends over each prefix.
        output = backend.forward(q, k, v, self.layer_id, batch)  # [T, q_heads, head_dim]
        if self.gated:
            output = output * gate.sigmoid()
            if batch.prefill_padding:
                output = F.pad(output, (0, 0, 0, 0, 0, batch.prefill_padding))
        return per_request(self.o_proj, output.flatten(1), lengths)  # [T, H]


class DecoderLayer(nn.Module):
    """A pre-norm block: x + attention(norm(x)), then x + feed_forward(norm(x))."""

    def __init__(
        self,
        config: ModelConfig,
        layer_id: int,
        cache_id: int,
        *,  # What differs between model families: see _ARCHITECTURES.
        linear: bool,
        attention_bias: bool = False,
        qk_norm: bool = False,
        use_moe: bool = False,
    ):
        """Build attention, a dense or a routed feed-forward, and the two fused norms."""
        super().__init__()
        self.linear_attn = None
        if linear:
            from nanosgl.gdn import GatedDeltaNet

            self.linear_attn = GatedDeltaNet(config, cache_id)
        else:
            self.self_attn = RotaryAttention(config, cache_id, attention_bias, qk_norm)
        if use_moe:  # Routed experts replace the feed-forward; moe.py is a side trip.
            from nanosgl.moe import MoEFeedForward

            self.mlp = MoEFeedForward(config)
        else:
            self.mlp = GatedFeedForward(config)
        norm = ResidualGemmaRMSNorm if config.is_qwen3_5 else ResidualRMSNorm
        self.input_layernorm = norm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = norm(config.hidden_size, config.rms_norm_eps)
        self.layer_id = layer_id

    def forward(self, x, residual, batch, backend, rope, lengths=None):
        """Return (feed-forward output, residual): the next norm adds them, in one kernel."""
        with torch.cuda.nvtx.range(f"Layer_{self.layer_id}"):
            # The residual travels separately so addition + the next RMSNorm
            # share one kernel. ResidualRMSNorm documents the in-place updates.
            x, residual = self.input_layernorm(x, residual, lengths)
            if self.linear_attn is not None:
                x = self.linear_attn(x, batch, lengths)
            else:
                x = self.self_attn(x, batch, backend, rope, lengths)
            x, residual = self.post_attention_layernorm(x, residual, lengths)
            return per_request(self.mlp, x, lengths), residual


class DecoderModel(nn.Module):
    """The part of the decoder stack that one pipeline stage holds.

    The first stage embeds the tokens and the last applies the final norm. Between
    stages, hidden states travel over NCCL. A single stage holds everything.
    """

    def __init__(self, config: ModelConfig, pp: DistributedInfo, *, fp32_decoder=False, **options):
        """Build only what this stage owns. ``options`` are DecoderLayer's family switches."""
        super().__init__()
        self.pp = pp
        self.fp32_decoder = fp32_decoder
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
        for i in stage_layers(config.num_layers, pp):
            linear = bool(config.layer_types) and config.layer_types[i] == "linear_attention"
            if linear:
                cache_id = self.num_linear_layers
                self.num_linear_layers += 1
            else:
                cache_id = self.num_full_layers
                self.num_full_layers += 1
            self.layers.append(DecoderLayer(config, i, cache_id, linear=linear, **options))
        norm = ResidualGemmaRMSNorm if config.is_qwen3_5 else ResidualRMSNorm
        self.norm = norm(config.hidden_size, config.rms_norm_eps) if last else None

    def _insert_visual_features(self, x: torch.Tensor, batch: Batch) -> None:
        """Replace placeholder embeddings with the matching rows of HF's merged features.

        Each modality is packed in prompt order. Encode it once per request,
        then copy only the features whose placeholders fall in this chunk.
        """
        start = 0
        for req in batch.reqs:
            end = start + req.num_new_tokens
            if req.media is not None:
                inputs = req.media.inputs
                kinds = inputs["mm_token_type_ids"][0]
                for kind, pixels, grid in (
                    (1, "pixel_values", "image_grid_thw"),
                    (2, "pixel_values_videos", "video_grid_thw"),
                ):
                    if pixels not in inputs:
                        continue
                    mask = kinds == kind  # CPU positions in the full prompt
                    rows = mask[req.cached_len : req.scheduled_len].nonzero().flatten()
                    if not len(rows):
                        continue
                    if kind not in req.visual_features:
                        req.visual_features[kind] = self.visual(
                            inputs[pixels].to(x), grid_thw=inputs[grid].to(x.device)
                        ).pooler_output
                    offset = int(mask[: req.cached_len].sum())
                    features = req.visual_features[kind][offset : offset + len(rows)]
                    x[start:end].index_copy_(0, rows.to(x.device), features)
            start = end

    def forward(
        self, batch: Batch, backend: AttentionBackend, rope: RotaryEmbedding | None, lengths=None
    ):
        """Final hidden states [T, H] on the last stage; None after sending them onward."""
        rank, last = self.pp.rank, self.pp.size - 1
        if rank == 0:
            x, residual = self.embed_tokens(batch.input_ids), None
            if self.visual is not None and batch.is_prefill and batch.rotary_positions is not None:
                self._insert_visual_features(x, batch)
            if self.fp32_decoder:
                x = x.float()
        else:
            # Every rank runs the same scheduler, so T needs no shape exchange.
            weight = self.layers[0].input_layernorm.weight
            dtype = torch.float32 if self.fp32_decoder else weight.dtype
            x = weight.new_empty((len(batch.positions), len(weight)), dtype=dtype)
            residual = torch.empty_like(x)
            torch.distributed.recv(x, rank - 1)
            torch.distributed.recv(residual, rank - 1)
        # A shorter matrix can select a different BF16 reduction. Keep the
        # projection shape fixed, while KV and recurrent state see real rows only.
        pad = batch.prefill_padding
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
            if residual is not None:
                residual = F.pad(residual, (0, 0, 0, pad))
        for layer in self.layers:
            if self.fp32_decoder:
                # A full FP32 copy of 27B weights exceeds 96 GB. Substitute
                # just this block's weights for the duration of this call.
                params = {name: p.float() for name, p in layer.named_parameters()}
                x, residual = torch.func.functional_call(
                    layer, params, (x, residual, batch, backend, rope)
                )
                del params
            else:
                x, residual = layer(x, residual, batch, backend, rope, lengths)
        if pad:
            x, residual = x[:-pad], residual[:-pad]
        if rank < last:
            torch.distributed.send(x, rank + 1)
            torch.distributed.send(residual, rank + 1)
            return None
        return self.norm(x, residual, lengths)[0]


class DecoderForCausalLM(nn.Module):
    """The decoder and its vocabulary head: a batch in, next-token logits out."""

    def __init__(
        self, config: ModelConfig, *, pp: DistributedInfo, max_seq_len: int | None = None, **options
    ):
        """Build the stage's decoder, the head on the last stage, and the shared RoPE table."""
        super().__init__()
        self.model = DecoderModel(config, pp, **options)
        is_last = pp.rank == pp.size - 1
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size) if is_last else None
        embedding = self.model.embed_tokens
        if config.tie_word_embeddings and self.lm_head is not None and embedding is not None:
            self.lm_head.weight = embedding.weight  # One parameter, loaded once.
        # Built inside the model's torch.device context and shared by every layer.
        self.rope = RotaryEmbedding(config, max_seq_len) if self.model.num_full_layers else None

    def forward(self, batch: Batch, backend: AttentionBackend) -> torch.Tensor | None:
        """Logits [requests, vocab] for the next token; None on all but the last pipeline stage."""
        from nanosgl.attention import SDPABackend

        lengths = None
        if isinstance(backend, SDPABackend) and batch.size > 1 and not self.model.fp32_decoder:
            lengths = [r.num_new_tokens for r in batch.reqs]
        x = self.model(batch, backend, self.rope, lengths)
        if x is None:  # A later pipeline stage produces the logits.
            return None
        if batch.is_prefill:
            # Prefill produces T hidden states, but only the last token of each
            # request needs a vocabulary projection. Intermediate chunks discard it.
            x = x[batch.last_token_indices]
        return per_request(self.lm_head, x, 1 if lengths else None)


# All supported families share the same pre-norm decoder. Keep the actual
# differences visible here instead of scattering identical model classes.
_ARCHITECTURES = {
    "LlamaForCausalLM": {},
    "Qwen2ForCausalLM": {"attention_bias": True},
    "Qwen3ForCausalLM": {"qk_norm": True},
    "Qwen3_5ForConditionalGeneration": {"qk_norm": True},
    "Qwen3MoeForCausalLM": {"qk_norm": True, "use_moe": True},
    "MistralForCausalLM": {},
    "Mistral3ForConditionalGeneration": {},  # text decoder only
}


def create_model(
    model_config: ModelConfig,
    pp_info: DistributedInfo = DistributedInfo(0, 1),
    *,
    max_seq_len: int | None = None,
    fp32_decoder: bool = False,
) -> DecoderForCausalLM:
    """An unloaded decoder for the checkpoint's architecture: eval mode, no gradients."""
    architecture = model_config.architecture
    if architecture not in _ARCHITECTURES:
        raise ValueError(f"Unsupported model architecture: {architecture}")
    options = _ARCHITECTURES[architecture]
    model = DecoderForCausalLM(
        model_config, pp=pp_info, max_seq_len=max_seq_len, fp32_decoder=fp32_decoder, **options
    )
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


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    """Reject duplicate index entries before the JSON decoder can discard one."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in checkpoint index")
    return result


def _checkpoint_files(folder: Path, config: ModelConfig) -> dict[Path, set[str] | None]:
    """Expected keys per file. Check each header while the loader has the shard open."""
    files = sorted(folder.glob("*.safetensors"))
    if not config.is_qwen3_5:
        # Mistral's consolidated.safetensors repeats weights under other names.
        return {f: None for f in files if not f.name.startswith("consolidated")}

    index = folder / "model.safetensors.index.json"
    if not index.exists():
        if len(files) != 1:
            raise ValueError("Expected a single safetensors file or a checkpoint index")
        return {files[0]: None}
    data = json.loads(index.read_text(), object_pairs_hook=_unique_keys)
    weights = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(weights, dict) or not all(isinstance(v, str) for v in weights.values()):
        raise ValueError("Invalid weight_map in checkpoint index")
    if not weights or set(weights.values()) != {file.name for file in files}:
        raise ValueError("Checkpoint shards do not match the checkpoint index")
    return {f: {k for k, name in weights.items() if name == f.name} for f in files}


def _checkpoint_key(name: str, config: ModelConfig) -> str | None:
    """Keep Qwen's vision tower and normalize its nested language model keys."""
    if config.is_qwen3_5:
        if name.startswith("mtp."):
            return None
        if name.startswith("model.visual.") or name == "lm_head.weight":
            return name
        if not name.startswith("model.language_model."):
            raise KeyError(f"Unexpected Qwen checkpoint tensor {name}")
        return "model." + name.removeprefix("model.language_model.")
    if name.startswith(("vision_tower.", "multi_modal_projector.")):
        return None
    return name.removeprefix("language_model.")


def load_weights(model: nn.Module, model_path: str, config: ModelConfig, pp: DistributedInfo):
    """Copy each checkpoint tensor's shard into its parameter, then check none was missed."""
    files = _checkpoint_files(Path(download_hf_weight(model_path)), config)
    params = dict(model.named_parameters())
    written, seen = dict.fromkeys(params, 0), set()
    device = str(next(model.parameters()).device)
    for file in tqdm(files, desc="Loading weights", disable=not get_world_info().is_primary()):
        with safetensors.safe_open(file, framework="pt", device=device) as f:
            if files[file] is not None and files[file] != set(f.keys()):
                raise ValueError(f"{file.name} disagrees with index")
            for name in f.keys():
                key = _checkpoint_key(name, config)
                if key is None:  # Skip unsupported towers without fetching their payloads.
                    continue
                key = _stage_key(key, config, pp)
                if key is None:
                    continue
                target, shard = (key, None) if config.is_qwen3_5 else _packed_target(key)
                if target not in params:
                    raise KeyError(f"Checkpoint tensor {name} has no parameter {target}")
                # A repeated slice could stand in for a missing one of equal size.
                if (target, shard) in seen:
                    raise ValueError(f"Checkpoint tensor {name} is loaded twice")
                seen.add((target, shard))
                loader = getattr(params[target], "weight_loader", load_whole)
                if config.is_qwen3_5 and f.get_slice(name).get_dtype() not in ("BF16", "F32"):
                    raise ValueError(f"Expected a BF16 or F32 checkpoint tensor for {name}")
                try:
                    written[target] += loader(params[target], f.get_tensor(name), shard)
                except ValueError as error:
                    raise ValueError(f"{name}: {error}") from error
    missing = [name for name, param in params.items() if written[name] != param.numel()]
    if missing:
        raise ValueError(f"Checkpoint did not fill {len(missing)} parameters, e.g. {missing[:3]}")
