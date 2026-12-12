"""Gated DeltaNet, the linear-attention branch of the Qwen3.5 text decoder.

After a prefix each layer remembers the last three raw QKV projections and
one matrix per value head. The matrix learns a mapping from keys to values.
At each token we decay it, predict the value for this key, write a fraction
of the prediction error, then read the updated matrix with the query.

Start at delta_rule for the equations. Flash Linear Attention (FLA) computes
them on the GPU. Nano owns the request slots and the boundaries between chunks.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from nanosgl.config import ModelConfig
from nanosgl.core import Batch
from nanosgl.distributed import get_tp_info
from nanosgl.model import (
    RowParallelLinear,
    column_linear,
    copy_into,
    load_output_shard,
    per_request,
)
from nanosgl.utils import div_even
from torch import nn
from torch.nn import functional as F


def _local_heads(config: ModelConfig) -> tuple[int, int]:
    """TP cuts whole groups of one query/key head and its associated value heads."""
    tp = get_tp_info().size
    return div_even(config.linear_num_key_heads, tp), div_even(config.linear_num_value_heads, tp)


class RecurrentStatePool:
    """One slot per live request on this pipeline stage, indexed by its table row."""

    def __init__(self, config: ModelConfig, num_layers: int, num_slots: int, device, dtype):
        """Allocate only local heads. Fresh requests ignore old data in both arrays."""
        hk, hv = _local_heads(config)
        dk, dv = config.linear_key_head_dim, config.linear_value_head_dim
        channels = 2 * hk * dk + hv * dv
        self.conv = torch.empty(
            num_layers,
            num_slots,
            channels,
            config.linear_conv_kernel_dim - 1,
            device=device,
            dtype=dtype,
        )
        self.ssm = torch.empty(
            num_layers, num_slots, hv, dk, dv, device=device, dtype=torch.float32
        )


class RMSNormGated(nn.Module):
    """GDN uses a plain scale per value feature and a SiLU gate after normalization."""

    def __init__(self, size: int, eps: float):
        """One shared scale vector for every value head."""
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size))
        self.eps = eps

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Normalize in FP32, round to the model dtype, then scale and apply the SiLU gate."""
        # HF rounds the normalized value before multiplying the plain scale.
        norm = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return (self.weight * norm.to(x.dtype) * F.silu(z.float())).to(x.dtype)


class GatedDeltaNet(nn.Module):
    """A causal convolution and gated delta rule in place of full self-attention."""

    def __init__(self, config: ModelConfig, layer_id: int):
        """Keep the checkpoint's projections separate and shard complete head groups."""
        super().__init__()
        self.layer_id = layer_id  # Compact index among this stage's linear layers.
        hk, hv = _local_heads(config)
        dk, dv = config.linear_key_head_dim, config.linear_value_head_dim
        self.widths = (hk * dk, hk * dk, hv * dv)
        channels, hidden = sum(self.widths), config.hidden_size
        self.in_proj_qkv = nn.Linear(hidden, channels, bias=False)
        self.conv1d = nn.Conv1d(
            channels, channels, config.linear_conv_kernel_dim, groups=channels, bias=False
        )
        self.in_proj_qkv.weight.weight_loader = self.conv1d.weight.weight_loader = self._load_qkv
        self.in_proj_z = column_linear(hidden, hv * dv)
        self.in_proj_b = column_linear(hidden, hv)
        self.in_proj_a = column_linear(hidden, hv)
        self.A_log = nn.Parameter(torch.empty(hv, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(hv))
        self.A_log.weight_loader = self.dt_bias.weight_loader = load_output_shard
        self.norm = RMSNormGated(dv, config.rms_norm_eps)
        self.out_proj = RowParallelLinear(config.linear_num_value_heads * dv, hidden)

    def _load_qkv(self, param: nn.Parameter, value: torch.Tensor, shard=None) -> int:
        """Both projection and convolution store all Q, then all K, then all V."""
        tp = get_tp_info()
        expected = (param.shape[0] * tp.size, *param.shape[1:])
        if value.shape != expected:
            raise ValueError(f"checkpoint shape {tuple(value.shape)} != {expected}")
        parts = value.split([size * tp.size for size in self.widths])
        return sum(
            copy_into(dst, src, tp) for dst, src in zip(param.data.split(self.widths), parts)
        )

    def forward(self, x: torch.Tensor, batch: Batch, lengths=None) -> torch.Tensor:
        """Update this layer's slots in place and return the projected [T, hidden] branch."""
        history = batch.state_pool.conv[self.layer_id]
        state = batch.state_pool.ssm[self.layer_id]
        # A_log can be BF16 on disk. Keep log decay in FP32.
        dt = F.softplus(per_request(self.in_proj_a, x, lengths).float() + self.dt_bias.float())
        g = -self.A_log.exp() * dt
        # Match the native checkpoint computation: sigmoid rounds to the model dtype.
        beta = per_request(self.in_proj_b, x, lengths).sigmoid()
        y = gated_delta(
            per_request(self.in_proj_qkv, x, lengths),
            self.conv1d.weight,
            g,
            beta,
            history,
            state,
            batch.linear_metadata,
        )
        # The recurrence visits only the real token slices. Restore the
        # projection width without ever advancing the state for padding.
        if len(y) < len(x):
            y = F.pad(y, (0, 0, 0, 0, 0, len(x) - len(y)))
        z = per_request(self.in_proj_z, x, lengths).view_as(y)
        return per_request(self.out_proj, self.norm(y, z).flatten(1), lengths)


def delta_rule(q, k, v, g, beta, state):
    """Use FLA for BF16 on CUDA and the explicit recurrence for FP32 or CPU.

    Each matrix [Dk, Dv] maps a key to a prediction. A rank-one correction
    writes the error along that key. Query the matrix *after* the write.
    """
    if q.is_cuda and q.dtype == torch.bfloat16:
        from fla.ops.gated_delta_rule import (
            chunk_gated_delta_rule,
            fused_recurrent_gated_delta_rule,
        )

        rule = (
            fused_recurrent_gated_delta_rule
            if q.size(1) == 1 and state is not None
            else chunk_gated_delta_rule
        )
        return rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            initial_state=state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )

    def normalize(x):
        """Q and K are unit vectors up to the small stabilizer."""
        return x.float() * torch.rsqrt(x.float().square().sum(-1, keepdim=True) + 1e-6)

    if state is None:
        state = q.new_zeros(len(q), q.size(2), q.size(3), v.size(3), dtype=torch.float32)
    queries, keys = normalize(q) * q.size(-1) ** -0.5, normalize(k)
    outputs = []
    for t in range(q.size(1)):
        state = state * g[:, t, :, None, None].exp()
        key = keys[:, t, :, :, None]
        prediction = (state * key).sum(-2)
        error = beta[:, t, :, None] * (v[:, t].float() - prediction)
        state = state + key * error.unsqueeze(-2)
        outputs.append((state * queries[:, t, :, :, None]).sum(-2))
    return torch.stack(outputs, 1).to(q.dtype), state


def gated_delta(raw, weight, g, beta, history, state, meta):
    """Map packed [T, Q+K+V] to [T, Hv, Dv] without mixing request histories."""
    _, hv, dk, dv = state.shape
    hk = (raw.size(-1) - hv * dv) // (2 * dk)

    def advance(inputs, gates, strengths, past, matrix):
        """Process [batch, length, channels], returning output and both new states."""
        x = inputs.transpose(1, 2)
        window = F.pad(x, (3, 0)) if past is None else torch.cat([past, x], -1)
        # A depthwise kernel uses the last three unactivated inputs plus this token.
        conv = F.silu(F.conv1d(window, weight, groups=window.size(1))).transpose(1, 2)
        q, k, v = conv.split((hk * dk, hk * dk, hv * dv), -1)
        # Grouped values: e.g. K0 addresses V0,V1,V2 and K1 addresses V3,V4,V5.
        q = q.unflatten(-1, (hk, dk)).repeat_interleave(hv // hk, dim=2)
        k = k.unflatten(-1, (hk, dk)).repeat_interleave(hv // hk, dim=2)
        y, matrix = delta_rule(q, k, v.unflatten(-1, (hv, dv)), gates, strengths, matrix)
        return y, window[:, :, -3:], matrix

    if meta.prefill is not None:
        # Each prompt has its own length, convolution history and recurrent matrix.
        outputs = []
        for slot, rows, resume in meta.prefill:
            one = slice(slot, slot + 1)
            y, conv, matrix = advance(
                raw[None, rows],
                g[None, rows],
                beta[None, rows],
                history[one] if resume else None,
                state[one] if resume else None,
            )
            history[one], state[one] = conv, matrix
            outputs.append(y[0])
        return torch.cat(outputs)

    # Decode is rectangular: one column of tokens for all live requests. The
    # graph always reads slots from the same address, but their owners change.
    slots = meta.slots
    y, conv, matrix = advance(
        raw[:, None],
        g[:, None],
        beta[:, None],
        slot_rows(history, slots),
        slot_rows(state, slots),
    )
    slot_rows(history, slots, conv)
    slot_rows(state, slots, matrix)
    return y[:, 0].masked_fill((slots < 0)[:, None, None], 0)


def slot_rows(pool, slots, update=None):
    """Gather live states, or scatter their updates, ignoring graph padding in both directions.

    Boolean indexing changes shape with the number of live rows. Only this copy
    needs a custom GPU kernel so graph replay can change that count at runtime.
    """
    write = update is not None
    rows = update.contiguous() if write else pool.new_empty(len(slots), *pool.shape[1:])
    if pool.is_cuda:
        width = rows[0].numel()
        _copy_rows[(len(slots), triton.cdiv(width, 1024))](pool, rows, slots, width, 1024, write)
    else:
        live = slots >= 0
        if write:
            pool[slots[live].long()] = rows[live]
        else:
            rows.zero_()
            rows[live] = pool[slots[live].long()]
    return rows


@triton.jit
def _copy_rows(Pool, Rows, Slots, width: tl.constexpr, block: tl.constexpr, write: tl.constexpr):
    """A negative slot reads zeros and writes nothing, even during graph capture."""
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + row).to(tl.int64)
    col = tl.program_id(1) * block + tl.arange(0, block)
    valid = (slot >= 0) & (col < width)
    source = Pool + slot * width + col
    batch = Rows + row * width + col
    if write:
        tl.store(source, tl.load(batch, valid, 0.0), valid)
    else:
        tl.store(batch, tl.load(source, valid, 0.0), col < width)
