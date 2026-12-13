"""Gated DeltaNet, the linear-attention branch of the Qwen3.5 text decoder.

After a prefix each layer remembers the last three raw QKV projections and
one matrix per value head. The matrix learns a mapping from keys to values.
At each token we decay it, predict the value for this key, write a fraction
of the prediction error, then read the updated matrix with the query.

Start at apply_delta_rule for the equations. Flash Linear Attention (FLA) computes
them on the GPU. nanosgl owns the request slots and the boundaries between chunks.

T counts packed token rows. Hk and Hv count local key and value heads.
Dk and Dv are their head widths. Q and K have the same shape.
"""

from __future__ import annotations

from functools import partial

import torch
import triton
import triton.language as tl
from nanosgl.config import ModelConfig
from nanosgl.core import Batch
from nanosgl.distributed import get_tp_info
from nanosgl.model import (
    ColumnParallelLinear,
    GatheredLinear,
    apply_per_request,
    load_shard,
)
from nanosgl.utils import div_even
from torch import nn
from torch.nn import functional as F


def _get_local_head_counts(config: ModelConfig) -> tuple[int, int]:
    """TP cuts whole groups of one query/key head and its associated value heads."""
    tp = get_tp_info().size
    return div_even(config.linear_num_key_heads, tp), div_even(config.linear_num_value_heads, tp)


class RecurrentStatePool:
    """One slot per live request on this pipeline stage, indexed by its table row."""

    def __init__(self, config: ModelConfig, num_layers: int, num_slots: int, device, dtype):
        """Allocate only local heads. Fresh requests ignore old data in both arrays."""
        key_heads, value_heads = _get_local_head_counts(config)
        key_head_dim, value_head_dim = config.linear_key_head_dim, config.linear_value_head_dim
        channels = 2 * key_heads * key_head_dim + value_heads * value_head_dim
        self.conv = torch.empty(
            num_layers,
            num_slots,
            channels,
            config.linear_conv_kernel_dim - 1,
            device=device,
            dtype=dtype,
        )
        self.ssm = torch.empty(
            num_layers,
            num_slots,
            value_heads,
            key_head_dim,
            value_head_dim,
            device=device,
            dtype=torch.float32,
        )


class GatedDeltaNet(nn.Module):
    """A causal convolution and gated delta rule in place of full self-attention."""

    def __init__(self, config: ModelConfig, layer_id: int):
        """Keep the checkpoint's projections separate and shard complete head groups."""
        super().__init__()
        self.layer_id = layer_id  # Compact index among this stage's linear layers.
        key_heads, value_heads = _get_local_head_counts(config)
        key_head_dim, value_head_dim = config.linear_key_head_dim, config.linear_value_head_dim
        key_width = key_heads * key_head_dim
        value_width = value_heads * value_head_dim
        self.qkv_widths = (key_width, key_width, value_width)
        channels, hidden = sum(self.qkv_widths), config.hidden_size
        self.in_proj_qkv = ColumnParallelLinear(hidden, channels)
        self.conv1d = nn.Conv1d(
            channels, channels, config.linear_conv_kernel_dim, groups=channels, bias=False
        )
        self.in_proj_qkv.weight.weight_loader = self.conv1d.weight.weight_loader = self._load_qkv
        self.in_proj_z = ColumnParallelLinear(hidden, value_width)
        self.in_proj_b = ColumnParallelLinear(hidden, value_heads)
        self.in_proj_a = ColumnParallelLinear(hidden, value_heads)
        self.A_log = nn.Parameter(torch.empty(value_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(value_heads))
        self.A_log.weight_loader = self.dt_bias.weight_loader = partial(
            load_shard, tp=get_tp_info()
        )
        self.norm = nn.RMSNorm(value_head_dim, config.rms_norm_eps)
        self.out_proj = GatheredLinear(config.linear_num_value_heads * value_head_dim, hidden)

    def _load_qkv(self, parameter: nn.Parameter, value: torch.Tensor, projection=None) -> int:
        """Both projection and convolution store all Q, then all K, then all V."""
        tp = get_tp_info()
        expected_shape = (parameter.shape[0] * tp.size, *parameter.shape[1:])
        if value.shape != expected_shape:
            raise ValueError(f"checkpoint shape {tuple(value.shape)} != {expected_shape}")
        # Split first so each rank takes its share of all three projections.
        # With two ranks, [Q0 Q1 K0 K1 V0 V1] gives rank 1 [Q1 K1 V1].
        projections = value.split([size * tp.size for size in self.qkv_widths])
        return sum(
            load_shard(destination, source, projection, tp=tp)
            for destination, source in zip(parameter.split(self.qkv_widths), projections)
        )

    def forward(self, x: torch.Tensor, batch: Batch, lengths=None) -> torch.Tensor:
        """Update this layer's slots in place and return the projected [T, hidden] branch."""
        history = batch.state_pool.conv[self.layer_id]  # [slots, QKV channels, 3]
        state = batch.state_pool.ssm[self.layer_id]  # [slots, Hv, Dk, Dv]
        # The two narrow projections (48 outputs on 27B) can use a different
        # BF16 reduction for a chunk. Give them the original matrix height.
        # Discard the extra rows before any token can affect recurrent state.
        prompt_length = batch.split_prompt_len
        gate_inputs = x
        if prompt_length > len(x) and x.dtype == torch.bfloat16:
            gate_inputs = F.pad(x, (0, 0, 0, prompt_length - len(x)))
        # Each [T, Hv] gate has one scalar per token and value head.
        # A_log and dt_bias [Hv] broadcast across tokens. Keep log decay in FP32.
        a = apply_per_request(self.in_proj_a, gate_inputs, lengths)[: len(x)].float()
        dt = F.softplus(a + self.dt_bias.float())
        log_decay = -self.A_log.exp() * dt
        # Match the native checkpoint computation: sigmoid rounds to the model dtype.
        beta = apply_per_request(self.in_proj_b, gate_inputs, lengths)[: len(x)].sigmoid()
        del gate_inputs
        recurrent_output = apply_gated_delta(
            apply_per_request(self.in_proj_qkv, x, lengths),
            self.conv1d.weight,
            log_decay,
            beta,
            history,
            state,
            batch,
            self.out_proj.tp_size,
        )
        # Restore extra prefill rows only after the recurrence has advanced real tokens.
        padding_rows = len(x) - len(recurrent_output)
        if padding_rows > 0:
            recurrent_output = F.pad(recurrent_output, (0, 0, 0, 0, 0, padding_rows))
        # The output gate z has one value per feature. Normalize each head
        # separately in [T, Hv, Dv], then join the heads into [T, Hv * Dv].
        z = apply_per_request(self.in_proj_z, x, lengths).view_as(recurrent_output)
        gated = self._normalize_and_gate(recurrent_output, z)
        return apply_per_request(self.out_proj, gated.flatten(1), lengths)

    def _normalize_and_gate(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """GDN uses a plain scale per value feature and a SiLU gate after normalization."""
        # Each [T, Hv, Dv] head gets its own RMS [T, Hv, 1]. Transformers
        # rounds the normalized values before applying the shared [Dv] scale.
        values = x.float()
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.norm.eps)
        return (self.norm.weight * normalized.to(x.dtype) * F.silu(z.float())).to(x.dtype)


def apply_delta_rule(q, k, v, g, beta, state, split_prompt_len=0, tp_size=1):
    """Use FLA for BF16 on CUDA and the explicit recurrence for FP32 or CPU.

    For B sequences of length L, q and k are [B, L, Hk, Dk]. The values v and
    outputs are [B, L, Hv, Dv]. Log decay g and update weight beta are [B, L, Hv].
    The state [B, Hv, Dk, Dv] holds one key-to-value matrix per value head.
    """
    if q.is_cuda and q.dtype == torch.bfloat16:
        from fla.ops.gated_delta_rule import (
            chunk_gated_delta_rule,
            fused_recurrent_gated_delta_rule,
        )

        decoding = not split_prompt_len and q.size(1) == 1 and state is not None
        rule = fused_recurrent_gated_delta_rule if decoding else chunk_gated_delta_rule
        # FLA tunes the prefill reduction using the number of heads. Preserve
        # that count even with TP. Heads never interact, so the extra heads
        # can be zero and only the local heads enter the state pool.
        local_value_heads = v.size(2)
        value_padding = 0 if decoding else local_value_heads * (tp_size - 1)
        if value_padding:
            # F.pad counts axes from the right. The head axis is second to
            # last in q/k/v, last in the gates and third to last in state.
            key_padding = q.size(2) * (tp_size - 1)
            q = F.pad(q, (0, 0, 0, key_padding))
            k = F.pad(k, (0, 0, 0, key_padding))
            v = F.pad(v, (0, 0, 0, value_padding))
            g, beta = (F.pad(gate, (0, value_padding)) for gate in (g, beta))
            if state is not None:
                state = F.pad(state, (0, 0, 0, 0, 0, value_padding))
        output, final_state = rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            initial_state=state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        if value_padding:
            return output[:, :, :local_value_heads], final_state[:, :local_value_heads]
        return output, final_state

    def normalize_and_expand_heads(x):
        """Normalize over Dk, then pair each query or key with its value heads."""
        unit = x.float() * torch.rsqrt(x.float().square().sum(-1, keepdim=True) + 1e-6)
        # Qwen3.8 uses three consecutive value heads per key. FLA does this internally.
        return unit.repeat_interleave(v.size(2) // x.size(2), dim=2)

    if state is None:
        state = q.new_zeros(len(q), v.size(2), q.size(3), v.size(3), dtype=torch.float32)
    queries = normalize_and_expand_heads(q) * q.size(-1) ** -0.5
    keys = normalize_and_expand_heads(k)
    outputs = []
    for t in range(q.size(1)):
        # One decay factor [B, Hv, 1, 1] scales each entire matrix.
        state = state * g[:, t, :, None, None].exp()
        key = keys[:, t, :, :, None]  # [B, Hv, Dk, 1]
        prediction = (state * key).sum(-2)  # Sum over Dk to read [B, Hv, Dv].
        error = beta[:, t, :, None] * (v[:, t].float() - prediction)
        # Write the outer product [Dk, 1] * [1, Dv], then read with the query.
        state = state + key * error.unsqueeze(-2)
        outputs.append((state * queries[:, t, :, :, None]).sum(-2))
    return torch.stack(outputs, 1).to(q.dtype), state


def apply_gated_delta(packed_qkv, conv_weight, g, beta, history, state, batch: Batch, tp_size=1):
    """Map packed [T, Q+K+V] to [T, Hv, Dv] without mixing request histories."""
    _, value_heads, key_head_dim, value_head_dim = state.shape
    value_width = value_heads * value_head_dim
    key_width = (packed_qkv.size(-1) - value_width) // 2

    def advance(inputs, log_decay, update_weight, previous_history, previous_state):
        """Process [B, L, channels], returning output and both new states."""
        # Conv1d slides over the last axis. Three previous raw rows let the
        # width-four filter produce L outputs, even for a single decode token.
        channels_first = inputs.transpose(1, 2)  # [B, channels, L]
        window = (
            F.pad(channels_first, (3, 0))
            if previous_history is None
            else torch.cat([previous_history, channels_first], -1)
        )
        # One group per channel keeps the filters independent. Restore token order
        # before splitting the packed channels and exposing each head dimension.
        convolved_qkv = F.silu(F.conv1d(window, conv_weight, groups=window.size(1))).transpose(1, 2)
        q, k, v = convolved_qkv.split((key_width, key_width, value_width), -1)
        output, next_state = apply_delta_rule(
            q.unflatten(-1, (-1, key_head_dim)),
            k.unflatten(-1, (-1, key_head_dim)),
            v.unflatten(-1, (value_heads, value_head_dim)),
            log_decay,
            update_weight,
            previous_state,
            batch.split_prompt_len,
            tp_size,
        )
        return output, window[:, :, -3:], next_state

    if batch.is_prefill:
        # Prefill processes one prompt slice at a time as [1, L, channels].
        # A reused slot starts fresh unless this chunk continues its own prompt.
        outputs = []
        for slot, rows, resume in batch.prefill_chunks:
            slot_slice = slice(slot, slot + 1)
            output, next_history, next_state = advance(
                packed_qkv[None, rows],
                g[None, rows],
                beta[None, rows],
                history[slot_slice] if resume else None,
                state[slot_slice] if resume else None,
            )
            history[slot_slice], state[slot_slice] = next_history, next_state
            outputs.append(output[0])
        return torch.cat(outputs)

    # Decode processes one token per request as [B, 1, channels]. The
    # graph always reads slots from the same address, but their owners change.
    slots = batch.request_rows
    output, next_history, next_state = advance(
        packed_qkv[:, None],
        g[:, None],
        beta[:, None],
        copy_state_rows(history, slots),
        copy_state_rows(state, slots),
    )
    copy_state_rows(history, slots, update=next_history)
    copy_state_rows(state, slots, update=next_state)
    # Drop the length-one axis. Broadcast the [B, 1, 1] padding mask
    # over every head and feature of the [B, Hv, Dv] decode result.
    return output[:, 0].masked_fill((slots < 0)[:, None, None], 0)


def copy_state_rows(pool, slots, update=None):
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
    pool_ptr = Pool + slot * width + col
    batch_ptr = Rows + row * width + col
    if write:
        tl.store(pool_ptr, tl.load(batch_ptr, valid, 0.0), valid)
    else:
        tl.store(batch_ptr, tl.load(pool_ptr, valid, 0.0), col < width)
