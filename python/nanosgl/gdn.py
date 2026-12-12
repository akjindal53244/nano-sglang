"""Gated DeltaNet, the linear-attention branch of the Qwen3.5 text decoder.

After a prefix each layer remembers the last three raw QKV projections and
one matrix per value head. The matrix learns a mapping from keys to values.
At each token we decay it, predict the value for this key, write a fraction
of the prediction error, then read the updated matrix with the query.

The CPU version below spells out the recurrence. The two Triton kernels use
the same algorithm for both ragged prefill and one-token decode.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from nanosgl.config import ModelConfig
from nanosgl.core import Batch, LinearMetadata
from nanosgl.distributed import get_tp_info
from nanosgl.model import RowParallelLinear, copy_into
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


def _load_heads(param: nn.Parameter, value: torch.Tensor, shard=None) -> int:
    """Z, B, A, dt_bias and A_log all split by value head."""
    return copy_into(param.data, value, get_tp_info())


class RMSNormGated(nn.Module):
    """GDN uses a plain scale per value feature and a SiLU gate after normalization."""

    def __init__(self, size: int, eps: float):
        """One shared scale vector for every value head."""
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size))
        self.eps = eps

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Normalize and gate in FP32, then cast once before the output projection."""
        normalized = F.rms_norm(x.float(), self.weight.shape, self.weight.float(), self.eps)
        return (normalized * F.silu(z.float())).to(x.dtype)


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
        self.in_proj_z = nn.Linear(hidden, hv * dv, bias=False)
        self.in_proj_b = nn.Linear(hidden, hv, bias=False)
        self.in_proj_a = nn.Linear(hidden, hv, bias=False)
        self.A_log = nn.Parameter(torch.empty(hv, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(hv))
        for proj in (self.in_proj_z, self.in_proj_b, self.in_proj_a):
            proj.weight.weight_loader = _load_heads
        self.A_log.weight_loader = self.dt_bias.weight_loader = _load_heads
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

    def forward(self, x: torch.Tensor, batch: Batch) -> torch.Tensor:
        """Update this layer's slots in place and return the projected [T, hidden] branch."""
        history = batch.state_pool.conv[self.layer_id]
        state = batch.state_pool.ssm[self.layer_id]
        # A_log can be BF16 on disk. The parameter and both gates stay FP32.
        dt = F.softplus(self.in_proj_a(x).float() + self.dt_bias.float())
        decay = torch.exp(-self.A_log.exp() * dt)
        beta = torch.sigmoid(self.in_proj_b(x).float())
        y = gated_delta(
            self.in_proj_qkv(x),
            self.conv1d.weight,
            decay,
            beta,
            history,
            state,
            batch.linear_metadata,
        )
        z = self.in_proj_z(x).view_as(y)
        return self.out_proj(self.norm(y, z).flatten(1))


def gated_delta(
    raw: torch.Tensor,
    weight: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    history: torch.Tensor,
    state: torch.Tensor,
    meta: LinearMetadata,
) -> torch.Tensor:
    """[T, Q+K+V] -> [T, Hv, Dv]. Each sequence advances exactly one distinct slot."""
    _, hv, dk, dv = state.shape
    hk = (raw.shape[1] - hv * dv) // (2 * dk)
    y = raw.new_empty(len(raw), hv, dv)
    if not raw.is_cuda:
        _torch_delta(raw, weight, decay, beta, history, state, meta, hk, y)
        return y

    qkv = torch.empty_like(raw)
    rows = len(meta.slots)
    args = meta.slots, meta.cu_seqlens, meta.has_initial_state
    channels = raw.shape[1]
    _conv[(triton.cdiv(channels, 64), rows)](
        raw, weight, history, qkv, *args, channels, 64, num_warps=1
    )
    tile = min(dv, 8)  # Each program keeps Dk x tile FP32 values in registers.
    _delta[(dv // tile, hv, rows)](
        qkv, decay, beta, state, y, *args, hk, hv, dk, dv, tile, num_warps=1
    )
    return y


def _torch_delta(raw, weight, decay, beta, history, state, meta, hk, y):
    """CPU reference. Repeat Q and K to give every value head its own copy."""
    _, hv, dk, dv = state.shape
    for row, slot in enumerate(meta.slots.tolist()):
        if slot < 0:  # Only decode is padded.
            y[row].zero_()
            continue
        if meta.cu_seqlens is None:
            start, end, resume = row, row + 1, True
        else:
            start, end = meta.cu_seqlens[row : row + 2].tolist()
            resume = meta.has_initial_state[row]
        if not resume:
            history[slot].zero_()
            state[slot].zero_()
        window = torch.cat([history[slot], raw[start:end].T], dim=1)
        history[slot].copy_(window[:, -3:])
        conv = (window.float().unfold(1, 4, 1) * weight.float()).sum(-1)
        qkv = F.silu(conv).T.to(raw.dtype).float()
        q, k, v = qkv.split([hk * dk, hk * dk, hv * dv], dim=1)

        def normalize(x):
            """L2-normalize each query/key head and expand its value group."""
            x = x.reshape(-1, hk, dk)
            x = x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
            return x.repeat_interleave(hv // hk, dim=1)

        q, k, v = normalize(q) * dk**-0.5, normalize(k), v.reshape(-1, hv, dv)
        s = state[slot]  # [Hv, Dk, Dv]
        for i, t in enumerate(range(start, end)):
            s.mul_(decay[t, :, None, None])
            prediction = (s * k[i, :, :, None]).sum(1)
            correction = beta[t, :, None] * (v[i] - prediction)
            s.add_(k[i, :, :, None] * correction[:, None, :])
            y[t] = (s * q[i, :, :, None]).sum(1)


@triton.jit
def _sequence(row, Starts, Resume):
    """Decode has one token per row. Prefill may start or continue a request."""
    if Starts is None:
        return row, row + 1, True
    else:
        return tl.load(Starts + row), tl.load(Starts + row + 1), tl.load(Resume + row)


@triton.jit
def _conv(Raw, Weight, History, QKV, Slots, Starts, Resume, C: tl.constexpr, BLOCK: tl.constexpr):
    """One program owns a sequence's channels for all steps, including the history write."""
    row = tl.program_id(1)
    slot = tl.load(Slots + row)
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = c < C
    if slot < 0:
        tl.store(QKV + row * C + c, 0.0, valid)
        return
    start, end, resume = _sequence(row, Starts, Resume)
    old = History + (slot * C + c) * 3
    a = tl.load(old, valid & resume, 0.0).to(tl.float32)
    b = tl.load(old + 1, valid & resume, 0.0).to(tl.float32)
    d = tl.load(old + 2, valid & resume, 0.0).to(tl.float32)
    w0 = tl.load(Weight + c * 4, valid, 0.0).to(tl.float32)
    w1 = tl.load(Weight + c * 4 + 1, valid, 0.0).to(tl.float32)
    w2 = tl.load(Weight + c * 4 + 2, valid, 0.0).to(tl.float32)
    w3 = tl.load(Weight + c * 4 + 3, valid, 0.0).to(tl.float32)
    for t in range(start, end):
        x = tl.load(Raw + t * C + c, valid, 0.0).to(tl.float32)
        value = a * w0 + b * w1 + d * w2 + x * w3
        tl.store(QKV + t * C + c, value * tl.sigmoid(value), valid)
        a, b, d = b, d, x
    tl.store(old, a, valid)
    tl.store(old + 1, b, valid)
    tl.store(old + 2, d, valid)


@triton.jit
def _delta(
    QKV,
    Decay,
    Beta,
    State,
    Y,
    Slots,
    Starts,
    Resume,
    HK: tl.constexpr,
    HV: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    TILE: tl.constexpr,
):
    """One program owns a disjoint tile of columns and all key rows of a head's matrix."""
    head, row = tl.program_id(1), tl.program_id(2)
    slot = tl.load(Slots + row)
    cols = tl.program_id(0) * TILE + tl.arange(0, TILE)
    if slot < 0:  # Guard before forming any state pointer, even under graph capture.
        tl.store(Y + (row * HV + head) * DV + cols, 0.0)
        return
    start, end, resume = _sequence(row, Starts, Resume)
    keys = tl.arange(0, DK)
    base = (slot * HV + head) * DK * DV
    ptr = State + base + keys[:, None] * DV + cols[None, :]
    s = tl.load(ptr, mask=resume, other=0.0)
    qk = head // (HV // HK) * DK + keys
    for t in range(start, end):
        token = QKV + t * (2 * HK * DK + HV * DV)
        q = tl.load(token + qk).to(tl.float32)
        k = tl.load(token + HK * DK + qk).to(tl.float32)
        v = tl.load(token + 2 * HK * DK + head * DV + cols).to(tl.float32)
        q = q * tl.rsqrt(tl.sum(q * q, 0) + 1e-6) * (DK**-0.5)
        k = k * tl.rsqrt(tl.sum(k * k, 0) + 1e-6)
        s = s * tl.load(Decay + t * HV + head)
        prediction = tl.sum(s * k[:, None], 0)
        correction = tl.load(Beta + t * HV + head) * (v - prediction)
        s = s + k[:, None] * correction[None, :]
        output = tl.sum(s * q[:, None], 0)
        tl.store(Y + (t * HV + head) * DV + cols, output)
    tl.store(ptr, s)
