"""Gated DeltaNet math, rank-local weights and request isolation."""

from types import SimpleNamespace

import pytest
import torch
from nanosgl.core import LinearMetadata
from nanosgl.distributed import DistributedInfo
from nanosgl.gdn import GatedDeltaNet, RecurrentStatePool, gated_delta
from nanosgl.model import load_whole
from nanosgl.utils import torch_dtype
from torch.nn import functional as F

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
CONFIG = SimpleNamespace(
    hidden_size=32,
    linear_num_key_heads=4,
    linear_num_value_heads=12,
    linear_key_head_dim=16,
    linear_value_head_dim=32,
    linear_conv_kernel_dim=4,
    rms_norm_eps=1e-6,
)


def metadata(slots, starts=None, resume=None, device="cpu"):
    """Decode has one token per row, prefill has explicit ranges and continuation flags."""
    return LinearMetadata(
        slots=torch.tensor(slots, dtype=torch.int32, device=device),
        cu_seqlens=None if starts is None else torch.tensor(starts, device=device),
        has_initial_state=None if resume is None else torch.tensor(resume, device=device),
    )


def test_state_budget(monkeypatch):
    """Shape the complete 27B pool without allocating its 4.6 GiB in CPU CI."""
    monkeypatch.setattr("nanosgl.distributed._TP_INFO", DistributedInfo(0, 1))
    config = SimpleNamespace(
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    pool = RecurrentStatePool(config, 48, 32, "meta", torch.bfloat16)
    assert pool.conv.shape == (48, 32, 10240, 3)
    assert pool.ssm.shape == (48, 32, 48, 128, 128)
    assert pool.conv.dtype == torch.bfloat16
    assert pool.ssm.dtype == torch.float32
    assert (pool.conv.nbytes + pool.ssm.nbytes) // 32 == 153944064


def test_gates_stay_fp32(monkeypatch):
    """A projected logit of 0.25 has a sigmoid that BF16 cannot represent exactly."""
    monkeypatch.setattr("nanosgl.distributed._TP_INFO", DistributedInfo(0, 1))
    with torch_dtype(torch.bfloat16):
        layer = GatedDeltaNet(CONFIG, 0).requires_grad_(False)
    layer.in_proj_b.weight.fill_(0.25)
    layer.in_proj_a.weight.fill_(0.125)
    layer.A_log.fill_(0)
    layer.dt_bias.fill_(0.125)
    layer.norm.weight.fill_(1)
    pool = RecurrentStatePool(CONFIG, 1, 1, "cpu", torch.bfloat16)
    batch = SimpleNamespace(state_pool=pool, linear_metadata=metadata([0], [0, 1], [False]))
    x = torch.zeros(1, 32, dtype=torch.bfloat16)
    x[0, 0] = 1

    def inspect(raw, weight, decay, beta, history, state, meta):
        """Observe both gates at the interface to the recurrence."""
        ref = torch.full((1, 12), 0.25, dtype=torch.float32)
        torch.testing.assert_close(decay, torch.exp(-F.softplus(ref)))
        torch.testing.assert_close(beta, ref.sigmoid())
        assert not torch.equal(beta, beta.bfloat16().float())
        return raw.new_zeros(1, 12, 32)

    monkeypatch.setattr("nanosgl.gdn.gated_delta", inspect)
    assert layer(x, batch).dtype == torch.bfloat16


@pytest.mark.parametrize("size", [2, 4])
def test_tensor_parallel_shards(monkeypatch, size):
    """Both QKV tensors need three slices. Every other tensor has a single shard or replica."""
    monkeypatch.setattr("nanosgl.distributed._TP_INFO", DistributedInfo(0, 1))
    whole = GatedDeltaNet(CONFIG, 0)
    values = {
        name: torch.arange(p.numel(), dtype=torch.float32).view_as(p).remainder(251).bfloat16()
        for name, p in whole.named_parameters()
    }
    for rank in range(size):
        monkeypatch.setattr("nanosgl.distributed._TP_INFO", DistributedInfo(rank, size))
        with torch_dtype(torch.bfloat16):
            layer = GatedDeltaNet(CONFIG, 0)
        assert layer.A_log.dtype == torch.float32
        for name, param in layer.named_parameters():
            src = values[name]
            load = getattr(param, "weight_loader", load_whole)
            assert load(param, src, None) == param.numel()
            if name in ("conv1d.weight", "in_proj_qkv.weight"):
                expected = torch.cat([p.chunk(size)[rank] for p in src.split([64, 64, 384])])
            elif name == "norm.weight":
                expected = src
            else:
                dim = 1 if name == "out_proj.weight" else 0
                expected = src.chunk(size, dim=dim)[rank]
            assert torch.equal(param, expected)
        conv = layer.conv1d.weight
        with pytest.raises(ValueError, match="checkpoint shape"):
            conv.weight_loader(conv, values["conv1d.weight"].squeeze(1), None)


@torch.no_grad()
def test_layer_matches_fp64_loop(monkeypatch):
    """A rectangular matrix, an old prefix and a 3:1 group make layout mistakes visible."""
    monkeypatch.setattr("nanosgl.distributed._TP_INFO", DistributedInfo(0, 1))
    torch.manual_seed(13)
    layer = GatedDeltaNet(CONFIG, 1)
    for p in layer.parameters():
        p.normal_(0, 0.2)
    pool = RecurrentStatePool(CONFIG, 2, 3, "cpu", torch.float32)
    pool.conv.normal_()
    pool.ssm.normal_()
    state = pool.ssm[1, 2].double()
    x = torch.randn(7, 32)
    batch = SimpleNamespace(state_pool=pool, linear_metadata=metadata([2], [0, 7], [True]))
    raw = F.linear(x.double(), layer.in_proj_qkv.weight.double())
    window = torch.cat([pool.conv[1, 2].double(), raw.T], 1)
    conv = F.conv1d(window, layer.conv1d.weight.double(), groups=len(window))
    q, k, v = F.silu(conv.T).split([64, 64, 384], -1)
    z = F.linear(x.double(), layer.in_proj_z.weight.double()).reshape(7, 12, 32)
    a = F.linear(x.double(), layer.in_proj_a.weight.double())
    b = F.linear(x.double(), layer.in_proj_b.weight.double())
    expected = torch.empty_like(z)
    for t in range(7):
        for h in range(12):
            query = q[t].view(4, 16)[h // 3]
            key = k[t].view(4, 16)[h // 3]
            query = query / (query.square().sum() + 1e-6).sqrt() / 4
            key = key / (key.square().sum() + 1e-6).sqrt()
            g = -layer.A_log[h].double().exp() * F.softplus(a[t, h] + layer.dt_bias[h])
            decayed = state[h] * g.exp()
            delta = b[t, h].sigmoid() * (v[t].view(12, 32)[h] - key @ decayed)
            state[h] = decayed + torch.outer(key, delta)
            y = query @ state[h]
            y = y / (y.square().mean() + CONFIG.rms_norm_eps).sqrt()
            expected[t, h] = y * layer.norm.weight * F.silu(z[t, h])
    expected = F.linear(expected.flatten(1), layer.out_proj.weight.double())
    torch.testing.assert_close(layer(x, batch), expected.float(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(pool.ssm[1, 2], state.float(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(pool.conv[1, 2], raw[-3:].T.float())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_ragged_isolation_and_reset(device):
    """Reused slots start from zero despite NaNs, adjacent requests resume their own state."""
    torch.manual_seed(37)
    raw = torch.randn(79, 512)
    weight = torch.randn(512, 1, 4)
    decay, beta = torch.rand(2, 79, 12)
    history, state = torch.randn(4, 512, 3), torch.randn(4, 12, 16, 32)
    history[2].fill_(torch.nan)
    state[2].fill_(torch.nan)
    tensors = [x.clone().to(device) for x in (raw, weight, decay, beta, history, state)]
    starts, slots = [0, 5, 78, 79], [3, 2, 0]
    output = gated_delta(*tensors, metadata(slots, starts, [True, False, True], device))
    for i, slot in enumerate(slots):
        rows = slice(starts[i], starts[i + 1])
        expected = gated_delta(
            raw[rows],
            weight,
            decay[rows],
            beta[rows],
            history,
            state,
            metadata([slot], [0, len(raw[rows])], [slot != 2]),
        )
        torch.testing.assert_close(output[rows].cpu(), expected, atol=1e-5, rtol=1e-5)
    assert torch.equal(tensors[-2].cpu(), history)
    assert torch.equal(tensors[-1][1].cpu(), state[1])  # No write to the inactive slot.
    torch.testing.assert_close(tensors[-1].cpu(), state, atol=1e-5, rtol=1e-5)


@CUDA
def test_real_geometry_chunk_and_decode():
    """At 27B geometry, cross a one-token prefill seam and then decode 190 tokens."""
    torch.manual_seed(51)
    raw = torch.randn(200, 10240, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(10240, 1, 4, device="cuda", dtype=torch.bfloat16)
    decay, beta = torch.rand(2, 200, 48, device="cuda")
    decode = metadata([0], device="cuda")

    def run(prefill_ends):
        """Run the indicated chunks, then feed any remaining tokens individually."""
        history = raw.new_full((1, 10240, 3), torch.nan)
        state = decay.new_full((1, 48, 128, 128), torch.nan)
        outputs, start = [], 0
        for end in prefill_ends + list(range(prefill_ends[-1] + 1, 201)):
            rows = slice(start, end)
            meta = decode
            if end in prefill_ends:
                meta = metadata([0], [0, end - start], [start > 0], "cuda")
            outputs.append(
                gated_delta(raw[rows], weight, decay[rows], beta[rows], history, state, meta)
            )
            start = end
        return torch.cat(outputs), history, state

    expected = run([200])
    for ends in ([37, 100, 101, 200], [10]):
        output, history, state = run(ends)
        torch.testing.assert_close(output, expected[0], atol=1e-2, rtol=0)
        assert torch.equal(history, raw[-3:].T.unsqueeze(0))
        torch.testing.assert_close(state, expected[2], atol=1e-3, rtol=0)


@CUDA
def test_graph_replay_slots():
    """Capture only padding, replay with changing live rows, and preserve the last slot."""
    torch.manual_seed(41)
    raw = torch.randn(4, 512, device="cuda")
    weight = torch.randn(512, 1, 4, device="cuda")
    decay, beta = torch.rand(2, 4, 12, device="cuda")
    history = torch.randn(5, 512, 3, device="cuda")
    state = torch.randn(5, 12, 16, 32, device="cuda")
    args = raw, weight, decay, beta, history, state
    reference = [t.cpu() for t in args]
    meta = metadata([-1] * 4, device="cuda")
    gated_delta(*args, meta)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = gated_delta(*args, meta)
    for slots in ([1, 3, 2, 0], [0, -1, -1, -1], [-1] * 4):
        meta.slots.copy_(torch.tensor(slots, device="cuda"))
        graph.replay()
        expected = gated_delta(*reference, metadata(slots))
        torch.testing.assert_close(output.cpu(), expected, atol=1e-5, rtol=1e-5)
        assert torch.equal(history.cpu(), reference[-2])
        assert torch.equal(state[-1].cpu(), reference[-1][-1])
        torch.testing.assert_close(state.cpu(), reference[-1], atol=1e-5, rtol=1e-5)
