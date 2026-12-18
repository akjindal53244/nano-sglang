"""Gated DeltaNet math, rank-local weights and request isolation."""

import inspect
from types import SimpleNamespace

import pytest
import torch
from nanosgl.core import Batch
from nanosgl.distributed import DistributedInfo
from nanosgl.gdn import GatedDeltaNet, RecurrentStatePool, run_conv_and_delta_rule
from nanosgl.model import load_shard
from nanosgl.utils import use_default_dtype
from torch.nn import functional as F

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
CONFIG = SimpleNamespace(
    reference=False,
    hidden_size=32,
    linear_num_key_heads=4,
    linear_num_value_heads=12,
    linear_key_head_dim=16,
    linear_value_head_dim=32,
    linear_conv_kernel_dim=4,
    rms_norm_eps=1e-6,
)


def make_recurrent_batch(slots, starts=None, resume=None, device="cpu"):
    """Only the fields read by GDN. Decode has one row per request."""
    if starts is None:
        batch = Batch([], "decode")
        batch.table_rows = torch.tensor(slots, device=device)
    else:
        batch = Batch([], "prefill")
        batch.requests = [
            SimpleNamespace(
                table_row=slot,
                num_new_tokens=starts[i + 1] - starts[i],
                prompt_len=starts[i + 1] - starts[i],
                cached_len=int(resume[i]),
            )
            for i, slot in enumerate(slots)
        ]
    return batch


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
    assert pool.conv_states.shape == (48, 32, 10240, 3)
    assert pool.recurrent_states.shape == (48, 32, 48, 128, 128)
    assert pool.conv_states.dtype == torch.bfloat16
    assert pool.recurrent_states.dtype == torch.float32
    assert (pool.conv_states.nbytes + pool.recurrent_states.nbytes) // 32 == 153944064


def test_decay_and_beta_match_transformers(monkeypatch):
    """A projected logit of 0.25 has a sigmoid that BF16 cannot represent exactly."""
    monkeypatch.setattr("nanosgl.distributed._TP_INFO", DistributedInfo(0, 1))
    with use_default_dtype(torch.bfloat16):
        layer = GatedDeltaNet(CONFIG, 0).requires_grad_(False)
    layer.in_proj_b.weight.fill_(0.25)
    layer.in_proj_a.weight.fill_(0.125)
    layer.A_log.fill_(0)
    layer.dt_bias.fill_(0.125)
    layer.norm.weight.fill_(1)
    pool = RecurrentStatePool(CONFIG, 1, 1, "cpu", torch.bfloat16)
    batch = make_recurrent_batch([0], [0, 1], [False])
    batch.state_pool = pool
    x = torch.zeros(1, 32, dtype=torch.bfloat16)
    x[0, 0] = 1

    def inspect(packed_qkv, weight, decay, beta, history, state, batch, tp_size):
        """Observe both gates at the interface to the recurrence."""
        assert tp_size == 1
        ref = torch.full((1, 12), 0.25, dtype=torch.float32)
        torch.testing.assert_close(decay, -F.softplus(ref))
        torch.testing.assert_close(beta, ref.bfloat16().sigmoid())
        assert not torch.equal(beta.float(), ref.sigmoid())
        return packed_qkv.new_zeros(1, 12, 32)

    monkeypatch.setattr("nanosgl.gdn.run_conv_and_delta_rule", inspect)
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
        with use_default_dtype(torch.bfloat16):
            layer = GatedDeltaNet(CONFIG, 0)
        assert layer.A_log.dtype == torch.float32
        for name, param in layer.named_parameters():
            src = values[name]
            load = getattr(param, "weight_loader", load_shard)
            assert load(param, src, None) == param.numel()
            if name in ("conv1d.weight", "in_proj_qkv.weight"):
                expected = torch.cat([p.chunk(size)[rank] for p in src.split([64, 64, 384])])
            elif name == "out_proj.weight":
                expected = src.chunk(size, dim=1)[rank]
            elif name == "norm.weight":
                expected = src
            else:
                expected = src.chunk(size)[rank]
            assert torch.equal(param, expected)
        conv_weight = layer.conv1d.weight
        with pytest.raises(ValueError, match="checkpoint shape"):
            conv_weight.weight_loader(conv_weight, values["conv1d.weight"].squeeze(1), None)


@torch.no_grad()
def test_layer_matches_fp64_loop(monkeypatch):
    """A rectangular matrix, an old prefix and a 3:1 group make layout mistakes visible."""
    monkeypatch.setattr("nanosgl.distributed._TP_INFO", DistributedInfo(0, 1))
    torch.manual_seed(13)
    layer = GatedDeltaNet(CONFIG, 1)
    for p in layer.parameters():
        p.normal_(0, 0.2)
    pool = RecurrentStatePool(CONFIG, 2, 3, "cpu", torch.float32)
    pool.conv_states.normal_()
    pool.recurrent_states.normal_()
    state = pool.recurrent_states[1, 2].double()
    x = torch.randn(7, 32)
    batch = make_recurrent_batch([2], [0, 7], [True])
    batch.state_pool = pool
    packed_qkv = F.linear(x.double(), layer.in_proj_qkv.weight.double())
    window = torch.cat([pool.conv_states[1, 2].double(), packed_qkv.T], 1)
    convolved_qkv = F.conv1d(window, layer.conv1d.weight.double(), groups=len(window))
    q, k, v = F.silu(convolved_qkv.T).split([64, 64, 384], -1)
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
    torch.testing.assert_close(pool.recurrent_states[1, 2], state.float(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(pool.conv_states[1, 2], packed_qkv[-3:].T.float())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_ragged_isolation_and_reset(device):
    """Reused slots start from zero despite NaNs, adjacent requests resume their own state."""
    torch.manual_seed(37)
    packed_qkv = torch.randn(79, 512)
    weight = torch.randn(512, 1, 4)
    decay, beta = torch.rand(2, 79, 12)
    history, state = torch.randn(4, 512, 3), torch.randn(4, 12, 16, 32)
    history[2].fill_(torch.nan)
    state[2].fill_(torch.nan)
    decay.neg_()
    tensors = [x.clone().to(device) for x in (packed_qkv, weight, decay, beta, history, state)]
    starts, slots = [0, 5, 78, 79], [3, 2, 0]
    output = run_conv_and_delta_rule(
        *tensors, make_recurrent_batch(slots, starts, [True, False, True], device)
    )
    for i, slot in enumerate(slots):
        rows = slice(starts[i], starts[i + 1])
        expected = run_conv_and_delta_rule(
            packed_qkv[rows],
            weight,
            decay[rows],
            beta[rows],
            history,
            state,
            make_recurrent_batch([slot], [0, len(packed_qkv[rows])], [slot != 2]),
        )
        torch.testing.assert_close(output[rows].cpu(), expected, atol=1e-5, rtol=1e-5)
    assert torch.equal(tensors[-2].cpu(), history)
    assert torch.equal(tensors[-1][1].cpu(), state[1])  # No write to the inactive slot.
    torch.testing.assert_close(tensors[-1].cpu(), state, atol=1e-5, rtol=1e-5)


@CUDA
@pytest.mark.parametrize("tokens", [2049, 11905])
@torch.inference_mode()
def test_split_gdn_matches_whole_bf16_prompt(monkeypatch, tokens):
    """Compare every output and both states for a one-token tail and a longer uneven tail."""
    monkeypatch.setattr("nanosgl.distributed._TP_INFO", DistributedInfo(0, 1))
    config = SimpleNamespace(
        reference=True,
        hidden_size=5120,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
    )
    torch.manual_seed(73)
    with torch.device("cuda"), use_default_dtype(torch.bfloat16):
        layer = GatedDeltaNet(config, 0)
        layer.A_log.zero_()
        layer.dt_bias.zero_()
        layer.norm.weight.fill_(1)
        x = torch.randn(tokens, config.hidden_size)

    def run(budget):
        pool = RecurrentStatePool(config, 1, 1, x.device, x.dtype)
        outputs = []
        for start in range(0, tokens, budget):
            chunk = x[start : start + budget]
            batch = make_recurrent_batch([0], [0, len(chunk)], [start > 0])
            if budget < tokens:
                batch.requests[0].prompt_len = tokens
            batch.state_pool = pool
            padded = F.pad(chunk, (0, 0, 0, budget - len(chunk)))
            outputs.append(layer(padded, batch)[: len(chunk)])
        return torch.cat(outputs), pool.conv_states, pool.recurrent_states

    whole = run(tokens)
    split = run(2048)
    for actual, expected in zip(split, whole):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_real_geometry_chunk_and_decode(dtype):
    """At 27B geometry, cross a one-token prefill seam and then decode 190 tokens."""
    torch.manual_seed(51)
    packed_qkv = torch.randn(200, 10240, device="cuda", dtype=dtype)
    weight = torch.randn(10240, 1, 4, device="cuda", dtype=dtype)
    decay, beta = torch.rand(2, 200, 48, device="cuda")
    decay = decay.log()
    decode_batch = make_recurrent_batch([0], device="cuda")

    def run(prefill_ends):
        """Run the indicated chunks, then feed any remaining tokens individually."""
        history = packed_qkv.new_full((1, 10240, 3), torch.nan)
        state = decay.new_full((1, 48, 128, 128), torch.nan)
        outputs, start = [], 0
        for end in prefill_ends + list(range(prefill_ends[-1] + 1, 201)):
            rows = slice(start, end)
            batch = decode_batch
            if end in prefill_ends:
                batch = make_recurrent_batch([0], [0, end - start], [start > 0], "cuda")
            outputs.append(
                run_conv_and_delta_rule(
                    packed_qkv[rows],
                    weight,
                    decay[rows],
                    beta[rows],
                    history,
                    state,
                    batch,
                )
            )
            start = end
        return torch.cat(outputs), history, state

    # Convolve the entire prompt at once. Transformers expands each key to
    # three heads before the recurrence, while nanosgl lets FLA group them.
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen_reference

    convolved_qkv = qwen_reference.causal_conv1d_fn(
        packed_qkv.T[None], weight[:, 0], activation="silu"
    ).transpose(1, 2)
    q, k, v = [x.reshape(1, 200, -1, 128) for x in convolved_qkv.split([2048, 2048, 6144], -1)]
    q, k = q.repeat_interleave(3, 2), k.repeat_interleave(3, 2)

    prefill = qwen_reference.torch_chunk_gated_delta_rule
    decode = qwen_reference.torch_recurrent_gated_delta_rule
    reference_decay, reference_beta = decay, beta
    if dtype == torch.float32:
        # Check the CUDA loop against Transformers' independent PyTorch equations.
        # 5.19 exposes them via __wrapped__. Newer kernels wrap the dispatcher
        # in an nn.Module, which selects the PyTorch implementation on CPU.
        prefill, decode = inspect.unwrap(prefill), inspect.unwrap(decode)
        if isinstance(prefill, torch.nn.Module):
            q, k, v = q.cpu(), k.cpu(), v.cpu()
            reference_decay, reference_beta = decay.cpu(), beta.cpu()
    baseline = None
    for ends in ([200], [37, 100, 101, 200], [10]):
        output, history, state = run(ends)
        expected, matrix, start = [], None, 0
        for end in ends + list(range(ends[-1] + 1, 201)):
            rule = prefill if end in ends else decode
            rows = slice(start, end)
            y, matrix = rule(
                q[:, rows],
                k[:, rows],
                v[:, rows],
                g=reference_decay[None, rows],
                beta=reference_beta[None, rows],
                initial_state=matrix,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            start = end
            expected.append(y[0])
        tolerance = 0 if dtype == torch.bfloat16 else 1e-5
        torch.testing.assert_close(
            output, torch.cat(expected).to(output.device), atol=tolerance, rtol=0
        )
        assert torch.equal(history, packed_qkv[-3:].T.unsqueeze(0))
        torch.testing.assert_close(state, matrix.to(state.device), atol=tolerance, rtol=0)
        if baseline is None:
            baseline = output, state
        # Chunk and recurrent FLA kernels order BF16 products differently.
        torch.testing.assert_close(output, baseline[0], atol=1e-2, rtol=0)
        assert (state - baseline[1]).norm() < 0.01 * baseline[1].norm()


@CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_graph_replay_slots(dtype):
    """Capture only padding, replay with changing live rows, and check that padding never touches a live row."""
    torch.manual_seed(41)
    packed_qkv = torch.randn(4, 512, device="cuda")
    weight = torch.randn(512, 1, 4, device="cuda")
    decay, beta = torch.rand(2, 4, 12, device="cuda")
    history = torch.randn(5, 512, 3, device="cuda")
    state = torch.randn(5, 12, 16, 32, device="cuda")
    history = history.to(dtype)
    args = packed_qkv.to(dtype), weight.to(dtype), decay.log(), beta.to(dtype), history, state
    # Check FP32 against the CPU loop, and captured BF16 FLA against eager FLA.
    device = "cpu" if dtype == torch.float32 else "cuda"
    reference = [t.to(device, copy=True) for t in args]
    batch = make_recurrent_batch([4] * 4, device="cuda")
    run_conv_and_delta_rule(*args, batch)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run_conv_and_delta_rule(*args, batch)
    for slots in ([1, 3, 2, 0], [0, 4, 4, 4], [4] * 4):
        batch.table_rows.copy_(torch.tensor(slots, device="cuda"))
        graph.replay()
        expected = run_conv_and_delta_rule(*reference, make_recurrent_batch(slots, device=device))
        live = [i for i, row in enumerate(slots) if row != 4]
        torch.testing.assert_close(output.cpu()[live], expected.cpu()[live], atol=1e-5, rtol=1e-5)
        assert torch.equal(history[:4].cpu(), reference[-2][:4].cpu())
        torch.testing.assert_close(state[:4].cpu(), reference[-1][:4].cpu(), atol=1e-5, rtol=1e-5)


@CUDA
@torch.inference_mode()
def test_tensor_parallel_prefill_matches_all_48_heads():
    """FLA can pick a different reduction for 24 heads. Exercise multiple 64-token blocks."""
    from nanosgl.gdn import apply_delta_rule

    torch.manual_seed(4)
    with torch.device("cuda"), use_default_dtype(torch.bfloat16):
        query, key = torch.randn(2, 1, 257, 16, 128)
        value = torch.randn(1, 257, 48, 128)
        decay = -0.04 * torch.randn(1, 257, 48).float().abs()
        strength = torch.randn(1, 257, 48).sigmoid()

    inputs = (query, key, value, decay, strength)
    output, state = apply_delta_rule(*inputs, None)
    tail = [tensor[:, -1:].contiguous() for tensor in inputs]
    resumed, final_state = apply_delta_rule(*tail, state, is_prefill=True)
    for rank in range(2):
        shard = [tensor.chunk(2, 2)[rank].contiguous() for tensor in inputs]
        local_output, local_state = apply_delta_rule(*shard, None, tp_size=2)
        assert torch.equal(local_output, output.chunk(2, 2)[rank])
        assert torch.equal(local_state, state.chunk(2, 1)[rank])
        local_tail = [tensor[:, -1:].contiguous() for tensor in shard]
        local_output, local_state = apply_delta_rule(
            *local_tail, local_state, is_prefill=True, tp_size=2
        )
        assert torch.equal(local_output, resumed.chunk(2, 2)[rank])
        assert torch.equal(local_state, final_state.chunk(2, 1)[rank])


@CUDA
@torch.inference_mode()
def test_contiguous_decode_updates_only_the_selected_state_rows():
    """The same FLA recurrence can write a fresh state or update its input in place."""
    from nanosgl.gdn import apply_delta_rule

    # The Q, K and V slices share a wider tensor. A wrong stride can read the
    # next request's channels, even though the first request looks correct.
    packed = torch.randn(3, 1, 10, 128, device="cuda", dtype=torch.bfloat16)
    q, k, v = packed.split([2, 2, 6], dim=2)
    log_decay = -torch.rand(3, 1, 6, device="cuda")
    beta = torch.rand(3, 1, 6, device="cuda", dtype=torch.bfloat16)
    pool = torch.randn(5, 6, 128, 128, device="cuda")
    before = pool.clone()
    view = pool[1:4]
    expected, next_state = apply_delta_rule(q, k, v, log_decay, beta, view)
    actual, updated = apply_delta_rule(q, k, v, log_decay, beta, view, inplace=True)
    assert updated is view
    assert torch.equal(actual, expected)
    assert torch.equal(view, next_state)
    assert torch.equal(pool[[0, 4]], before[[0, 4]])
