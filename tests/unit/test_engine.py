"""Engine decisions, memory sizing, graph sizes, sampling, and the attention glue."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from nanosgl.config import Config, get_cuda_graph_sizes
from nanosgl.core import Batch, Request, SamplingParams
from nanosgl.distributed import DistributedInfo
from nanosgl.engine import (
    BatchSamplingArgs,
    Engine,
    GraphRunner,
    allocate_page_table,
    assign_warmup_slots,
    plan_warmup_lengths,
    prepare_batch,
    prepare_sampling_args,
    resolve_engine_config,
    sample,
)
from nanosgl.kvcache import KVCacheManager
from nanosgl.scheduler import Scheduler


def make_config_with_context(context: int, **overrides) -> Config:
    """A Config whose model allows ``context`` positions, with no checkpoint to read."""
    config = Config("unused", **overrides)
    object.__setattr__(config, "model_config", SimpleNamespace(max_position=context))
    return config


@pytest.mark.parametrize(
    "capability,requested,page_size,expected",
    [
        ((8, 0), "auto", 1, ("fi", 1)),
        ((9, 0), "auto", 1, ("fi", 1)),
        ((10, 0), "auto", 1, ("trtllm", 64)),
        ((10, 3), "auto", 1, ("trtllm", 64)),
        ((12, 0), "auto", 1, ("fi", 1)),  # RTX PRO 6000 / GeForce Blackwell
        ((12, 0), "auto", 16, ("fi", 16)),
        ((12, 0), "fi,trtllm", 1, ("fi,trtllm", 64)),  # TRT-LLM needs pages of 16, 32, or 64.
        ((12, 0), "trtllm", 32, ("trtllm", 32)),
    ],
)
def test_attention_backend_and_page_size_follow_the_gpu(
    monkeypatch, capability, requested, page_size, expected
):
    """On one GPU, auto picks TRT-LLM on SM10x and FlashInfer elsewhere.

    TRT-LLM needs a supported page size. The caller's Config stays as it was.
    """
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    config = Config("unused", attention_backend=requested, page_size=page_size)
    resolved = resolve_engine_config(config)
    assert (resolved.attention_backend, resolved.page_size) == expected
    assert (config.attention_backend, config.page_size) == (requested, page_size)


def test_auto_attention_uses_one_page_size_supported_by_all_active_gpus(monkeypatch):
    """All ranks select a common backend, and unused GPUs do not affect the choice."""
    # Both ranks start with GPU 0 current. Only GPU 0 supports TRT-LLM prefill.
    capabilities = [(10, 0), (12, 0)]
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(capabilities))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=0: capabilities[device])
    for rank in range(2):
        config = Config("unused", tp_info=DistributedInfo(rank, 2))
        resolved = resolve_engine_config(config)
        assert (resolved.attention_backend, resolved.page_size) == ("fi", 1)
    # An unused GPU must not change the choice for one rank.
    assert resolve_engine_config(Config("unused")).attention_backend == "trtllm"


def test_overlap_waits_for_initial_page_table_and_free_list(monkeypatch):
    """The scheduler waits for the engine stream after the last startup allocation."""
    config = Config("unused", max_running_req=1)
    object.__setattr__(config, "hf_config", None)
    engine = SimpleNamespace(
        config=config,
        device=torch.device("cpu"),
        stream=object(),
        num_pages=4,
        page_table=torch.zeros(2, 4, dtype=torch.int32),
    )
    stream = Mock()
    monkeypatch.setattr("nanosgl.scheduler.Engine", lambda config: engine)
    monkeypatch.setattr("nanosgl.scheduler.load_eos_token_ids", lambda *args: set())
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: stream)
    monkeypatch.setattr("nanosgl.scheduler.KVCacheManager", stream.allocate_cache)
    Scheduler(config)
    assert [call[0] for call in stream.mock_calls] == ["allocate_cache", "wait_stream"]
    stream.wait_stream.assert_called_once_with(engine.stream)


@pytest.mark.parametrize(
    "max_running_req,context,expected",
    [
        (32, 64, [63] * 32),
        (3, 64, [63, 63, 63]),
        (1, 64, [63]),
        (3, 8192, [683, 683, 682]),
        (4096, 64, [1] * 4096),  # More rows than budget: a full decode batch is the largest.
    ],
)
def test_warmup_covers_the_largest_batch_the_scheduler_can_form(max_running_req, context, expected):
    """The warm-up prefill spreads the whole token budget over every row, within the context."""
    # Several short prompts can fill the prefill budget when one alone cannot.
    config = make_config_with_context(
        context, max_running_req=max_running_req, max_extend_tokens=2048
    )
    assert plan_warmup_lengths(config) == expected


@pytest.mark.parametrize(
    "pages,page_size,rows,budget,expected",
    [
        (512, 1, 256, 8192, [2] * 256),  # 512-token pool, even with an 8K prefill budget.
        (2, 1, 256, 8192, [1, 1]),  # Fewer slots than request rows.
        (2, 16, 256, 8192, [16, 16]),  # Two whole pages, one per request.
        (5, 16, 3, 8192, [32, 32, 16]),  # The extra pages can extend only two prompts.
        (512, 16, 3, 17, [6, 6, 5]),  # The prefill budget can still be the tighter limit.
    ],
)
def test_warmup_fits_the_fixed_kv_pool(pages, page_size, rows, budget, expected):
    """A page override bounds temporary KV before the permanent pool is allocated."""
    config = make_config_with_context(
        512,
        num_page_override=pages,
        page_size=page_size,
        max_running_req=rows,
        max_extend_tokens=budget,
    )
    lengths = plan_warmup_lengths(config)
    assert lengths == expected
    slots = assign_warmup_slots(config, lengths)
    assert len(set(slots)) == sum(lengths)
    assert max(slots) < pages * page_size


@pytest.mark.parametrize("pages", [None, 3])
def test_whole_page_attention_reads_the_slots_written_by_warmup(pages):
    """The first two prompts leave unused space before the next physical page."""
    config = make_config_with_context(
        64,
        num_page_override=pages,
        page_size=16,
        attention_backend="trtllm",
        max_running_req=3,
        max_extend_tokens=5,
    )
    assert assign_warmup_slots(config, plan_warmup_lengths(config)) == [0, 1, 16, 17, 32]


@pytest.mark.parametrize("page_size,context", [(64, 990), (64, 32), (256, 2000), (16, 990), (1, 7)])
def test_the_longest_request_fits_its_page_table_row(page_size, context):
    """Allocating the longest request stays inside its page-table row.

    Pages are allocated whole, so the last one may pass the context limit. On a GPU,
    a write past the end of the row is an out-of-bounds index that stops the engine.
    """
    config = make_config_with_context(context, page_size=page_size, max_running_req=1)
    page_table = allocate_page_table(config, torch.device("cpu"))
    assert len(page_table) == 2  # Request and graph padding.
    manager = KVCacheManager(context // page_size + 1, page_size, page_table, "naive")
    longest = Request(0, [0] * (context - 1), SamplingParams(max_tokens=1), table_row=0)
    manager.allocate_paged([longest])
    assert page_table[0, : context - 1].tolist() == list(range(context - 1))


@pytest.mark.parametrize("ranks_per_gpu", [1, 2])
def test_automatic_kv_sizing_shares_device_memory_once(ranks_per_gpu):
    """KV sizing fills the memory budget to within a page per rank, also when ranks share a GPU."""
    config = Config("unused", tp_info=DistributedInfo(0, ranks_per_gpu), memory_ratio=0.9)
    model = SimpleNamespace(head_dim=128, num_kv_heads=4, num_layers=48)
    object.__setattr__(config, "model_config", model)
    engine = object.__new__(Engine)
    engine.ranks_per_gpu = ranks_per_gpu
    initial_free_bytes, current_free_bytes, activation_bytes = 94 << 30, 34 << 30, 1 << 30
    engine._get_min_free_memory = lambda: current_free_bytes

    pages = engine._compute_kv_page_count(initial_free_bytes, activation_bytes, config)
    page_bytes = 2 * 48 * (4 // ranks_per_gpu) * 128 * config.dtype.itemsize
    # All ranks together must leave room for the ratio's headroom and each one's
    # activation peak. The remaining capacity should miss that bound by <1 page/rank.
    # The allocation includes a private page for graph padding on each rank.
    remaining_bytes = current_free_bytes - (pages + 1) * page_bytes * ranks_per_gpu
    reserved_bytes = (
        1 - config.memory_ratio
    ) * initial_free_bytes + activation_bytes * ranks_per_gpu
    assert 0 <= remaining_bytes - reserved_bytes < page_bytes * ranks_per_gpu


@pytest.mark.parametrize(
    "tp,pp,ranks_per_gpu,text_peak",
    [
        (1, 1, 1, 8 << 20),  # One large image needs more space than text.
        (1, 1, 1, 64 << 20),  # Decoder scratch covers vision, but features still live.
        (2, 1, 2, 8 << 20),  # Two complete vision towers share the device.
        (1, 2, 2, 8 << 20),  # Only the first pipeline stage owns the tower.
    ],
)
def test_automatic_kv_sizing_keeps_space_for_vision(monkeypatch, tp, pp, ranks_per_gpu, text_peak):
    """Reserve a native-size item even though the measured grid is much smaller."""
    config = make_config_with_context(
        4096,
        tp_info=DistributedInfo(0, tp),
        pp_info=DistributedInfo(0, pp),
        memory_ratio=1.0,
        max_extend_tokens=64,
        max_running_req=3,
    )
    model = config.model_config
    model.head_dim, model.num_kv_heads, model.num_layers = 64, 2, 4
    model.vision_config = SimpleNamespace(
        in_channels=3, temporal_patch_size=2, patch_size=4, spatial_merge_size=2
    )
    model.hidden_size = 256
    object.__setattr__(config, "max_visual_tokens_per_item", 2048)
    features = torch.empty(1024, 256, dtype=config.dtype)
    visual = Mock(return_value=SimpleNamespace(pooler_output=features))
    engine = object.__new__(Engine)
    engine.model = SimpleNamespace(visual=visual)
    engine.device, engine.cpu_group = torch.device("cpu"), None
    engine.ranks_per_gpu = ranks_per_gpu
    free_bytes, allocated_before, peak_bytes = 512 << 20, 128 << 20, 48 << 20
    engine._get_min_free_memory = lambda: free_bytes
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: allocated_before)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(
        torch.cuda, "max_memory_allocated", lambda device: allocated_before + peak_bytes
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)

    pages = engine._compute_kv_page_count(free_bytes, text_peak, config)
    visual.assert_called_once()
    pixels = visual.call_args.args[0]
    assert pixels.shape == (4096, 3 * 2 * 4**2) and pixels.dtype == config.dtype
    assert visual.call_args.kwargs["grid_thw"].tolist() == [[1, 64, 64]]
    embedding_bytes = 64 * 256 * config.dtype.itemsize
    assert engine.vision_bytes_per_token == peak_bytes // 1024 + features[0].nbytes
    bytes_per_tower = text_peak + 2 * embedding_bytes + 2 * (peak_bytes + features.nbytes)
    # A PP stage without a vision tower needs only its decoder activations.
    reserved_bytes = tp * bytes_per_tower + (pp - 1) * text_peak
    page_bytes = 2 * (4 // pp) * (2 // tp) * 64 * config.dtype.itemsize
    assert pages + 1 == (free_bytes - reserved_bytes) // (page_bytes * ranks_per_gpu)
    assert engine._estimate_visual_token_capacity(reserved_bytes, text_peak) == 2048
    assert engine._estimate_visual_token_capacity(reserved_bytes - 1, text_peak) == 2047
    assert engine._estimate_visual_token_capacity(0, text_peak) == 0

    # A tiny KV pool must also bound the size of the vision warm-up.
    object.__setattr__(config, "num_page_override", 64)
    engine._measure_vision_memory(config)
    assert len(visual.call_args.args[0]) == 64 * 4


def test_later_pipeline_stages_use_first_stages_vision_budget():
    """No encoder on stage one, but its KV capacity must match stage zero."""
    config = make_config_with_context(
        4096, max_running_req=1, max_extend_tokens=64, pp_info=DistributedInfo(1, 2)
    )
    object.__setattr__(config, "max_visual_tokens_per_item", 2048)
    config.model_config.hidden_size = 256
    engine = object.__new__(Engine)
    engine.model = SimpleNamespace(visual=None)
    engine.ranks_per_gpu = 1
    engine._get_max_bytes_across_ranks = Mock(return_value=65536)
    assert engine._measure_vision_memory(config) == (128 << 20) + 2 * 64 * 256 * 2
    engine._get_max_bytes_across_ranks.assert_called_once_with(0)


def test_fixed_kv_pool_still_estimates_visual_request_capacity():
    """Changing the KV allocation must not disable the visual admission check."""
    config = make_config_with_context(4096, num_page_override=64)
    model = config.model_config
    model.head_dim, model.num_kv_heads, model.num_layers = 64, 2, 4
    model.vision_config = object()
    engine = object.__new__(Engine)
    engine._measure_vision_memory = Mock(return_value=1234)
    assert engine._compute_kv_page_count(0, 0, config) == 64
    engine._measure_vision_memory.assert_called_once_with(config)


@pytest.mark.parametrize(
    "limit,expected", [(0, []), (1, [1]), (3, [1, 2]), (8, [1, 2, 4, 8]), (20, [1, 2, 4, 8, 16])]
)
def test_cuda_graph_sizes_respect_the_requested_limit(limit, expected):
    """Graph sizes are 1, 2, 4, then multiples of 8, none above the limit. A limit of 0: none."""
    assert get_cuda_graph_sizes(limit) == expected


def test_decode_batches_pad_to_the_next_captured_size():
    """A decode batch pads to the smallest captured size that holds it. Nothing else is padded."""
    runner = object.__new__(GraphRunner)
    runner.graphs = {4: Mock(), 1: Mock()}
    runner.padding_request = "padding"

    def get_padded_size(size, phase="decode"):
        """The padded size the runner gives a batch of ``size`` requests."""
        batch = Batch(["request"] * size, phase)
        runner.pad_batch(batch)
        return batch.padded_size

    # Five requests exceed every captured graph, so that batch runs eagerly, unpadded.
    assert [get_padded_size(batch_size) for batch_size in (1, 2, 3, 4, 5)] == [1, 4, 4, 4, 5]
    assert get_padded_size(2, "prefill") == 2  # Graphs replay decode only.


def make_sampling_args(*params, vocab_size):
    """The BatchSamplingArgs of a decode batch whose requests have these SamplingParams."""
    requests = [SimpleNamespace(sampling_params=request_params) for request_params in params]
    return prepare_sampling_args(Batch(requests, "decode"), torch.device("cpu"), vocab_size)


def test_mixed_sampling_keeps_greedy_tied_maxima_deterministic(monkeypatch):
    """A greedy request batched with a sampled one still gets argmax's first of two tied maxima."""
    import flashinfer.sampling as sampling

    args = make_sampling_args(
        SamplingParams(temperature=0, top_p=0.5),
        SamplingParams(temperature=1),
        vocab_size=3,
    )
    logits = torch.tensor([[5.0, 5.0, 0.0], [0.0, 0.0, 5.0]])
    monkeypatch.setattr(sampling, "softmax", lambda values, *args, **kwargs: values.softmax(-1))
    monkeypatch.setattr(sampling, "top_p_sampling_from_probs", lambda *args: torch.tensor([1, 2]))
    # The sampler deliberately selects the *other* tied maximum for row 0.
    # Exact greedy semantics require argmax's first index, even in this batch.
    assert sample(logits, args).tolist() == [0, 2]


@pytest.mark.parametrize(
    "top_k,top_p,sampler_name,expected_filters",
    [
        (-1, 1.0, "sampling_from_probs", []),
        (5, 1.0, "top_k_sampling_from_probs", [[5]]),
        (-1, 0.5, "top_p_sampling_from_probs", [[0.5]]),
        (5, 0.5, "top_k_top_p_sampling_from_probs", [[5], [0.5]]),
    ],
)
def test_each_filter_reaches_its_sampler_with_tempered_probabilities(
    monkeypatch, top_k, top_p, sampler_name, expected_filters
):
    """Each combination of top-k and top-p calls its own sampler, on softmax(logits / T)."""
    import flashinfer.sampling as sampling

    args = make_sampling_args(SamplingParams(0.5, top_k=top_k, top_p=top_p), vocab_size=10)
    sampler = Mock(return_value=torch.tensor([7]))
    monkeypatch.setattr(sampling, sampler_name, sampler)
    monkeypatch.setattr(
        sampling,
        "softmax",
        lambda logits, temperatures, **kwargs: (logits / temperatures.unsqueeze(1)).softmax(-1),
    )
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    assert sample(logits, args).tolist() == [7]
    sampler.assert_called_once()
    probabilities, *filters = sampler.call_args.args
    torch.testing.assert_close(probabilities, (logits / 0.5).softmax(-1))
    assert [values.tolist() for values in filters] == expected_filters


def test_top_k_above_the_vocabulary_filters_nothing():
    """A top_k of the vocabulary size or more is clamped, and dropped when no request filters.

    The HTTP API accepts any integer. One too large for int32 would stop the scheduler.
    """

    def top_k(*values):
        """The top_k tensor of a batch with these top_k values, or None."""
        params = [SamplingParams(temperature=1, top_k=value) for value in values]
        return make_sampling_args(*params, vocab_size=100).top_k

    assert top_k(2**40, 100, -1) is None
    assert top_k(2**40, 5).tolist() == [100, 5]


@pytest.mark.parametrize("rank", [0, 1])
def test_only_the_last_tp_rank_samples_and_every_rank_receives_its_tokens(monkeypatch, rank):
    """Under TP only the last rank runs the sampler, and its tokens are broadcast to the others."""
    import nanosgl.engine as engine_module

    engine = object.__new__(Engine)
    engine.config = Config("unused", tp_info=DistributedInfo(rank, 2))
    engine.device, engine.stream = torch.device("cpu"), Mock()
    engine.next_tokens = torch.zeros(1, dtype=torch.int32)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: engine.stream)
    engine.graph_runner = SimpleNamespace(graphs={})
    engine.model = Mock(return_value=torch.zeros(1, 4))
    engine.attention = {"decode": Mock()}
    sampler = Mock(return_value=torch.tensor([3]))
    broadcast = Mock(side_effect=lambda tokens, src: tokens.fill_(3))
    monkeypatch.setattr(engine_module, "sample", sampler)
    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    request = Request(42, [1, 2, 3], SamplingParams(max_tokens=2), table_row=0)
    batch = Batch([request], "decode")
    batch.padded_requests = batch.requests
    batch.table_rows = torch.tensor([0])
    batch.sampling_args = None
    engine.forward_batch(batch)
    assert sampler.called == (rank == 1)
    assert broadcast.call_args.kwargs["src"] == 1
    assert engine.next_tokens.tolist() == batch.next_tokens_cpu.tolist() == [3]


def test_trtllm_workspace_starts_with_zeroed_synchronization_counters(monkeypatch):
    """The TRT-LLM workspace is zero-filled even when torch.empty returns recycled memory."""
    from nanosgl.attention import TRTLLMBackend

    empty = torch.empty

    def allocate_recycled_tensor(*args, **kwargs):
        """torch.empty over recycled memory: stale semaphore values in place of zeros."""
        return empty(*args, **kwargs).fill_(1)

    monkeypatch.setattr(torch, "empty", allocate_recycled_tensor)
    backend = TRTLLMBackend(
        SimpleNamespace(head_dim=64),
        SimpleNamespace(device=torch.device("cpu")),
        torch.zeros((1, 1), dtype=torch.int32),
        page_size=64,
    )
    assert torch.count_nonzero(backend.workspace_buffer).item() == 0


def test_trtllm_decode_preserves_query_rows_from_a_fused_qkv_projection(monkeypatch):
    """TRT-LLM decode reads each request's own Q rows when Q is a strided view of fused QKV."""
    import flashinfer.decode
    from nanosgl.attention import TRTLLMBackend

    # Each request occupies a full QKV row, so Q's batch stride exceeds its width.
    qkv = torch.arange(24, dtype=torch.float32).view(2, 12)
    q, k, v = qkv.split(4, dim=-1)
    q = q.view(2, 2, 2)
    assert not q.is_contiguous()

    def decode_packed_query(*, query, **kwargs):
        """A kernel that reads packed [request, head, feature] rows, whatever the batch stride."""
        heads, head_dim = query.shape[1:]
        return query.as_strided(query.shape, (heads * head_dim, head_dim, 1)).clone()

    monkeypatch.setattr(flashinfer.decode, "trtllm_batch_decode_with_kv_cache", decode_packed_query)
    backend = object.__new__(TRTLLMBackend)
    backend.workspace_buffer = torch.empty(0)
    backend.scale = 1.0
    backend.kv_cache = SimpleNamespace(store_kv=Mock(), k=[k], v=[v], device=torch.device("cpu"))
    backend.page_table = torch.tensor([[0], [1]], dtype=torch.int32)
    backend.page_size = 1
    batch = Batch([Request(i, [1], SamplingParams(), i) for i in range(2)], "decode")
    batch.padded_requests = batch.requests
    batch.kv_write_slots = torch.tensor([0, 1])
    backend.prepare_metadata(batch)
    assert set(batch.attn_metadata) == {"block_tables", "seq_lens", "max_seq_len"}
    output = backend.forward(q, k, v, 0, batch)
    assert torch.equal(output, q)
    backend.kv_cache.store_kv.assert_called_once_with(k, v, batch.kv_write_slots, 0)


def test_trtllm_prefill_distinguishes_query_and_cached_lengths():
    """A cached prefix changes the KV offsets while the new tokens stay packed."""
    from nanosgl.attention import TRTLLMBackend

    backend = object.__new__(TRTLLMBackend)
    backend.kv_cache = SimpleNamespace(device=torch.device("cpu"))
    backend.page_size = 2
    backend.page_table = torch.tensor([[4, 5, 0, 1], [2, 3, 0, 0]], dtype=torch.int32)
    resumed = Request(0, [5, 6, 7, 8], SamplingParams(), 0, cached_len=2)
    fresh = Request(1, [1], SamplingParams(), 1)
    batch = Batch([resumed, fresh], "prefill")
    batch.padded_requests = batch.requests
    backend.prepare_metadata(batch)
    arguments = batch.attn_metadata
    assert arguments["block_tables"].tolist() == [[2, 0], [1, 0]]
    assert arguments["seq_lens"].tolist() == [4, 1]
    assert arguments["cum_seq_lens_q"].tolist() == [0, 2, 3]
    assert arguments["cum_seq_lens_kv"].tolist() == [0, 4, 5]
    assert (arguments["max_q_len"], arguments["max_kv_len"], arguments["batch_size"]) == (2, 4, 2)
    assert "max_seq_len" not in arguments


def test_graph_page_table_keeps_a_partial_final_page():
    """With a context shorter than one page, the graph's page table still has one column."""
    from nanosgl.attention import TRTLLMBackend

    backend = object.__new__(TRTLLMBackend)
    backend.kv_cache = SimpleNamespace(device=torch.device("cpu"))
    backend.page_size = 64
    backend.init_capture_graph(max_seq_len=32, max_batch_size=4)
    assert backend.graph_pages.shape == (4, 1)
    batch = Batch([Request(0, [1], SamplingParams())], "decode")
    backend.prepare_for_capture(batch)
    assert batch.attn_metadata["block_tables"].shape == (1, 1)


@pytest.mark.parametrize("offline", [False, True])
@pytest.mark.parametrize("precise,tp", [(False, 1), (True, 1), (False, 4)])
def test_hybrid_memory_budget_uses_the_busiest_full_attention_stage(precise, tp, offline):
    """Budget for the larger of resumed attention and the full-height GDN gate input."""
    config = Config(
        "unused",
        pp_info=DistributedInfo(0, 2 if tp == 1 else 1),
        tp_info=DistributedInfo(0, tp),
        memory_ratio=1.0,
        max_extend_tokens=512,
        max_running_req=4,
        fp32_decoder=precise,
        reference=not precise,
        offline_batching=offline,
    )
    layers = ("linear_attention",) * 4 + ("full_attention",) * 2
    model = SimpleNamespace(
        head_dim=256,
        hidden_size=5120,
        linear_num_value_heads=48,
        num_kv_heads=4,
        num_qo_heads=24,
        num_layers=6,
        layer_types=layers,
        max_position=2048,
    )
    object.__setattr__(config, "model_config", model)
    engine = object.__new__(Engine)
    engine.ranks_per_gpu = 1
    engine._get_min_free_memory = lambda: 1 << 30
    element_bytes = 4 if precise else 2
    attention_bytes = (2 * 24 + 4) // tp * 256 * element_bytes + 512 * (1 + element_bytes)
    gate_bytes = (5120 + 48 // tp) * 2
    # Only offline BF16 groups need all four histories in one SDPA call.
    histories = 4 if offline and not precise else 1
    scratch_bytes = histories * 2048 * max(attention_bytes, gate_bytes)
    pages = engine._compute_kv_page_count(2 << 30, 0, config)
    page_bytes = 2 * 2 * (4 // tp) * 256 * element_bytes
    assert pages + 1 == ((1 << 30) - scratch_bytes) // page_bytes


def test_graph_replay_replaces_old_owners_with_spare_row():
    params = SamplingParams(max_tokens=4)
    resumed_request = Request(1, [5, 6, 7, 8, 9], params, table_row=2, cached_len=3)
    # Replay a one-row batch over four formerly active rows.
    decode = Batch([resumed_request], "decode")
    decode.padded_requests = [resumed_request] + [Request(-1, [0], params, table_row=4)] * 3
    decode.table_rows = torch.tensor([2, 4, 4, 4])
    runner = object.__new__(GraphRunner)
    runner.table_rows = torch.arange(4)
    for name in ("input_ids", "positions", "kv_write_slots"):
        setattr(runner, name, torch.zeros(4))
        setattr(decode, name, torch.ones(4))
    runner.decode_backend = Mock()
    runner.graphs = {4: Mock()}
    runner.logits = None
    decode.positions[0] = 10
    decode.rotary_positions = torch.tensor([7, 1, 1, 1])
    runner.replay(decode)
    assert runner.table_rows.tolist() == [2, 4, 4, 4]
    assert runner.positions.tolist() == [7, 1, 1, 1]
    assert decode.positions[0] == 10  # KV still counts all visual tokens.


@pytest.mark.parametrize("dtype,tp", [(torch.float32, 1), (torch.bfloat16, 1), (torch.bfloat16, 2)])
def test_resumed_sdpa_reads_physical_slots_and_masks_future_tokens(monkeypatch, dtype, tp):
    """After two cached tokens, query 2 sees tokens 0..2. A second prompt starts at zero."""
    from nanosgl.attention import SDPABackend

    monkeypatch.setattr("nanosgl.attention.get_tp_info", lambda: DistributedInfo(0, tp))
    shape = SimpleNamespace(reference=True, head_dim=2, num_qo_heads=2 * tp, num_kv_heads=tp)
    # Zero keys make attention a uniform mean. Physical slots hold values in reverse order.
    values = torch.tensor([4, 3, 2, 1], dtype=dtype).view(1, 2, 2, 1, 1).expand(-1, -1, -1, -1, 2)
    cache = SimpleNamespace(k=torch.zeros_like(values), v=values, store_kv=Mock())
    table = torch.tensor([[3, 2, 1, 0], [4, 5, -1, -1]])
    backend = SDPABackend(shape, cache, table)
    if tp > 1:
        backend.min_flash_blocks = 300  # Force the explicit mask for a short resumed chunk.
    resumed_request = Request(1, [1, 2, 3, 4], SamplingParams(), table_row=0, cached_len=2)
    fresh_request = Request(2, [8, 6], SamplingParams(), table_row=1)
    batch = Batch([resumed_request, fresh_request], "prefill")
    batch.kv_write_slots = torch.tensor([1, 0, 4, 5])
    backend.prepare_metadata(batch)
    batch.positions = torch.tensor([2, 3, 0, 1])
    q, k = torch.zeros(4, 2, 2, dtype=dtype), torch.zeros(4, 2, dtype=dtype)
    v = torch.tensor([3, 4, 8, 6], dtype=dtype)[:, None].expand(4, 2)
    result = backend.forward(q, k, v, 0, batch)
    expected = torch.tensor([2.0, 2.5, 8.0, 7.0], dtype=dtype)[:, None, None].expand_as(result)
    torch.testing.assert_close(result, expected)

    # A one-token continuation sees every key, even if the table row has
    # already been reassigned on the scheduler stream.
    resumed_request.cached_len = 3
    decode = Batch([resumed_request], "decode")
    decode.kv_write_slots = torch.tensor([0])
    backend.prepare_metadata(decode)
    table.fill_(-1)
    result = backend.forward(q[:1], k[:1], v[1:2], 0, decode)
    torch.testing.assert_close(result, torch.full_like(result, 2.5))


def test_tensor_parallel_sdpa_keeps_left_padding_mask_per_request(monkeypatch):
    """A short TP shard must keep the same batch dimension as its explicit mask."""
    from nanosgl.attention import SDPABackend

    monkeypatch.setattr("nanosgl.attention.get_tp_info", lambda: DistributedInfo(0, 2))
    shape = SimpleNamespace(reference=True, head_dim=2, num_qo_heads=4, num_kv_heads=2)
    table = torch.arange(4).view(2, 2)
    backend = SDPABackend(shape, SimpleNamespace(store_kv=Mock()), table)
    backend.min_flash_blocks = 300  # Exercise the small-shard branch on CPU.
    shape.vocab_size = 16
    engine = SimpleNamespace(
        page_table=table,
        attention={"prefill": backend},
        config=SimpleNamespace(model_config=shape, reference=True),
    )
    first = Request(0, [2, 6], SamplingParams(), table_row=0)
    second = Request(1, [0, 8], SamplingParams(), table_row=1, left_padding=1)
    batch = Batch([first, second], "prefill")
    batch.uniform, batch.padded_requests = True, batch.requests
    prepare_batch(engine, batch)

    # Equal scores give a running mean. The second prompt must never read 100.
    query = torch.zeros(4, 2, 2, dtype=torch.bfloat16)
    values = torch.tensor([2, 6, 100, 8], dtype=query.dtype)[:, None].expand(4, 2)
    output = backend.forward(query, torch.zeros_like(values), values, 0, batch)
    expected = torch.tensor([2, 4, 0, 8], dtype=query.dtype)
    torch.testing.assert_close(output, expected[:, None, None].expand_as(output))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "length,padding,tp",
    [(2048, 0, 1), (61, 1987, 1), (1, 2047, 1), (17, 0, 1), (17, 0, 2), (17, 0, 4)],
)
def test_resumed_bf16_sdpa_matches_reference_kernel(monkeypatch, length, padding, tp):
    """Compare a full second chunk to whole-prompt FlashAttention and a short tail to masked SDPA."""
    from nanosgl.attention import SDPABackend
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if (
        not torch.backends.cuda.is_flash_attention_available()
        or torch.cuda.get_device_capability()[0] < 8
    ):
        pytest.skip("BF16 FlashAttention required")
    shape = SimpleNamespace(reference=True, head_dim=256, num_qo_heads=24, num_kv_heads=4)
    total = 2048 + length
    q = torch.randn(total, 24, 256, device="cuda", dtype=torch.bfloat16)
    k, v = torch.randn(2, total, 4, 256, device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(total, device="cuda")
    request = Request(1, [0] * total, SamplingParams(), table_row=0, cached_len=2048)
    batch = Batch([request], "prefill")
    batch.positions = batch.kv_write_slots = slots[2048:]
    batch.prefill_padding = padding
    # Run each head shard on one GPU, including the small, explicitly masked
    # tail. The cache already contains the prefix and the current KV rows.
    outputs = []
    for rank in range(tp):
        monkeypatch.setattr("nanosgl.distributed._TP_INFO", DistributedInfo(rank, tp))
        local_q, local_k, local_v = [x.chunk(tp, 1)[rank].contiguous() for x in (q, k, v)]
        cache = SimpleNamespace(k=local_k[None, :, None], v=local_v[None, :, None], store_kv=Mock())
        backend = SDPABackend(shape, cache, slots[None])
        backend.prepare_metadata(batch)
        outputs.append(
            backend.forward(
                local_q[2048:], local_k[2048:].flatten(1), local_v[2048:].flatten(1), 0, batch
            )
        )

    query, keys, values = (x[None].transpose(1, 2) for x in (q, k, v))
    # On small GPU partitions even one query block per head fills the device.
    if length + padding == 2048 or shape.num_qo_heads >= backend.min_flash_blocks:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            expected = F.scaled_dot_product_attention(
                query, keys, values, is_causal=True, enable_gqa=True
            )[:, :, 2048:]
    else:
        # A short query can split KV across blocks, changing BF16 reduction order.
        expected = F.scaled_dot_product_attention(
            query[:, :, 2048:],
            keys.repeat_interleave(6, 1),
            values.repeat_interleave(6, 1),
            attn_mask=slots <= slots[2048:, None],
        )
    torch.testing.assert_close(
        torch.cat(outputs, dim=1), expected[0].transpose(0, 1), atol=0, rtol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_tensor_parallel_sdpa_keeps_whole_prompt_reduction(monkeypatch):
    """The tiny model has six query heads. Splitting them can change FlashAttention's KV split."""
    from nanosgl.attention import SDPABackend

    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 required")
    torch.manual_seed(42)
    length = 2774
    shape = SimpleNamespace(reference=True, head_dim=64, num_qo_heads=6, num_kv_heads=2)
    query = torch.randn(length, 6, 64, device="cuda", dtype=torch.bfloat16)
    key, value = torch.randn(2, length, 2, 64, device="cuda", dtype=torch.bfloat16)
    table = torch.arange(length, device="cuda")[None]
    request = Request(0, [1] * length, SamplingParams(), table_row=0)
    batch = Batch([request], "prefill")
    batch.kv_write_slots = table[0]

    def attend(size, rank):
        monkeypatch.setattr("nanosgl.distributed._TP_INFO", DistributedInfo(rank, size))
        backend = SDPABackend(shape, SimpleNamespace(store_kv=Mock()), table)
        backend.prepare_metadata(batch)
        shards = [tensor.chunk(size, 1)[rank].contiguous() for tensor in (query, key, value)]
        return backend.forward(*shards, 0, batch)

    assert torch.equal(torch.cat([attend(2, rank) for rank in range(2)], 1), attend(1, 0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sampler_matches_transformers_distribution():
    """Independent draws should agree in frequency, even though individual tokens differ."""
    from transformers import TopKLogitsWarper, TopPLogitsWarper

    draws = 100_000
    logits = torch.linspace(-2, 2, 32, device="cuda").expand(draws, -1).contiguous()
    # Transform one row, then draw many tokens. The serving kernel consumes one row per draw.
    top = TopKLogitsWarper(20)(None, logits[:1])
    probabilities = TopPLogitsWarper(0.95)(None, top).softmax(dim=-1)
    reference = torch.multinomial(probabilities[0], draws, replacement=True)
    args = BatchSamplingArgs(
        torch.ones(draws, device="cuda"),
        top_k=torch.full((draws,), 20, dtype=torch.int32, device="cuda"),
        top_p=torch.full((draws,), 0.95, device="cuda"),
    )
    sampled = sample(logits, args)
    expected = torch.bincount(reference, minlength=32) / draws
    observed = torch.bincount(sampled.long(), minlength=32) / draws
    assert torch.equal(observed > 0, probabilities[0] > 0)
    # Six standard deviations for the difference of two independent proportions.
    assert torch.all(
        (observed - expected).abs()
        <= 6 * (2 * probabilities[0] * (1 - probabilities[0]) / draws).sqrt()
    )


def test_reference_sampler_preserves_the_draw_across_partial_chunks():
    """Neither padding a prompt nor a tie at the top-k cutoff may move the seeded draw."""
    from transformers import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

    params = SamplingParams(temperature=0.8, top_k=3, top_p=0.95)
    request = Request(1, [1, 2, 3], params)
    logits = torch.tensor([[8, 2, 3, 2, 4, 1]], dtype=torch.bfloat16)
    excluded = torch.tensor([True, False, False, False, False, False])
    filtered = logits.float().masked_fill(excluded, -torch.inf)
    for warper in (TemperatureLogitsWarper(0.8), TopKLogitsWarper(3), TopPLogitsWarper(0.95)):
        filtered = warper(None, filtered)
    assert filtered.isfinite().sum() == 4

    def predict(end):
        request.scheduled_len = end
        args = prepare_sampling_args(Batch([request], "prefill"), logits.device, 6, reference=True)
        args.excluded = excluded
        return sample(logits, args)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        expected = [torch.multinomial(filtered.softmax(-1), 1).item() for _ in range(32)]
        torch.manual_seed(42)
        predict(1)
        predict(2)
        assert [predict(3).item() for _ in expected] == expected


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
        ),
    ],
)
def test_reference_sampler_draws_one_batched_multinomial(device):
    """Each vocabulary column must get the same random draw as in batched generate()."""
    from transformers import TopKLogitsWarper, TopPLogitsWarper

    params = SamplingParams(temperature=1, top_k=20, top_p=0.95)
    batch = Batch([Request(i, [i], params) for i in range(4)], "decode")
    args = prepare_sampling_args(batch, torch.device(device), 128, reference=True)
    logits = torch.arange(4 * 128, device=device).view(4, 128).float().sin().bfloat16()
    filtered = TopKLogitsWarper(20)(None, logits.float())
    filtered = TopPLogitsWarper(0.95)(None, filtered)
    with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
        torch.manual_seed(42)
        expected = torch.multinomial(filtered.softmax(-1), 1).flatten()
        torch.manual_seed(42)
        assert torch.equal(sample(logits, args), expected)
