"""Engine decisions, memory sizing, graph sizes, sampling, and the attention glue."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from nanosgl.config import Config, cuda_graph_sizes
from nanosgl.core import Batch, Request, SamplingParams
from nanosgl.distributed import DistributedInfo
from nanosgl.engine import (
    Engine,
    GraphRunner,
    largest_prefill,
    page_table_width,
    prepare_linear_metadata,
    prepare_sampling_args,
    resolve_engine_config,
    sample,
    warmup_slots,
)
from nanosgl.kvcache import KVCacheManager
from nanosgl.media import MAX_PATCHES
from nanosgl.scheduler import Scheduler


def config_with_context(context: int, **settings) -> Config:
    """A Config whose model allows ``context`` positions, with no checkpoint to read."""
    config = Config("unused", **settings)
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
    config = config_with_context(context, max_running_req=max_running_req, max_extend_tokens=2048)
    assert largest_prefill(config) == expected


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
    config = config_with_context(
        512,
        num_page_override=pages,
        page_size=page_size,
        max_running_req=rows,
        max_extend_tokens=budget,
    )
    lengths = largest_prefill(config)
    assert lengths == expected
    slots = warmup_slots(config, lengths)
    assert len(set(slots)) == sum(lengths)
    assert max(slots) < pages * page_size


@pytest.mark.parametrize("pages", [None, 3])
def test_whole_page_attention_reads_the_slots_written_by_warmup(pages):
    """The first two prompts leave unused space before the next physical page."""
    config = config_with_context(
        64,
        num_page_override=pages,
        page_size=16,
        attention_backend="trtllm",
        max_running_req=3,
        max_extend_tokens=5,
    )
    assert warmup_slots(config, largest_prefill(config)) == [0, 1, 16, 17, 32]


@pytest.mark.parametrize("page_size,context", [(64, 990), (64, 32), (256, 2000), (16, 990), (1, 7)])
def test_the_longest_request_fits_its_page_table_row(page_size, context):
    """Allocating the longest request stays inside its page-table row.

    Pages are allocated whole, so the last one may pass the context limit. On a GPU,
    a write past the end of the row is an out-of-bounds index that stops the engine.
    """
    config = config_with_context(context, page_size=page_size)
    page_table = torch.zeros((1, page_table_width(config)), dtype=torch.int32)
    manager = KVCacheManager(context // page_size + 1, page_size, page_table, "naive")
    longest = Request(0, [0] * (context - 1), SamplingParams(max_tokens=1), table_idx=0)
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
    initial_free, current_free, activations = 94 << 30, 34 << 30, 1 << 30
    engine._sync_get_memory = lambda: current_free

    pages = engine._determine_num_pages(initial_free, activations, config)
    page_bytes = 2 * 48 * (4 // ranks_per_gpu) * 128 * config.dtype.itemsize
    # All ranks together must leave room for the ratio's headroom and each one's
    # activation peak. The remaining capacity should miss that bound by <1 page/rank.
    remaining = current_free - pages * page_bytes * ranks_per_gpu
    reserved = (1 - config.memory_ratio) * initial_free + activations * ranks_per_gpu
    assert 0 <= remaining - reserved < page_bytes * ranks_per_gpu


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
    """Each visual forward is serial. All merged features can coexist with the decoder."""
    config = config_with_context(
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
    features = torch.empty(MAX_PATCHES // 4, 256, dtype=config.dtype)
    visual = Mock(return_value=SimpleNamespace(pooler_output=features))
    engine = object.__new__(Engine)
    engine.model = SimpleNamespace(model=SimpleNamespace(visual=visual))
    engine.device, engine.cpu_group = torch.device("cpu"), None
    engine.ranks_per_gpu = ranks_per_gpu
    free, before, peak = 256 << 20, 128 << 20, 48 << 20
    engine._sync_get_memory = lambda: free
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: before)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: before + peak)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)

    pages = engine._determine_num_pages(free, text_peak, config)
    visual.assert_called_once()
    pixels = visual.call_args.args[0]
    assert pixels.shape == (MAX_PATCHES, 3 * 2 * 4**2) and pixels.dtype == config.dtype
    assert visual.call_args.kwargs["grid_thw"].tolist() == [[1, 64, 128]]
    embeddings = 64 * 256 * config.dtype.itemsize
    per_tower = max(peak + embeddings, text_peak) + 3 * features.nbytes
    # A PP stage without a vision tower needs only its decoder activations.
    reserved = tp * per_tower + (pp - 1) * text_peak
    page_bytes = 2 * (4 // pp) * (2 // tp) * 64 * config.dtype.itemsize
    assert pages == (free - reserved) // (page_bytes * ranks_per_gpu)


def test_later_pipeline_stages_use_first_stages_vision_budget():
    """No encoder on stage one, but its KV capacity must match stage zero."""
    config = Config("unused", pp_info=DistributedInfo(1, 2))
    engine = object.__new__(Engine)
    engine.model = SimpleNamespace(model=SimpleNamespace(visual=None))
    engine.ranks_per_gpu = 1
    engine._max_over_ranks = Mock(return_value=128 << 20)
    assert engine._measure_vision_memory(config, 1 << 20) == 128 << 20
    engine._max_over_ranks.assert_called_once_with(0)


def test_fixed_kv_pool_skips_vision_profiling():
    """A page override should not allocate a full-size image during startup."""
    config = config_with_context(4096, num_page_override=64)
    model = config.model_config
    model.head_dim, model.num_kv_heads, model.num_layers = 64, 2, 4
    model.vision_config = object()
    engine = object.__new__(Engine)
    engine._measure_vision_memory = Mock()
    assert engine._determine_num_pages(0, 0, config) == 64
    engine._measure_vision_memory.assert_not_called()


@pytest.mark.parametrize(
    "limit,expected", [(0, []), (1, [1]), (3, [1, 2]), (8, [1, 2, 4, 8]), (20, [1, 2, 4, 8, 16])]
)
def test_cuda_graph_sizes_respect_the_requested_limit(limit, expected):
    """Graph sizes are 1, 2, 4, then multiples of 8, none above the limit. A limit of 0: none."""
    assert cuda_graph_sizes(limit) == expected


def test_decode_batches_pad_to_the_next_captured_size():
    """A decode batch pads to the smallest captured size that holds it. Nothing else is padded."""
    runner = object.__new__(GraphRunner)
    runner.graph_bs_list, runner.max_graph_bs, runner.dummy_req = [1, 4], 4, "padding"

    def padded_size(size, phase="decode"):
        """The padded size the runner gives a batch of ``size`` requests."""
        batch = Batch(["request"] * size, phase)
        runner.pad_batch(batch)
        return batch.padded_size

    # Five requests exceed every captured graph, so that batch runs eagerly, unpadded.
    assert [padded_size(n) for n in (1, 2, 3, 4, 5)] == [1, 4, 4, 4, 5]
    assert padded_size(2, "prefill") == 2  # Graphs replay decode only.


def sampling_args(*params, vocab_size):
    """The BatchSamplingArgs of a decode batch whose requests have these SamplingParams."""
    requests = [SimpleNamespace(sampling_params=p) for p in params]
    return prepare_sampling_args(Batch(requests, "decode"), torch.device("cpu"), vocab_size)


def test_mixed_sampling_keeps_greedy_tied_maxima_deterministic(monkeypatch):
    """A greedy request batched with a sampled one still gets argmax's first of two tied maxima."""
    import flashinfer.sampling as sampling

    args = sampling_args(
        SamplingParams(temperature=0, top_p=0.5),
        SamplingParams(temperature=1),
        vocab_size=3,
    )
    logits = torch.tensor([[5.0, 5.0, 0.0], [0.0, 0.0, 5.0]])
    monkeypatch.setattr(sampling, "softmax", lambda values, *a, **kw: values.softmax(-1))
    monkeypatch.setattr(sampling, "top_p_sampling_from_probs", lambda *a: torch.tensor([1, 2]))
    # The sampler deliberately selects the *other* tied maximum for row 0.
    # Exact greedy semantics require argmax's first index, even in this batch.
    assert sample(logits, args).tolist() == [0, 2]


SAMPLERS = [
    "sampling_from_probs",
    "top_k_sampling_from_probs",
    "top_p_sampling_from_probs",
    "top_k_top_p_sampling_from_probs",
]


@pytest.mark.parametrize(
    "top_k,top_p,sampler", list(zip([-1, 5, -1, 5], [1.0, 1.0, 0.5, 0.5], SAMPLERS))
)
def test_each_filter_reaches_its_sampler_with_tempered_probabilities(
    monkeypatch, top_k, top_p, sampler
):
    """Each combination of top-k and top-p calls its own sampler, on softmax(logits / T)."""
    import flashinfer.sampling as sampling

    args = sampling_args(SamplingParams(0.5, top_k=top_k, top_p=top_p), vocab_size=10)
    calls = []

    def fake(name):
        """A sampler called ``name`` that records its call and returns token 7."""

        def sampler(probs, *filters):
            """Record the probabilities and the filter tensors it was given."""
            calls.append((name, probs, filters))
            return torch.tensor([7])

        return sampler

    monkeypatch.setattr(sampling, "softmax", lambda x, t, **kw: (x / t.unsqueeze(1)).softmax(-1))
    for name in SAMPLERS:
        monkeypatch.setattr(sampling, name, fake(name))
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    assert sample(logits, args).tolist() == [7]
    ((name, probs, filters),) = calls
    assert name == sampler
    torch.testing.assert_close(probs, (logits / 0.5).softmax(-1))
    expected = ([[5]] if top_k > 0 else []) + ([[0.5]] if top_p < 1 else [])
    assert [values.tolist() for values in filters] == expected


def test_top_k_above_the_vocabulary_filters_nothing():
    """A top_k of the vocabulary size or more is clamped, and dropped when no request filters.

    The HTTP API accepts any integer. One too large for int32 would stop the scheduler.
    """

    def top_k(*values):
        """The top_k tensor of a batch with these top_k values, or None."""
        params = [SamplingParams(temperature=1, top_k=value) for value in values]
        return sampling_args(*params, vocab_size=100).top_k

    assert top_k(2**40, 100, -1) is None
    assert top_k(2**40, 5).tolist() == [100, 5]


@pytest.mark.parametrize("rank", [0, 1])
def test_only_the_last_tp_rank_samples_and_every_rank_receives_its_tokens(monkeypatch, rank):
    """Under TP only the last rank runs the sampler, and its tokens are broadcast to the others."""
    import nanosgl.engine as engine

    eng = object.__new__(Engine)
    eng.config = Config("unused", tp_info=DistributedInfo(rank, 2))
    eng.device, eng.stream = torch.device("cpu"), "engine stream"
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: "engine stream")
    eng.graph_runner = SimpleNamespace(can_use_cuda_graph=lambda batch: False)
    eng.model, eng.attn_backend = Mock(return_value=torch.zeros(1, 4)), None
    sampler, broadcast = Mock(return_value=torch.tensor([3])), Mock()
    monkeypatch.setattr(engine, "sample", sampler)
    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **kw: self)
    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=lambda stream: None))
    request = Request(42, [1, 2, 3], SamplingParams(max_tokens=2), table_idx=0)
    eng.forward_batch(Batch([request], "decode"), None)
    assert sampler.called == (rank == 1)
    assert broadcast.call_args.kwargs["src"] == 1


def test_trtllm_workspace_starts_with_zeroed_synchronization_counters(monkeypatch):
    """The TRT-LLM workspace is zero-filled even when torch.empty returns recycled memory."""
    from nanosgl.attention import TRTLLMBackend

    empty = torch.empty

    def dirty_empty(*args, **kwargs):
        """torch.empty over recycled memory: stale semaphore values in place of zeros."""
        return empty(*args, **kwargs).fill_(1)

    monkeypatch.setattr(torch, "empty", dirty_empty)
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
    from nanosgl.attention import PagedAttentionMetadata, TRTLLMBackend

    # Each request occupies a full QKV row, so Q's batch stride exceeds its width.
    qkv = torch.arange(24, dtype=torch.float32).view(2, 12)
    q, k, v = qkv.split(4, dim=-1)
    q = q.view(2, 2, 2)
    assert not q.is_contiguous()

    def dense_decode(*, query, **kwargs):
        """A kernel that reads packed [request, head, feature] rows, whatever the batch stride."""
        heads, head_dim = query.shape[1:]
        return query.as_strided(query.shape, (heads * head_dim, head_dim, 1)).clone()

    monkeypatch.setattr(flashinfer.decode, "trtllm_batch_decode_with_kv_cache", dense_decode)
    backend = object.__new__(TRTLLMBackend)
    backend.workspace_buffer = torch.empty(0)
    backend.scale = 1.0
    backend.kvcache = SimpleNamespace(store_kv=Mock(), k=[k], v=[v])
    batch = Batch([], "decode")
    batch.out_loc = torch.tensor([0, 1])
    batch.attn_metadata = PagedAttentionMetadata(
        cu_seqlens_k=torch.tensor([0, 1, 2]),
        cu_seqlens_q=torch.tensor([0, 1, 2]),
        cache_seqlens=torch.tensor([1, 1]),
        max_seqlen_k=1,
        max_seqlen_q=1,
        page_table=torch.tensor([[0], [1]]),
    )
    output = backend.forward(q, k, v, 0, batch)
    assert torch.equal(output, q)
    backend.kvcache.store_kv.assert_called_once_with(k, v, batch.out_loc, 0)


def test_graph_page_table_keeps_a_partial_final_page():
    """With a context shorter than one page, the graph's page table still has one column."""
    from nanosgl.attention import TRTLLMBackend

    backend = object.__new__(TRTLLMBackend)
    backend.kvcache = SimpleNamespace(device=torch.device("cpu"))
    backend.page_size, backend.capture = 64, None
    backend.init_capture_graph(max_seq_len=32, bs_list=[1, 4])
    assert backend.capture.page_table.shape == (4, 1)


@pytest.mark.parametrize("precise", [False, True])
def test_hybrid_memory_budget_uses_the_busiest_full_attention_stage(precise):
    """Two full layers on stage one determine page capacity even for a linear-only stage."""
    config = Config(
        "unused",
        pp_info=DistributedInfo(0, 2),
        memory_ratio=1.0,
        max_extend_tokens=512,
        fp32_decoder=precise,
    )
    layers = ("linear_attention",) * 4 + ("full_attention",) * 2
    model = SimpleNamespace(
        head_dim=256,
        num_kv_heads=4,
        num_qo_heads=24,
        num_layers=6,
        layer_types=layers,
        max_position=2048,
    )
    object.__setattr__(config, "model_config", model)
    engine = object.__new__(Engine)
    engine.ranks_per_gpu = 1
    engine._sync_get_memory = lambda: 1 << 30
    width = 4 if precise else 2
    scratch = 2048 * ((2 * 24 + 4) * 256 * width + 512 * (1 + width))
    assert engine._determine_num_pages(2 << 30, 0, config) == ((1 << 30) - scratch) // (
        2 * 2 * 4 * 256 * width
    )


def test_chunk_and_decode_capture_freeze_slot_ownership():
    """A continuing prompt and a new owner of a dirty row can share the same prefill."""
    pool = SimpleNamespace(conv=torch.empty(0))
    params = SamplingParams(max_tokens=4)
    a = Request(1, [5, 6, 7, 8, 9], params, table_idx=2, cached_len=3)
    b = Request(2, [5, 6, 7], params, table_idx=0)
    batch = Batch([a, b], "prefill")
    batch.padded_reqs = batch.reqs
    prepare_linear_metadata(batch, pool)
    a.advance_after_forward()
    b.advance_after_forward()
    assert batch.state_pool is pool
    assert batch.linear_metadata.prefill == [(2, slice(0, 2), True), (0, slice(2, 5), False)]

    # Replay a one-row batch over four formerly active rows.
    decode = Batch([a], "decode")
    decode.padded_reqs = [a] + [Request(-1, [0], params, table_idx=4)] * 3
    prepare_linear_metadata(decode, pool)
    runner = object.__new__(GraphRunner)
    runner.state_slots = torch.arange(4, dtype=torch.int32)
    for name in ("input_ids", "positions", "out_loc"):
        setattr(runner, name, torch.zeros(4))
        setattr(decode, name, torch.ones(4))
    runner.attn_backend = Mock()
    runner.graph_map = {4: Mock()}
    runner.logits = None
    decode.positions[0] = 10
    decode.rotary_positions = torch.tensor([7, 1, 1, 1])
    runner.replay(decode)
    assert runner.state_slots.tolist() == [2, -1, -1, -1]
    assert runner.positions.tolist() == [7, 1, 1, 1]
    assert decode.positions[0] == 10  # KV still counts all visual tokens.


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_resumed_sdpa_reads_physical_slots_and_masks_future_tokens(monkeypatch, dtype):
    """After two cached tokens, query 2 sees tokens 0..2. A second prompt starts at zero."""
    from nanosgl.attention import SDPABackend

    monkeypatch.setattr("nanosgl.attention.get_tp_info", lambda: DistributedInfo(0, 1))
    shape = SimpleNamespace(head_dim=2, num_qo_heads=2, num_kv_heads=1)
    # Zero keys make attention a uniform mean. Physical slots hold values in reverse order.
    values = torch.tensor([4, 3, 2, 1], dtype=dtype).view(1, 2, 2, 1, 1).expand(-1, -1, -1, -1, 2)
    cache = SimpleNamespace(k=torch.zeros_like(values), v=values, store_kv=Mock())
    table = torch.tensor([[3, 2, 1, 0], [4, 5, -1, -1]])
    backend = SDPABackend(shape, cache, table)
    a = Request(1, [1, 2, 3, 4], SamplingParams(), table_idx=0, cached_len=2)
    b = Request(2, [8, 6], SamplingParams(), table_idx=1)
    batch = Batch([a, b], "prefill")
    batch.out_loc = torch.tensor([1, 0, 4, 5])
    backend.prepare_metadata(batch)
    batch.positions = torch.tensor([2, 3, 0, 1])
    q, k = torch.zeros(4, 2, 2, dtype=dtype), torch.zeros(4, 2, dtype=dtype)
    v = torch.tensor([3, 4, 8, 6], dtype=dtype)[:, None].expand(4, 2)
    result = backend.forward(q, k, v, 0, batch)
    expected = torch.tensor([2.0, 2.5, 8.0, 7.0], dtype=dtype)[:, None, None].expand_as(result)
    torch.testing.assert_close(result, expected)

    # A one-token continuation sees every key, even if the table row has
    # already been reassigned on the scheduler stream.
    a.cached_len = 3
    decode = Batch([a], "decode")
    decode.out_loc = torch.tensor([0])
    backend.prepare_metadata(decode)
    table.fill_(-1)
    result = backend.forward(q[:1], k[:1], v[1:2], 0, decode)
    torch.testing.assert_close(result, torch.full_like(result, 2.5))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("length,padding", [(2048, 0), (17, 0), (61, 1987), (1, 2047)])
def test_resumed_bf16_sdpa_matches_reference_kernel(monkeypatch, length, padding):
    """Compare a full second chunk to whole-prompt FlashAttention and a short tail to masked SDPA."""
    from nanosgl.attention import SDPABackend
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if (
        not torch.backends.cuda.is_flash_attention_available()
        or torch.cuda.get_device_capability()[0] < 8
    ):
        pytest.skip("BF16 FlashAttention required")
    monkeypatch.setattr("nanosgl.attention.get_tp_info", lambda: DistributedInfo(0, 1))
    shape = SimpleNamespace(head_dim=256, num_qo_heads=24, num_kv_heads=4)
    total = 2048 + length
    q = torch.randn(total, 24, 256, device="cuda", dtype=torch.bfloat16)
    k, v = torch.randn(2, total, 4, 256, device="cuda", dtype=torch.bfloat16)
    # The cache already contains the prefix and the current KV rows.
    cache = SimpleNamespace(k=k[None, :, None], v=v[None, :, None], store_kv=Mock())
    slots = torch.arange(total, device="cuda")
    backend = SDPABackend(shape, cache, slots[None])
    req = Request(1, [0] * total, SamplingParams(), table_idx=0, cached_len=2048)
    batch = Batch([req], "prefill")
    batch.positions = batch.out_loc = slots[2048:]
    batch.prefill_padding = padding
    backend.prepare_metadata(batch)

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
    # Leave Nano on automatic dispatch so a mask that changes kernels is visible.
    actual = backend.forward(q[2048:], k[2048:].flatten(1), v[2048:].flatten(1), 0, batch)
    torch.testing.assert_close(actual, expected[0].transpose(0, 1), atol=0, rtol=0)
