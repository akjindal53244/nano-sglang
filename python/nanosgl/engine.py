"""One GPU: load the model, size the KV pool, run a batch, and sample the next tokens.

Read Engine.forward_batch first. A decode batch replays a captured CUDA graph when
one fits; everything else runs the model eagerly. Engine.__init__ is mostly memory
accounting: KV storage gets what the weights and the largest text and vision passes leave free.
"""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass, replace
from datetime import timedelta
from itertools import accumulate, chain
from math import isqrt

import torch
from nanosgl.attention import create_attention_backends
from nanosgl.config import Config, get_cuda_graph_sizes
from nanosgl.core import Batch, Request, SamplingParams
from nanosgl.distributed import (
    DistributedInfo,
    get_stage_layers,
    reset_parallel_info,
    set_parallel_info,
)
from nanosgl.gdn import RecurrentStatePool
from nanosgl.kvcache import PagedKVCache
from nanosgl.model import DecoderForCausalLM, load_weights
from nanosgl.utils import (
    align_ceil,
    div_ceil,
    div_even,
    format_memory,
    init_logger,
    use_default_dtype,
)
from tqdm import tqdm

logger = init_logger(__name__)


@dataclass
class BatchSamplingArgs:
    """Per-request filters have shape [B]. The shared exclusion mask has shape [vocab].

    B counts real requests. Graph padding is removed before sampling.
    A missing tensor means the whole batch can skip that operation.
    """

    temperatures: torch.Tensor | None  # Only used by the FlashInfer sampler.
    top_k: torch.Tensor | None = None
    top_p: torch.Tensor | None = None
    greedy_mask: torch.Tensor | None = None
    excluded: torch.Tensor | None = None  # [vocab] unusable tokens for this model.
    per_request_params: list[SamplingParams] | None = None


def make_device_tensor(data: list, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Send a list to the GPU without waiting: pinned memory makes the copy asynchronous."""
    return torch.tensor(data, dtype=dtype, pin_memory=device.type == "cuda").to(
        device, non_blocking=True
    )


def prepare_sampling_args(
    batch: Batch, device: torch.device, vocab_size: int, *, reference=False
) -> BatchSamplingArgs:
    """Collect the batch's sampling settings as tensors, leaving out filters nobody uses."""
    # A partial prompt emits nothing. Treat its unused prediction as greedy
    # so chunking a request that runs alone consumes no extra draws. In a
    # batch, the sampled rows share a generator and draw in request order.
    sampling_params = [
        SamplingParams()
        if batch.is_prefill and request.is_intermediate_prefill
        else request.sampling_params
        for request in batch.requests
    ]
    greedy_flags = [param.is_greedy for param in sampling_params]
    if all(greedy_flags):
        return BatchSamplingArgs(temperatures=None)

    if reference:
        return BatchSamplingArgs(temperatures=None, per_request_params=sampling_params)

    MIN_TOP_P = MIN_TEMPERATURE = 1e-6
    temperature_values = [
        1.0 if param.is_greedy else max(param.temperature, MIN_TEMPERATURE)
        for param in sampling_params
    ]
    # A top_k of the whole vocabulary filters nothing. Clamp: a client may send any integer.
    top_k_values = [
        min(param.top_k, vocab_size) if param.top_k >= 1 else vocab_size
        for param in sampling_params
    ]
    top_p_values = [min(max(param.top_p, MIN_TOP_P), 1.0) for param in sampling_params]
    temperatures = make_device_tensor(temperature_values, torch.float32, device)
    top_k, top_p = None, None
    if any(top_k_value != vocab_size for top_k_value in top_k_values):
        top_k = make_device_tensor(top_k_values, torch.int32, device)
    if any(probability < 1.0 for probability in top_p_values):
        top_p = make_device_tensor(top_p_values, torch.float32, device)
    greedy_mask = (
        make_device_tensor(greedy_flags, torch.bool, device) if any(greedy_flags) else None
    )
    return BatchSamplingArgs(temperatures, top_k=top_k, top_p=top_p, greedy_mask=greedy_mask)


def sample_with_torch(logits: torch.Tensor, params: SamplingParams) -> torch.Tensor:
    """Filter [B, vocab] logits in logit space and draw in vocabulary order."""
    if params.is_greedy:
        return logits.argmax(dim=-1)
    scores = logits.float() / max(params.temperature, 1e-6)
    if 0 < params.top_k < scores.size(-1):
        # Keep ties at the kth logit, including those outside the topk indices.
        threshold = scores.topk(params.top_k).values[:, -1:]
        scores = scores.masked_fill(scores < threshold, -torch.inf)
    if params.top_p < 1:
        # For a single sample, multinomial draws one exponential per token.
        # Restore ID order so the same seed pairs each token with the same noise.
        ordered, ids = scores.sort()
        discard = ordered.softmax(-1).cumsum(-1) <= 1 - params.top_p
        discard[:, -1] = False
        scores = scores.masked_fill(discard.scatter(1, ids, discard), -torch.inf)
    return torch.multinomial(scores.softmax(-1), 1).squeeze(1)


@torch.cuda.nvtx.range("Sampler")
def sample(logits: torch.Tensor, args: BatchSamplingArgs) -> torch.Tensor:
    """logits [B, vocab] -> token IDs [B]."""
    if args.excluded is not None:
        # Broadcast [vocab] across all B rows. The out-of-place mask keeps the
        # raw scores intact for parity checks and reusable graph buffers.
        logits = logits.masked_fill(args.excluded, -torch.inf)
    if args.per_request_params is not None:
        params = args.per_request_params[0]
        if all(p == params for p in args.per_request_params):
            return sample_with_torch(logits, params)
        return torch.cat(
            [
                sample_with_torch(row, params)
                for row, params in zip(logits.split(1), args.per_request_params, strict=True)
            ]
        )
    if args.temperatures is None:
        return logits.argmax(dim=-1)
    import flashinfer.sampling as sampling

    # Each temperature scales one full row before softmax over vocabulary.
    probabilities = sampling.softmax(logits.float(), args.temperatures)  # [B, vocab]
    if args.top_k is None and args.top_p is None:
        sampled_ids = sampling.sampling_from_probs(probabilities)
    elif args.top_p is None:
        sampled_ids = sampling.top_k_sampling_from_probs(probabilities, args.top_k)
    elif args.top_k is None:
        sampled_ids = sampling.top_p_sampling_from_probs(probabilities, args.top_p)
    else:
        sampled_ids = sampling.top_k_top_p_sampling_from_probs(
            probabilities, args.top_k, args.top_p
        )
    if args.greedy_mask is not None:
        # All three arguments are [B]. Greedy rows take argmax's first tied
        # maximum, while stochastic rows keep their sampled token.
        sampled_ids = torch.where(args.greedy_mask, logits.argmax(dim=-1), sampled_ids)
    return sampled_ids


def prepare_batch(engine: Engine, batch: Batch, device: torch.device, vocab_size: int) -> None:
    """Build model inputs from the same page-table rows for warm-up and serving."""
    requests = batch.padded_requests
    # Flatten in request order. If row 7 resumes at position 4 with three
    # tokens and row 2 starts with two, the paired indices are
    # rows [7, 7, 7, 2, 2] and positions [4, 5, 6, 0, 1].
    positions = list(
        chain(*(range(request.cached_len, request.scheduled_len) for request in requests))
    )
    table_rows_per_token = list(
        chain(*([request.table_row] * request.num_new_tokens for request in requests))
    )
    batch.positions = make_device_tensor(positions, torch.int32, device)
    if batch.uniform and batch.is_decode:
        start = requests[0].table_row
        if all(r.table_row == start + i for i, r in enumerate(requests)):
            batch.state_slice = slice(start, start + batch.size)
    if batch.uniform and any(r.left_padding for r in requests):
        # [B, 1, L, S]: query i sees only real keys up to its own position.
        left = make_device_tensor([r.left_padding for r in requests], torch.int32, device)
        keys = torch.arange(requests[0].scheduled_len, device=device)
        queries = batch.positions.view(batch.size, -1)
        batch.attention_mask = (keys >= left[:, None, None, None]) & (
            keys <= queries[:, None, :, None]
        )
        if batch.is_prefill:
            batch.rotary_positions = (queries - left[:, None]).clamp_min(0).flatten()
    if batch.is_prefill and any(request.media is not None for request in requests):
        # Slice the full grid, even inside an image. expand broadcasts
        # text positions [length] to [3, length] without copying them.
        rotary_positions = []
        for request in requests:
            start, end = request.cached_len, request.scheduled_len - request.left_padding
            coordinates = (
                request.media.rotary_positions[:, start:end]
                if request.media is not None
                else torch.arange(start, end).expand(3, -1)
            )
            if request.left_padding:
                coordinates = torch.nn.functional.pad(coordinates, (request.left_padding, 0))
            rotary_positions.append(coordinates)
        cpu_rotary_positions = torch.empty(
            3, len(positions), dtype=torch.long, pin_memory=device.type == "cuda"
        )
        # Concatenate along the token axis, keeping time, height and width separate.
        torch.cat(rotary_positions, dim=1, out=cpu_rotary_positions)  # [3, T]
        batch.rotary_positions = cpu_rotary_positions.to(device, non_blocking=True)
    elif batch.is_decode and any(request.rope_delta for request in requests):
        batch.rotary_positions = make_device_tensor(
            [request.cached_len + request.rope_delta for request in requests],
            torch.int32,
            device,
        )
    token_rows = make_device_tensor(table_rows_per_token, torch.int64, device)
    # Two [T] index tensors select T pairs from [request slots, context length].
    batch.kv_write_slots = engine.page_table[token_rows, batch.positions.long()]
    batch.table_rows = make_device_tensor(
        [request.table_row for request in requests], torch.int64, device
    )
    if batch.is_prefill:  # Prompt tokens come from CPU; decode reads next_tokens instead.
        prompt_chunks = (
            request.input_ids[request.cached_len : request.scheduled_len]
            for request in batch.requests
        )
        batch.input_ids = make_device_tensor(list(chain(*prompt_chunks)), torch.int32, device)
        # For lengths [3, 2], the last hidden states are rows [2, 4].
        # Selecting those rows before the LM head reduces [T, H] to [B, H].
        chunk_ends = accumulate(request.num_new_tokens for request in batch.requests)
        batch.last_token_indices = make_device_tensor(
            [end - 1 for end in chunk_ends], torch.int64, device
        )
    engine.attention[batch.phase].prepare_metadata(batch)
    batch.state_pool = getattr(engine, "state_pool", None)
    batch.sampling_args = prepare_sampling_args(
        batch, device, vocab_size, reference=engine.config.reference
    )


class GraphRunner:
    """Capture decode once per batch size; replay it with new inputs in fixed buffers.

    A decode step launches hundreds of small kernels. A CUDA graph records them and
    replays them in one call, without Python or PyTorch dispatch in between.
    """

    def __init__(self, engine: Engine):
        """Capture largest first. The smaller graphs reuse its memory pool and buffers."""
        config, device = engine.config, engine.device
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        batch_sizes = config.cuda_graph_bs
        if batch_sizes is None:
            # Capturing every size costs startup time. Larger batches run eagerly.
            batch_sizes = get_cuda_graph_sizes(min(256, config.max_running_req))
        batch_sizes = sorted({size for size in batch_sizes if size > 0}, reverse=True)
        if not batch_sizes:
            logger.info("CUDA graphs disabled")
            return

        self.decode_backend = engine.attention["decode"]
        model, state_pool = engine.model, engine.state_pool
        # Padding reads and writes a spare page after the request pool.
        padding_slot = engine.num_pages * config.page_size
        self.padding_request = Request(
            -1, [0], SamplingParams(max_tokens=1), config.max_running_req
        )
        engine.page_table[self.padding_request.table_row].fill_(padding_slot)
        # All graphs use slices of the same fixed-address inputs.
        capacity = batch_sizes[0]
        self.input_ids = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.positions = torch.zeros_like(self.input_ids)
        self.kv_write_slots = torch.full_like(self.input_ids, padding_slot)
        self.table_rows = None
        if state_pool is not None:
            self.table_rows = torch.full(
                (capacity,), self.padding_request.table_row, dtype=torch.int64, device=device
            )
        self.logits = None  # Only the last pipeline stage has a vocabulary head.
        if model.lm_head is not None:
            dtype = model.lm_head.weight.dtype
            vocab_size = config.model_config.vocab_size
            self.logits = torch.empty(capacity, vocab_size, dtype=dtype, device=device)

        self.decode_backend.init_capture_graph(
            max_seq_len=engine.max_context_len, max_batch_size=capacity
        )
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        logger.info(f"Capturing CUDA graphs for batch sizes {batch_sizes}")
        free_memory = torch.cuda.mem_get_info(device)[0]

        graph_pool = None
        for batch_size in tqdm(
            batch_sizes,
            desc="Capturing graphs",
            disable=config.world.rank != 0,
        ):
            batch = Batch(requests=[self.padding_request] * batch_size, phase="decode")
            batch.padded_requests = batch.requests
            if self.table_rows is not None:
                batch.state_pool = state_pool
                batch.table_rows = self.table_rows[:batch_size]
            self.decode_backend.prepare_for_capture(batch)
            batch.input_ids, batch.positions = (
                self.input_ids[:batch_size],
                self.positions[:batch_size],
            )
            batch.kv_write_slots = self.kv_write_slots[:batch_size]

            def run_decode() -> None:
                """One decode forward over the fixed buffers: the kernels a graph records."""
                logits = model(batch, self.decode_backend)
                if logits is not None:
                    self.logits[:batch_size] = logits

            run_decode()  # A warmup outside the graph performs one-time kernel setup.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=graph_pool, stream=engine.stream):
                run_decode()
            if graph_pool is None:
                graph_pool = graph.pool()
            self.graphs[batch_size] = graph

        graph_memory = free_memory - torch.cuda.mem_get_info(device)[0]
        logger.info(f"CUDA graphs use {format_memory(graph_memory)}")

    def pad_batch(self, batch: Batch) -> None:
        """Round decode up to the smallest graph that fits. Oversized batches run eagerly."""
        batch.padded_requests = batch.requests
        if batch.is_decode:
            graph_size = min(
                (size for size in self.graphs if size >= batch.size), default=batch.size
            )
            padding = graph_size - batch.size
            if padding:
                batch.padded_requests = batch.requests + [self.padding_request] * padding

    def replay(self, batch: Batch) -> torch.Tensor | None:
        """Return logits [batch.size, vocab], or None on all but the last pipeline stage."""
        padded_size = batch.padded_size
        self.input_ids[:padded_size] = batch.input_ids
        # KV slots already used the logical positions. A captured decode
        # reads the shared (time = row = column) position of the new text.
        self.positions[:padded_size] = (
            batch.rotary_positions if batch.rotary_positions is not None else batch.positions
        )
        self.kv_write_slots[:padded_size] = batch.kv_write_slots
        if self.table_rows is not None:
            self.table_rows[:padded_size].copy_(batch.table_rows)
        self.decode_backend.prepare_for_replay(batch)
        self.graphs[padded_size].replay()
        return None if self.logits is None else self.logits[: batch.size]


def plan_warmup_lengths(config: Config) -> list[int]:
    """Prompt lengths of a prefill at least as large as any batch the scheduler can form.

    Activations grow with tokens and logits with requests, so take both limits:
    the whole prefill budget, spread over every request row, with each prompt
    leaving room for one output token.
    """
    remaining_pages = config.num_page_override
    # Every admitted request needs at least one private page for its new tokens.
    num_requests = (
        config.max_running_req
        if remaining_pages is None
        else min(config.max_running_req, remaining_pages)
    )
    # A full decode batch: a token per row.
    remaining_tokens = max(config.max_extend_tokens, num_requests)
    max_prompt_len = max(config.max_seq_len - 1, 1)
    lengths = []
    for remaining_requests in range(num_requests, 0, -1):
        # Leave a fair share of both tokens and whole pages to each later row.
        # For example, five 16-token pages can warm three rows of 16, 32, 32.
        length = min(max_prompt_len, remaining_tokens // remaining_requests)
        if remaining_pages is not None:
            length = min(length, (remaining_pages // remaining_requests) * config.page_size)
            remaining_pages -= div_ceil(length, config.page_size)
        lengths.append(length)
        remaining_tokens -= length
    return lengths[::-1]


def assign_warmup_slots(config: Config, lengths: list[int]) -> list[int]:
    """Give each token a distinct KV slot, even when logical positions repeat."""
    # TRT-LLM reads page numbers. Other prefill backends can address individual
    # slots, so short warm-up rows can share a page to keep this allocation small.
    alignment = config.page_size if config.attention_backend.startswith("trtllm") else 1
    slots, start = [], 0
    for length in lengths:
        slots.extend(range(start, start + length))
        start += align_ceil(length, alignment)
    return slots


def compute_page_table_width(config: Config) -> int:
    """Token slots in one request's page-table row.

    Allocation fills a row one whole page at a time, so the last page of the longest
    request may pass the context limit.
    """
    return align_ceil(config.max_seq_len, config.page_size)


class Engine:
    """One rank's model, KV pool, page table, attention backend, and CUDA graphs.

    Under TP or PP every rank builds an Engine from the same Config and its own rank.
    """

    def __init__(self, config: Config):
        """Load the model, measure what a prefill needs, and give the memory left to KV."""
        set_parallel_info(config.tp_info, config.world)
        self.config = config = resolve_engine_config(config.resolve_model_defaults())

        # One GPU per rank normally. With fewer GPUs than ranks, ranks share them.
        num_gpus = torch.cuda.device_count()
        if num_gpus == 0:
            raise RuntimeError("nanosgl needs a CUDA GPU: its kernels have no CPU path")
        self.ranks_per_gpu = div_ceil(config.world.size, num_gpus)
        self.device = torch.device(f"cuda:{config.world.rank % num_gpus}")
        torch.cuda.set_device(self.device)
        if config.reference:
            logger.info("Qwen reference mode batches aligned requests with eager SDPA")
        elif config.model_config.is_qwen3_5 and not config.fp32_decoder:
            logger.warning("Experimental batched Qwen execution can change BF16 scores and replies")
        torch.manual_seed(42)
        self.stream = torch.cuda.Stream()
        torch.cuda.set_stream(self.stream)

        self.cpu_group = self._initialize_communication(config)
        initial_free_memory = self._get_min_free_memory()
        logger.info(f"Free memory before loading model: {format_memory(initial_free_memory)}")

        # Allocate parameters on the GPU, then copy each checkpoint shard into place.
        with torch.device(self.device), use_default_dtype(config.dtype):
            self.model = DecoderForCausalLM(
                config.model_config,
                pp=config.pp_info,
                max_seq_len=config.max_seq_len,
            )
        load_weights(self.model, config.model_path, config.model_config, config.pp_info)
        self.state_pool = None
        if self.model.num_linear_layers:
            self.state_pool = RecurrentStatePool(
                config.model_config,
                self.model.num_linear_layers,
                config.max_running_req + 1,  # The same spare row as the page table.
                self.device,
                config.decoder_dtype,
            )
            pool = self.state_pool
            logger.info(
                f"Recurrent state uses {format_memory(pool.conv_states.nbytes + pool.recurrent_states.nbytes)}"
            )

        # Page-table rows cover every position the model allows; KV capacity may
        # turn out smaller. A row holds physical token slots, not page numbers.
        # The extra row feeds graph padding.
        self.page_table = torch.zeros(
            (config.max_running_req + 1, compute_page_table_width(config)),
            dtype=torch.int32,
            device=self.device,
        )
        # One latest sample per request row, plus a zero for graph padding.
        self.next_tokens = torch.zeros(len(self.page_table), dtype=torch.int32, device=self.device)
        # Size KV last: first run the largest prefill on a small pool and measure it.
        warmup_lengths = plan_warmup_lengths(config)
        warmup_slots = assign_warmup_slots(config, warmup_lengths)
        self.kv_cache = PagedKVCache(
            num_kv_heads=config.model_config.num_kv_heads,
            num_layers=self.model.num_full_layers,
            head_dim=config.model_config.head_dim,
            num_pages=div_ceil(warmup_slots[-1] + 1, config.page_size),
            page_size=config.page_size,
            device=self.device,
            dtype=config.decoder_dtype,
        )
        self.attention = create_attention_backends(
            config.attention_backend,
            config.model_config,
            self.kv_cache,
            self.page_table,
            config.page_size,
        )
        activation_memory = self._measure_prefill_memory(warmup_lengths, warmup_slots)
        # A single long request can need more MLP/attention scratch than many short ones.
        single_length = min(config.max_seq_len - 1, config.max_extend_tokens, sum(warmup_lengths))
        if single_length > warmup_lengths[0]:
            activation_memory = max(
                activation_memory,
                self._measure_prefill_memory([single_length], list(range(single_length))),
            )
        self.kv_cache.resize(0)  # Release the warm-up pool before measuring what is left.
        self.vision_bytes_per_token = 0
        self.num_pages = self._compute_kv_page_count(initial_free_memory, activation_memory, config)
        self.kv_cache.resize(self.num_pages + 1)  # +1 for the dummy page
        kv_capacity = self.num_pages * config.page_size
        self.max_context_len = min(config.max_seq_len, kv_capacity)

        self.graph_runner = GraphRunner(self)

        free_memory = self._get_min_free_memory()
        logger.info(f"Free memory after initialization: {format_memory(free_memory)}")
        if self.vision_bytes_per_token:
            # A fixed KV pool or many attachments can leave less space than
            # one full image needs. Reject such a request before its forward.
            self.max_visual_tokens = self._estimate_visual_token_capacity(
                free_memory, activation_memory
            )
            logger.info(f"Estimated GPU capacity for {self.max_visual_tokens} visual tokens")

    def _initialize_communication(self, config: Config) -> torch.distributed.ProcessGroup | None:
        """NCCL moves GPU tensors; a Gloo group moves CPU requests and memory totals."""
        # A single rank needs no process group, local TCP port, or CPU collective.
        world = config.world
        if world.size == 1:
            return None
        if self.ranks_per_gpu > 1:
            # NCCL rejects two ranks on one GPU ("Duplicate GPU detected") unless
            # they claim to be different hosts. They then talk over loopback TCP:
            # slow, but the same collectives and code path as real multi-GPU runs.
            os.environ["NCCL_HOSTID"] = f"nanosgl-rank-{world.rank}"
            os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")
        torch.distributed.init_process_group(
            backend="nccl",
            rank=world.rank,
            world_size=world.size,
            timeout=timedelta(seconds=60),
            init_method=f"tcp://127.0.0.1:{config.server_port + 1}",
        )
        return torch.distributed.new_group(backend="gloo")

    @torch.inference_mode()
    def _measure_prefill_memory(self, lengths: list[int], slots: list[int]) -> int:
        """Run the largest prefill and its sampling once; return the memory they needed."""
        # Stochastic settings with top-k and top-p take the sampler's largest path.
        sampling_params = SamplingParams(temperature=1.0, top_k=2, top_p=0.5, max_tokens=1)
        batch = Batch(
            [Request(-1, [0] * length, sampling_params, row) for row, length in enumerate(lengths)],
            "prefill",
        )
        batch.padded_requests = batch.requests
        batch.uniform = self.config.reference and len(lengths) > 1 and len(set(lengths)) == 1
        kv_slots = torch.tensor(slots, dtype=torch.int32, device=self.device)
        for row, row_slots in enumerate(kv_slots.split(lengths)):
            self.page_table[row, : len(row_slots)] = row_slots
        prepare_batch(self, batch, self.device, self.config.model_config.vocab_size)
        torch.cuda.synchronize(self.device)
        allocated_before = torch.cuda.memory_allocated(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        logits = self.model(batch, self.attention[batch.phase])
        if logits is not None:  # Only the last pipeline stage samples.
            sample(logits, batch.sampling_args)
        torch.cuda.synchronize(self.device)
        peak_bytes = self._get_max_bytes_across_ranks(
            torch.cuda.max_memory_allocated(self.device) - allocated_before
        )
        logger.info(
            f"A {sum(lengths)}-token prefill of {len(lengths)} requests needs "
            f"{format_memory(peak_bytes)} of activations"
        )
        return peak_bytes

    @torch.inference_mode()
    def _measure_vision_memory(self, config: Config) -> int:
        """Estimate vision workspace from the checkpoint and a small SDPA pass."""
        vision_encoder = self.model.visual
        bytes_per_visual_token = 0
        max_visual_tokens = min(config.max_visual_tokens_per_item, config.max_seq_len)
        if config.num_page_override:
            max_visual_tokens = min(max_visual_tokens, config.num_page_override * config.page_size)
        if vision_encoder is not None:  # Only the first pipeline stage embeds prompts.
            vision_config = config.model_config.vision_config
            values_per_patch = (
                vision_config.in_channels
                * vision_config.temporal_patch_size
                * vision_config.patch_size**2
            )
            merge_size = vision_config.spatial_merge_size
            # SDPA does not materialize a square attention matrix. Measure
            # bytes per merged token without encoding a giant photo at startup.
            # This grid is used only for profiling, never to resize user media.
            merged_grid_side = min(32, isqrt(max_visual_tokens))
            patch_grid_side = merged_grid_side * merge_size
            allocated_before = torch.cuda.memory_allocated(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            # grid_thw describes one temporal slice in patch units. Each
            # merge_size × merge_size square becomes one decoder token.
            patch_grid = torch.tensor([[1, patch_grid_side, patch_grid_side]], device=self.device)
            pixel_values = torch.zeros(
                patch_grid_side**2,
                values_per_patch,
                device=self.device,
                dtype=config.dtype,
            )
            # [patch_grid_side², values_per_patch] -> [merged_grid_side², hidden_size]
            visual_features = vision_encoder(pixel_values, grid_thw=patch_grid).pooler_output
            torch.cuda.synchronize(self.device)
            peak_bytes = torch.cuda.max_memory_allocated(self.device) - allocated_before
            bytes_per_visual_token = (
                div_ceil(peak_bytes, len(visual_features)) + visual_features[0].nbytes
            )

        # Merged features and embeddings can coexist with the tower. Offline
        # groups check their combined patch count against the measured capacity.
        self.vision_bytes_per_token = self._get_max_bytes_across_ranks(bytes_per_visual_token)
        self.vision_batch_bytes = (
            2
            * sum(plan_warmup_lengths(config))
            * config.model_config.hidden_size
            * config.dtype.itemsize
        )
        vision_memory = self.vision_batch_bytes + max_visual_tokens * self.vision_bytes_per_token
        self.towers_per_gpu = 1 if config.pp_info.size > 1 else self.ranks_per_gpu
        return div_ceil(vision_memory * self.towers_per_gpu, self.ranks_per_gpu)

    def _estimate_visual_token_capacity(self, free_memory: int, text_peak: int) -> int:
        """All ranks need decoder space. Only pipeline stage zero owns a vision tower."""
        bytes_per_tower = (free_memory - text_peak * self.ranks_per_gpu) // self.towers_per_gpu
        return max(0, (bytes_per_tower - self.vision_batch_bytes) // self.vision_bytes_per_token)

    def _get_max_bytes_across_ranks(self, local_bytes: int) -> int:
        """Reserve enough space on every rank for the busiest one."""
        peak_bytes = torch.tensor(local_bytes)
        if self.cpu_group is not None:
            torch.distributed.all_reduce(peak_bytes, torch.distributed.ReduceOp.MAX, self.cpu_group)
        return int(peak_bytes)

    def _compute_kv_page_count(
        self, initial_free_memory: int, activation_memory: int, config: Config
    ) -> int:
        """The KV pool's size in pages: the override, or what the memory budget leaves."""
        model_config, num_stages = config.model_config, config.pp_info.size
        # A pipeline stage may own only recurrent layers. Every rank must still
        # agree on capacity, so budget for the actual largest count of KV layers.
        max_kv_layers = div_ceil(model_config.num_layers, num_stages)
        if getattr(model_config, "layer_types", ()):
            max_kv_layers = max(
                sum(
                    model_config.layer_types[layer_index] == "full_attention"
                    for layer_index in get_stage_layers(
                        model_config.num_layers, DistributedInfo(rank, num_stages)
                    )
                )
                for rank in range(num_stages)
            )
        bytes_per_page = (
            2  # key + value
            * config.model_config.head_dim
            * div_even(config.model_config.num_kv_heads, config.tp_info.size, allow_replicate=True)
            * config.page_size
            * config.decoder_dtype.itemsize
            * max_kv_layers
        )
        num_pages = config.num_page_override
        if getattr(model_config, "vision_config", None) is not None:
            activation_memory += self._measure_vision_memory(config)
        if num_pages is None:
            # Weights, page tables, and workspaces are allocated; activations are not.
            # Both measurements are device-wide: share usage as well as budget.
            used_per_rank = (initial_free_memory - self._get_min_free_memory()) / self.ranks_per_gpu
            budget_per_rank = config.memory_ratio * initial_free_memory / self.ranks_per_gpu
            available_bytes = int(budget_per_rank - used_per_rank - activation_memory)
            available_bytes -= bytes_per_page  # Graph padding owns a private page.
            num_pages = available_bytes // bytes_per_page
            if getattr(model_config, "layer_types", ()):
                # A cold warmup never gathers an existing prefix. A resumed SDPA
                # chunk needs expanded K and V, one gather and a causal mask.
                tp_size = config.tp_info.size
                scratch_heads = 2 * (model_config.num_qo_heads // tp_size) + max(
                    1, model_config.num_kv_heads // tp_size
                )
                scratch_bytes_per_token = (
                    scratch_heads * model_config.head_dim * config.decoder_dtype.itemsize
                )
                scratch_bytes_per_token += (
                    1 + config.decoder_dtype.itemsize
                ) * config.max_extend_tokens
                if config.reference:
                    # GDN temporarily pads the input of its two narrow gates.
                    # The buffer is released before the next attention layer.
                    gate_width = (
                        model_config.hidden_size + model_config.linear_num_value_heads // tp_size
                    )
                    scratch_bytes_per_token = max(
                        scratch_bytes_per_token, gate_width * config.decoder_dtype.itemsize
                    )
                # SDPA gathers at most the smaller of the KV pool and the
                # histories in one call. HTTP gathers one prefix at a time.
                # Offline groups can reach B * max_seq_len during decode.
                max_history_tokens = config.max_seq_len
                if config.offline_batching and config.reference:
                    max_history_tokens *= config.max_running_req
                num_pages = max(
                    available_bytes
                    // (bytes_per_page + config.page_size * scratch_bytes_per_token),
                    (available_bytes - max_history_tokens * scratch_bytes_per_token)
                    // bytes_per_page,
                )

        if num_pages < 1:
            raise ValueError(
                "No memory left for KV cache; increase memory_ratio or use a smaller model"
            )
        num_tokens = num_pages * config.page_size
        kv_bytes = num_pages * bytes_per_page
        logger.info(
            f"Allocating {num_tokens} tokens for KV cache, K + V = {format_memory(kv_bytes)}"
        )
        return num_pages

    def _get_min_free_memory(self) -> int:
        """The minimum free memory over ranks: all must fit the same page count."""
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        free_memory = torch.tensor(torch.cuda.mem_get_info(self.device)[0])
        if self.cpu_group is not None:
            torch.distributed.all_reduce(
                free_memory, torch.distributed.ReduceOp.MIN, self.cpu_group
            )
        return int(free_memory)

    def forward_batch(self, batch: Batch) -> None:
        """Run one batch, advance its requests, and sample a token for each.

        Nothing here waits for the GPU. The caller synchronizes on copy_done_event
        before it reads next_tokens_cpu.
        """
        assert torch.cuda.current_stream() == self.stream
        if batch.is_decode:
            # The previous samples may still be on their way to the CPU.
            batch.input_ids = self.next_tokens[batch.table_rows]  # [B] in this batch's order.
        # logits: [batch.size, vocab], or None on all but the last pipeline stage.
        if batch.is_decode and batch.padded_size in self.graph_runner.graphs:
            logits = self.graph_runner.replay(batch)
        else:
            logits = self.model(batch, self.attention[batch.phase])

        for request in batch.requests:
            request.advance_after_forward()

        # One rank samples: the last, the only pipeline stage with logits. Under TP
        # every rank has them, but independent samplers would agree only while their
        # random states stayed identical. Every rank needs the tokens: they feed the
        # next decode, and each rank's scheduler must retire the same work.
        world = self.config.world
        if world.rank == world.size - 1:
            next_tokens_gpu = sample(logits, batch.sampling_args).to(torch.int32)
        else:
            next_tokens_gpu = torch.empty(batch.size, dtype=torch.int32, device=self.device)
        if world.size > 1:
            torch.distributed.broadcast(next_tokens_gpu, src=world.size - 1)
        # Scatter real samples to their persistent rows. A partial prompt's
        # unused sample is overwritten by its final chunk before decode.
        self.next_tokens[batch.table_rows[: batch.size]] = next_tokens_gpu
        batch.next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)
        # This is also the last use of the batch's index tensors on this stream.
        # The scheduler keeps the batch alive until the event completes.
        batch.copy_done_event = self.stream.record_event()

    def shutdown(self) -> None:
        """Release the CUDA graphs first, then the process group and the rank information."""
        # Graphs can hold NCCL resources, so release them before the communicator.
        self.graph_runner.graphs.clear()
        gc.collect()
        if self.cpu_group is not None:
            torch.distributed.destroy_process_group()
        reset_parallel_info()


def resolve_engine_config(config: Config) -> Config:
    """Resolve hardware defaults without mutating the frozen caller configuration."""
    backend, page_size = config.attention_backend, config.page_size
    if backend == "auto":
        # All ranks must agree on the page size. Check the GPUs the ranks will
        # use, since TRT-LLM prefill targets SM10x and is unavailable on SM12x.
        num_devices = min(config.world.size, torch.cuda.device_count())
        capabilities = [
            torch.cuda.get_device_capability(device_index) for device_index in range(num_devices)
        ]
        use_trtllm = num_devices > 0 and all(
            (10, 0) <= capability < (12, 0) for capability in capabilities
        )
        backend = "trtllm" if use_trtllm else "fi"
        logger.info(f"Auto-selected attention backend: {backend}")

    if "trtllm" in backend and page_size not in [16, 32, 64]:
        page_size = 64
        logger.warning("Page size is overridden to 64 for TRTLLM backend")

    return replace(config, attention_backend=backend, page_size=page_size)
