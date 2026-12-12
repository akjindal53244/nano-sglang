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
from math import isqrt
from typing import NamedTuple

import torch
from nanosgl.attention import AttentionBackend, create_attention_backend
from nanosgl.config import Config, cuda_graph_sizes
from nanosgl.core import Batch, LinearMetadata, Request, SamplingParams
from nanosgl.distributed import (
    DistributedInfo,
    destroy_distributed,
    set_parallel_info,
    stage_layers,
)
from nanosgl.gdn import RecurrentStatePool
from nanosgl.kvcache import MHAKVCache
from nanosgl.media import MAX_PATCHES
from nanosgl.model import DecoderForCausalLM, create_model, load_weights
from nanosgl.utils import (
    align_ceil,
    div_ceil,
    div_even,
    format_memory,
    init_logger,
    torch_dtype,
)
from tqdm import tqdm

logger = init_logger(__name__)


@dataclass
class BatchSamplingArgs:
    """Sampling settings as [B] GPU tensors. None: no request in the batch needs that step."""

    temperatures: torch.Tensor | None  # None: every request is greedy.
    top_k: torch.Tensor | None = None
    top_p: torch.Tensor | None = None
    greedy_mask: torch.Tensor | None = None
    excluded: torch.Tensor | None = None  # [vocab] unusable tokens for this model.


def make_device_tensor(data: list, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Send a list to the GPU without waiting: pinned memory makes the copy asynchronous."""
    return torch.tensor(data, dtype=dtype, pin_memory=True).to(device, non_blocking=True)


def prepare_linear_metadata(batch: Batch, pool: RecurrentStatePool) -> None:
    """Freeze request ownership before overlap advances or retires these requests."""
    batch.state_pool = pool
    if batch.is_prefill:
        # New owners start from zero inside the forward, on the same stream as
        # the previous owner's final (possibly aborted) step.
        chunks, start = [], 0
        for req in batch.reqs:
            end = start + req.num_new_tokens
            chunks.append((req.table_idx, slice(start, end), req.cached_len > 0))
            start = end
        batch.linear_metadata = LinearMetadata(prefill=chunks)
    else:
        slots = [r.table_idx for r in batch.reqs] + [-1] * (batch.padded_size - batch.size)
        batch.linear_metadata = LinearMetadata(
            make_device_tensor(slots, torch.int32, pool.conv.device)
        )


def prepare_sampling_args(batch: Batch, device: torch.device, vocab_size: int) -> BatchSamplingArgs:
    """Collect the batch's sampling settings as tensors, leaving out filters nobody uses."""
    params = [r.sampling_params for r in batch.reqs]
    greedy = [p.is_greedy for p in params]
    if all(greedy):
        return BatchSamplingArgs(temperatures=None)

    MIN_P = MIN_T = 1e-6
    ts = [1.0 if p.is_greedy else max(p.temperature, MIN_T) for p in params]
    # A top_k of the whole vocabulary filters nothing. Clamp: a client may send any integer.
    top_ks = [min(p.top_k, vocab_size) if p.top_k >= 1 else vocab_size for p in params]
    top_ps = [min(max(p.top_p, MIN_P), 1.0) for p in params]
    temperatures = make_device_tensor(ts, torch.float32, device)
    top_k, top_p = None, None
    if any(k != vocab_size for k in top_ks):
        top_k = make_device_tensor(top_ks, torch.int32, device)
    if any(p < 1.0 for p in top_ps):
        top_p = make_device_tensor(top_ps, torch.float32, device)
    mask = make_device_tensor(greedy, torch.bool, device) if any(greedy) else None
    return BatchSamplingArgs(temperatures, top_k=top_k, top_p=top_p, greedy_mask=mask)


@torch.cuda.nvtx.range("Sampler")
def sample(logits: torch.Tensor, args: BatchSamplingArgs) -> torch.Tensor:
    """logits [B, vocab] -> token IDs [B]."""
    if args.excluded is not None:
        # Keep raw checkpoint scores intact for parity and reusable graph buffers.
        logits = logits.masked_fill(args.excluded, -torch.inf)
    if args.temperatures is None:
        return logits.argmax(dim=-1)
    import flashinfer.sampling as sampling

    probs = sampling.softmax(logits.float(), args.temperatures)
    if args.top_k is None and args.top_p is None:
        tokens = sampling.sampling_from_probs(probs)
    elif args.top_p is None:
        tokens = sampling.top_k_sampling_from_probs(probs, args.top_k)
    elif args.top_k is None:
        tokens = sampling.top_p_sampling_from_probs(probs, args.top_p)
    else:
        tokens = sampling.top_k_top_p_sampling_from_probs(probs, args.top_k, args.top_p)
    if args.greedy_mask is not None:
        # A request with temperature=0 must remain exact argmax even when
        # batched with stochastic requests; tiny-temperature sampling can
        # choose randomly between tied maxima.
        tokens = torch.where(args.greedy_mask, logits.argmax(dim=-1), tokens)
    return tokens


class GraphRunner:
    """Capture decode once per batch size; replay it with new inputs in fixed buffers.

    A decode step launches hundreds of small kernels. A CUDA graph records them and
    replays them in one call, without Python or PyTorch dispatch in between.
    """

    def __init__(
        self,
        config: Config,
        stream: torch.cuda.Stream,
        device: torch.device,
        model: DecoderForCausalLM,
        attn_backend: AttentionBackend,
        max_seq_len: int,
        dummy_req: Request,
        state_pool: RecurrentStatePool | None = None,
    ) -> None:
        """Allocate the fixed input and logits buffers, then capture a graph per batch size."""
        sizes = config.cuda_graph_bs
        if sizes is None:
            # No batch exceeds max_running_req. Every size is captured at startup, so stop
            # at 256 unless --cuda-graph-max-bs asks for more. Larger batches run eagerly.
            sizes = cuda_graph_sizes(min(256, config.max_running_req))
        self.attn_backend = attn_backend
        self.dummy_req = dummy_req
        self.graph_bs_list = sorted(sizes)
        self.max_graph_bs = max(sizes, default=0)
        self.graph_map: dict[int, torch.cuda.CUDAGraph] = {}
        if self.max_graph_bs == 0:
            logger.info("CUDA graphs disabled")
            return

        # A graph replays fixed addresses. Each batch is copied into the first rows
        # of these [max_graph_bs] inputs, and every graph writes the same logits rows.
        size = self.max_graph_bs
        self.input_ids, self.positions, self.out_loc = (
            torch.zeros(size, dtype=torch.int32, device=device) for _ in range(3)
        )
        self.state_slots = None
        if state_pool is not None:
            self.state_slots = torch.full((size,), -1, dtype=torch.int32, device=device)
        self.logits = None  # Only the last pipeline stage has a vocabulary head.
        if model.lm_head is not None:
            dtype = model.lm_head.weight.dtype
            vocab_size = config.model_config.vocab_size
            self.logits = torch.empty(size, vocab_size, dtype=dtype, device=device)

        self.attn_backend.init_capture_graph(max_seq_len=max_seq_len, bs_list=self.graph_bs_list)
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        logger.info(f"Capturing CUDA graphs for batch sizes {self.graph_bs_list}")
        free_memory = torch.cuda.mem_get_info(device)[0]

        pool = None
        # The largest graph goes first: it sizes the memory pool the smaller ones reuse.
        for bs in tqdm(
            sorted(sizes, reverse=True),
            desc="Capturing graphs",
            disable=not config.world.is_primary(),
        ):
            batch = Batch(reqs=[self.dummy_req] * bs, phase="decode")
            batch.padded_reqs = batch.reqs
            if self.state_slots is not None:
                batch.state_pool = state_pool
                batch.linear_metadata = LinearMetadata(self.state_slots[:bs])
            self.attn_backend.prepare_for_capture(batch)
            batch.input_ids, batch.positions = self.input_ids[:bs], self.positions[:bs]
            batch.out_loc = self.out_loc[:bs]

            def run() -> None:
                """One decode forward over the fixed buffers: the kernels a graph records."""
                logits = model(batch, self.attn_backend)
                if logits is not None:
                    self.logits[:bs] = logits

            run()  # A warmup outside the graph performs one-time kernel setup.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                run()
            if pool is None:
                pool = graph.pool()
            self.graph_map[bs] = graph

        used = free_memory - torch.cuda.mem_get_info(device)[0]
        logger.info(f"CUDA graphs use {format_memory(used)}")

    def can_use_cuda_graph(self, batch: Batch) -> bool:
        """Whether this is a decode batch that fits the largest captured graph."""
        return batch.is_decode and batch.size <= self.max_graph_bs

    def pad_batch(self, batch: Batch) -> None:
        """Pad a decode batch with dummy requests up to the next captured size."""
        padded_size = batch.size
        if self.can_use_cuda_graph(batch):
            padded_size = next(bs for bs in self.graph_bs_list if bs >= batch.size)
        batch.padded_reqs = batch.reqs + [self.dummy_req] * (padded_size - batch.size)

    def replay(self, batch: Batch) -> torch.Tensor | None:
        """Return logits [batch.size, vocab], or None on all but the last pipeline stage."""
        size = batch.padded_size
        self.input_ids[:size] = batch.input_ids
        # KV slots already used the logical positions. A captured decode
        # reads the shared (time = row = column) position of the new text.
        self.positions[:size] = (
            batch.rotary_positions if batch.rotary_positions is not None else batch.positions
        )
        self.out_loc[:size] = batch.out_loc
        if self.state_slots is not None:
            # Copy padding too. A smaller batch can follow one that used every slot.
            self.state_slots[:size].copy_(batch.linear_metadata.slots)
        self.attn_backend.prepare_for_replay(batch)
        self.graph_map[size].replay()
        return None if self.logits is None else self.logits[: batch.size]

    def destroy_cuda_graphs(self) -> None:
        """Drop the captured graphs now, not whenever the garbage collector would."""
        # Captured graphs may hold NCCL resources; release them before the communicator.
        del self.graph_map
        gc.collect()


def largest_prefill(config: Config) -> list[int]:
    """Prompt lengths of a prefill at least as large as any batch the scheduler can form.

    Activations grow with tokens and logits with requests, so take both limits:
    the whole prefill budget, spread over every request row, with each prompt
    leaving room for one output token.
    """
    pages = config.num_page_override
    # Every admitted request needs at least one private page for its new tokens.
    rows = config.max_running_req if pages is None else min(config.max_running_req, pages)
    budget = max(config.max_extend_tokens, rows)  # A full decode batch: a token per row.
    limit = max(config.max_seq_len - 1, 1)
    lengths = []
    for remaining in range(rows, 0, -1):
        # Leave a fair share of both tokens and whole pages to each later row.
        # For example, five 16-token pages can warm three rows of 16, 32, 32.
        length = min(limit, budget // remaining)
        if pages is not None:
            length = min(length, (pages // remaining) * config.page_size)
            pages -= div_ceil(length, config.page_size)
        lengths.append(length)
        budget -= length
    return lengths[::-1]


def warmup_slots(config: Config, lengths: list[int]) -> list[int]:
    """Give each token a distinct KV slot, even when logical positions repeat."""
    # TRT-LLM reads page numbers. Other prefill backends can address individual
    # slots, so short warm-up rows can share a page to keep this allocation small.
    alignment = config.page_size if config.attention_backend.startswith("trtllm") else 1
    slots, start = [], 0
    for length in lengths:
        slots.extend(range(start, start + length))
        start += align_ceil(length, alignment)
    return slots


def page_table_width(config: Config) -> int:
    """Token slots in one request's page-table row.

    Allocation fills a row one whole page at a time, so the last page of the longest
    request may pass the context limit.
    """
    return align_ceil(config.max_seq_len, config.page_size)


class ForwardOutput(NamedTuple):
    """One forward's sampled tokens [B]: on the GPU, and a CPU copy valid after the event."""

    next_tokens_gpu: torch.Tensor
    next_tokens_cpu: torch.Tensor
    copy_done_event: torch.cuda.Event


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
            raise RuntimeError("nano-sglang needs a CUDA GPU: its kernels have no CPU path")
        self.ranks_per_gpu = div_ceil(config.world.size, num_gpus)
        self.device = torch.device(f"cuda:{config.world.rank % num_gpus}")
        torch.cuda.set_device(self.device)
        torch.manual_seed(42)
        self.stream = torch.cuda.Stream()
        torch.cuda.set_stream(self.stream)

        self.cpu_group = self._init_communication(config)
        init_free_memory = self._sync_get_memory()
        logger.info(f"Free memory before loading model: {format_memory(init_free_memory)}")

        # Allocate parameters on the GPU, then copy each checkpoint shard into place.
        with torch.device(self.device), torch_dtype(config.dtype):
            self.model = create_model(
                config.model_config,
                pp_info=config.pp_info,
                max_seq_len=config.max_seq_len,
                fp32_decoder=config.fp32_decoder,
            )
        load_weights(self.model, config.model_path, config.model_config, config.pp_info)
        self.state_pool = None
        if self.model.model.num_linear_layers:
            self.state_pool = RecurrentStatePool(
                config.model_config,
                self.model.model.num_linear_layers,
                config.max_running_req,
                self.device,
                config.decoder_dtype,
            )
            pool = self.state_pool
            logger.info(f"Recurrent state uses {format_memory(pool.conv.nbytes + pool.ssm.nbytes)}")

        # Page-table rows cover every position the model allows; KV capacity may
        # turn out smaller. A row holds physical token slots, not page numbers.
        # The extra row feeds graph padding.
        self.page_table = torch.zeros(
            (config.max_running_req + 1, page_table_width(config)),
            dtype=torch.int32,
            device=self.device,
        )
        # Size KV last: first run the largest prefill on a small pool and measure it.
        warmup_lengths = largest_prefill(config)
        slots = warmup_slots(config, warmup_lengths)
        self.kv_cache = MHAKVCache(
            num_kv_heads=config.model_config.num_kv_heads,
            num_layers=self.model.model.num_full_layers,
            head_dim=config.model_config.head_dim,
            num_pages=div_ceil(slots[-1] + 1, config.page_size),
            page_size=config.page_size,
            device=self.device,
            dtype=config.decoder_dtype,
        )
        self.attn_backend = create_attention_backend(
            config.attention_backend,
            config.model_config,
            self.kv_cache,
            self.page_table,
            config.page_size,
        )
        activation_memory = self._measure_prefill_memory(warmup_lengths, slots)
        self.kv_cache.resize(0)  # Release the warm-up pool before measuring what is left.
        self.num_pages = self._determine_num_pages(init_free_memory, activation_memory, config)
        self.kv_cache.resize(self.num_pages + 1)  # +1 for the dummy page
        num_tokens = self.num_pages * config.page_size
        self.max_seq_len = min(config.max_seq_len, num_tokens)

        post_free_memory = self._sync_get_memory()
        logger.info(f"Free memory after initialization: {format_memory(post_free_memory)}")

        # Graph padding rows decode one token from a page no request owns.
        self.dummy_req = Request(-1, [0], SamplingParams(max_tokens=1), config.max_running_req)
        self.page_table[self.dummy_req.table_idx].fill_(num_tokens)  # point to dummy page
        self.graph_runner = GraphRunner(
            config,
            self.stream,
            self.device,
            self.model,
            self.attn_backend,
            max_seq_len=self.max_seq_len,  # No request is longer, so graph buffers stop here.
            dummy_req=self.dummy_req,
            state_pool=self.state_pool,
        )

    def _init_communication(self, config: Config) -> torch.distributed.ProcessGroup | None:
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
            init_method=config.distributed_addr,
        )
        return torch.distributed.new_group(backend="gloo")

    @torch.inference_mode()
    def _measure_prefill_memory(self, lengths: list[int], slots: list[int]) -> int:
        """Run the largest prefill and its sampling once; return the memory they needed."""
        # Stochastic settings with top-k and top-p take the sampler's largest path.
        params = SamplingParams(temperature=1.0, top_k=2, top_p=0.5, max_tokens=1)
        batch = Batch(
            [Request(-1, [0] * n, params, row) for row, n in enumerate(lengths)], "prefill"
        )
        batch.padded_reqs = batch.reqs
        batch.out_loc = torch.tensor(slots, dtype=torch.int32, device=self.device)
        for row, locations in enumerate(batch.out_loc.split(lengths)):
            self.page_table[row, : len(locations)] = locations
        positions = torch.cat([torch.arange(n, dtype=torch.int32) for n in lengths])
        batch.positions = positions.to(self.device)
        batch.input_ids = torch.zeros_like(batch.positions)
        batch.last_token_indices = torch.tensor(lengths).cumsum(0).sub(1).to(self.device)
        self.attn_backend.prepare_metadata(batch)
        if self.state_pool is not None:
            prepare_linear_metadata(batch, self.state_pool)
        args = prepare_sampling_args(batch, self.device, self.config.model_config.vocab_size)
        torch.cuda.synchronize(self.device)
        before = torch.cuda.memory_allocated(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        logits = self.model(batch, self.attn_backend)
        if logits is not None:  # Only the last pipeline stage samples.
            sample(logits, args)
        torch.cuda.synchronize(self.device)
        peak = self._max_over_ranks(torch.cuda.max_memory_allocated(self.device) - before)
        logger.info(
            f"A {sum(lengths)}-token prefill of {len(lengths)} requests needs "
            f"{format_memory(peak)} of activations"
        )
        return peak

    @torch.inference_mode()
    def _measure_vision_memory(self, config: Config, text_peak: int) -> int:
        """Extra bytes per rank for vision, above the decoder activation budget."""
        visual = self.model.model.visual
        extra = 0
        if visual is not None:  # Only the first pipeline stage embeds prompts.
            vision = config.model_config.vision_config
            width = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
            # One large image gives attention the longest sequence. Factor its
            # merged token count into a rectangular grid (64 x 128 patches on Qwen).
            merge = vision.spatial_merge_size
            tokens = MAX_PATCHES // merge**2
            rows = isqrt(tokens)
            while tokens % rows:
                rows -= 1
            before = torch.cuda.memory_allocated(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            grid = torch.tensor([[1, rows * merge, tokens // rows * merge]], device=self.device)
            pixels = torch.zeros(tokens * merge**2, width, device=self.device, dtype=config.dtype)
            features = visual(pixels, grid_thw=grid).pooler_output
            torch.cuda.synchronize(self.device)
            peak = torch.cuda.max_memory_allocated(self.device) - before

            # The encoder runs once at a time while the batch embeddings are live.
            # Its scratch can reuse decoder memory, but merged features stay with
            # each request through the last chunk of that prompt.
            embeddings = sum(largest_prefill(config)) * features[0].nbytes
            retained = config.max_running_req * features.nbytes
            extra = max(0, peak + embeddings - text_peak) + retained
            logger.info(
                f"Vision needs {format_memory(peak)} for {len(pixels)} patches "
                f"and up to {format_memory(retained)} for retained features"
            )

        # TP ranks each have a full encoder. PP ranks sharing a GPU need
        # only one copy between them. All stages must agree on a page count.
        extra = self._max_over_ranks(extra)
        return div_ceil(extra, self.ranks_per_gpu) if config.pp_info.size > 1 else extra

    def _max_over_ranks(self, size: int) -> int:
        """Reserve enough space on every rank for the busiest one."""
        peak = torch.tensor(size)
        if self.cpu_group is not None:
            torch.distributed.all_reduce(peak, torch.distributed.ReduceOp.MAX, self.cpu_group)
        return int(peak)

    def _determine_num_pages(self, init_free: int, activation_memory: int, config: Config) -> int:
        """The KV pool's size in pages: the override, or what the memory budget leaves."""
        model, stages = config.model_config, config.pp_info.size
        # A pipeline stage may own only recurrent layers. Every rank must still
        # agree on capacity, so budget for the actual largest count of KV layers.
        layers = div_ceil(model.num_layers, stages)
        if getattr(model, "layer_types", ()):
            layers = max(
                sum(
                    model.layer_types[i] == "full_attention"
                    for i in stage_layers(model.num_layers, DistributedInfo(rank, stages))
                )
                for rank in range(stages)
            )
        cache_per_page = (
            2  # key + value
            * config.model_config.head_dim
            * div_even(config.model_config.num_kv_heads, config.tp_info.size, allow_replicate=True)
            * config.page_size
            * config.decoder_dtype.itemsize
            * layers
        )
        num_pages = config.num_page_override
        if num_pages is None:
            if getattr(model, "vision_config", None) is not None:
                activation_memory += self._measure_vision_memory(config, activation_memory)
            # Weights, page tables, and workspaces are allocated; activations are not.
            # Both measurements are device-wide: share usage as well as budget.
            used_per_rank = (init_free - self._sync_get_memory()) / self.ranks_per_gpu
            budget_per_rank = config.memory_ratio * init_free / self.ranks_per_gpu
            available = int(budget_per_rank - used_per_rank - activation_memory)
            num_pages = available // cache_per_page
            if getattr(model, "layer_types", ()):
                # A cold warmup never gathers an existing prefix. A resumed SDPA
                # chunk needs expanded K and V, one gather and a causal mask.
                tp = config.tp_info.size
                heads = 2 * (model.num_qo_heads // tp) + max(1, model.num_kv_heads // tp)
                scratch = heads * model.head_dim * config.decoder_dtype.itemsize
                scratch += (1 + config.decoder_dtype.itemsize) * config.max_extend_tokens
                # Temporary storage grows with the longest single prefix, then
                # stops growing once that request reaches the context limit.
                num_pages = max(
                    available // (cache_per_page + config.page_size * scratch),
                    (available - config.max_seq_len * scratch) // cache_per_page,
                )

        if num_pages < 1:
            raise ValueError(
                "No memory left for KV cache; increase memory_ratio or use a smaller model"
            )
        num_tokens = num_pages * config.page_size
        real_kv_size = num_pages * cache_per_page
        logger.info(
            f"Allocating {num_tokens} tokens for KV cache, K + V = {format_memory(real_kv_size)}"
        )
        return num_pages

    def _sync_get_memory(self) -> int:
        """The minimum free memory over ranks: all must fit the same page count."""
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        free_memory = torch.tensor(torch.cuda.mem_get_info(self.device)[0])
        if self.cpu_group is not None:
            torch.distributed.all_reduce(
                free_memory, torch.distributed.ReduceOp.MIN, self.cpu_group
            )
        return int(free_memory)

    def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
        """Run one batch, advance its requests, and sample a token for each.

        Nothing here waits for the GPU. The caller synchronizes on copy_done_event
        before it reads next_tokens_cpu.
        """
        assert torch.cuda.current_stream() == self.stream
        # logits: [batch.size, vocab], or None on all but the last pipeline stage.
        if self.graph_runner.can_use_cuda_graph(batch):
            logits = self.graph_runner.replay(batch)
        else:
            logits = self.model(batch, self.attn_backend)

        for req in batch.reqs:
            req.advance_after_forward()

        # One rank samples: the last, the only pipeline stage with logits. Under TP
        # every rank has them, but independent samplers would agree only while their
        # random states stayed identical. Every rank needs the tokens: they feed the
        # next decode, and each rank's scheduler must retire the same work.
        world = self.config.world
        if world.rank == world.size - 1:
            next_tokens_gpu = sample(logits, args).to(torch.int32)
        else:
            next_tokens_gpu = torch.empty(batch.size, dtype=torch.int32, device=self.device)
        if world.size > 1:
            torch.distributed.broadcast(next_tokens_gpu, src=world.size - 1)
        next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)
        copy_done_event = torch.cuda.Event()
        copy_done_event.record(self.stream)
        return ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event)

    def shutdown(self) -> None:
        """Release the CUDA graphs first, then the process group and the rank information."""
        self.graph_runner.destroy_cuda_graphs()
        if self.cpu_group is not None:
            torch.distributed.destroy_process_group()
        destroy_distributed()


def resolve_engine_config(config: Config) -> Config:
    """Resolve hardware defaults without mutating the frozen caller configuration."""
    backend, page_size = config.attention_backend, config.page_size
    if backend == "auto":
        # All ranks must agree on the page size. Check the GPUs the ranks will
        # use, since TRT-LLM prefill targets SM10x and is unavailable on SM12x.
        num_devices = min(config.world.size, torch.cuda.device_count())
        capabilities = [torch.cuda.get_device_capability(i) for i in range(num_devices)]
        use_trtllm = num_devices > 0 and all((10, 0) <= cap < (12, 0) for cap in capabilities)
        backend = "trtllm" if use_trtllm else "fi"
        logger.info(f"Auto-selected attention backend: {backend}")

    if "trtllm" in backend and page_size not in [16, 32, 64]:
        page_size = 64
        logger.warning("Page size is overridden to 64 for TRTLLM backend")

    return replace(config, attention_backend=backend, page_size=page_size)
