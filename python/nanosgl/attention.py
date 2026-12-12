"""Attention over a paged KV pool with PyTorch SDPA, FlashInfer FA2 or TRT-LLM."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import torch
from nanosgl.config import FLASHINFER_USE_TENSOR_CORES
from nanosgl.core import Batch
from nanosgl.distributed import get_tp_info
from nanosgl.utils import div_ceil, div_even, init_logger

if TYPE_CHECKING:
    from flashinfer import (
        BatchDecodeWithPagedKVCacheWrapper,
        BatchPrefillWithPagedKVCacheWrapper,
    )
    from nanosgl.config import ModelConfig
    from nanosgl.kvcache import MHAKVCache


class HybridBackend:
    """Choose a kernel by phase; CUDA graphs capture only the decode backend."""

    def __init__(
        self,
        prefill_backend: AttentionBackend,
        decode_backend: AttentionBackend,
    ) -> None:
        """Keep one backend for prefill and another for decode."""
        self.prefill_backend = prefill_backend
        self.decode_backend = decode_backend

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch
    ) -> torch.Tensor:
        """Attend with the backend of this batch's phase."""
        backend = self.prefill_backend if batch.is_prefill else self.decode_backend
        return backend.forward(q, k, v, layer_id, batch)

    def prepare_metadata(self, batch: Batch) -> None:
        """Build the metadata that this batch's backend reads."""
        backend = self.prefill_backend if batch.is_prefill else self.decode_backend
        return backend.prepare_metadata(batch)

    def init_capture_graph(self, max_seq_len: int, bs_list: list[int]) -> None:
        """Graphs capture only decode, so only the decode backend allocates graph buffers."""
        self.decode_backend.init_capture_graph(max_seq_len, bs_list)

    def prepare_for_capture(self, batch: Batch) -> None:
        """Let the decode backend set up a capture of this batch size."""
        self.decode_backend.prepare_for_capture(batch)

    def prepare_for_replay(self, batch: Batch) -> None:
        """Let the decode backend hand this batch's metadata to its graph."""
        self.decode_backend.prepare_for_replay(batch)


class SDPABackend:
    """Readable eager attention over one request at a time, using PyTorch SDPA.

    Each request gathers a different number of past tokens. Those shapes change
    at every step, so CUDA graphs need the paged decode backend instead.
    """

    def __init__(self, config: ModelConfig, kv_cache: MHAKVCache, page_table: torch.Tensor):
        """Keep the KV pool, address table and per-device attention geometry."""
        self.kvcache, self.page_table = kv_cache, page_table
        self.head_dim = config.head_dim
        tp = get_tp_info().size
        self.groups = div_even(config.num_qo_heads, tp) // div_even(
            config.num_kv_heads, tp, allow_replicate=True
        )
        # PyTorch 2.9 FlashAttention skips splitting KV once 64-row query
        # blocks fill 80% of two blocks per SM. Below that, split reductions
        # can change BF16 rounding again. Keep the explicit mask for small tails.
        self.min_flash_blocks = float("inf")
        if page_table.is_cuda:
            sms = torch.cuda.get_device_properties(page_table.device).multi_processor_count
            self.min_flash_blocks = 0.8 * 2 * sms

    def prepare_metadata(self, batch: Batch) -> None:
        """Snapshot slot IDs before the scheduler can reuse a row on another stream."""
        batch.attn_metadata = [
            self.page_table[r.table_idx, : r.scheduled_len].clone() if r.cached_len else None
            for r in batch.reqs
        ]

    def forward(self, q, k, v, layer_id, batch):
        """Fresh prompts use projected KV directly. Continuations read the whole prefix."""
        from torch.nn import functional as F
        from torch.nn.attention.bias import causal_lower_right

        def heads(x):
            """[tokens, heads * dim] to [batch=1, heads, tokens, dim]."""
            return x.view(1, len(x), -1, self.head_dim).transpose(1, 2)

        self.kvcache.store_kv(k, v, batch.out_loc, layer_id)
        outputs = []
        start = 0
        for req, indices in zip(batch.reqs, batch.attn_metadata, strict=True):
            end = start + req.num_new_tokens
            query = heads(q[start:end])
            mask = None
            expand = q.dtype == torch.float32
            if indices is None:
                keys, values = heads(k[start:end]), heads(v[start:end])
            else:
                keys, values = (
                    heads(cache[layer_id].flatten(0, 1).index_select(0, indices))
                    for cache in (self.kvcache.k, self.kvcache.v)
                )
                # Queries are the last rows of the full causal triangle.
                # With 2 cached tokens and 2 new ones the rows are 1110, 1111.
                rows = req.num_new_tokens + batch.prefill_padding
                if rows > 1:
                    blocks = q.size(1) * div_ceil(rows, 64)
                    if q.dtype == torch.bfloat16 and blocks >= self.min_flash_blocks:
                        # Pad on the left so the real queries stay on the last
                        # causal rows. No extra keys or values enter attention.
                        if batch.prefill_padding:
                            query = F.pad(query, (0, 0, batch.prefill_padding, 0))
                        mask = causal_lower_right(rows, req.scheduled_len)
                    else:
                        positions = torch.arange(req.scheduled_len, device=q.device)
                        mask = positions <= batch.positions[start:end, None]
                        expand = True  # Memory-efficient SDPA needs equal head counts.
            if expand:
                keys = keys.repeat_interleave(self.groups, dim=1)
                values = values.repeat_interleave(self.groups, dim=1)
            output = F.scaled_dot_product_attention(
                query,
                keys,
                values,
                attn_mask=mask,
                is_causal=indices is None,
                enable_gqa=not expand,
            )
            outputs.append(output[0, :, -req.num_new_tokens :].transpose(0, 1))
            start = end
        return torch.cat(outputs)


@dataclass
class CaptureBuffers:
    """Metadata at fixed addresses, which captured decode graphs read and each replay refills."""

    seq_lens: torch.Tensor
    cu_seqlens_k: torch.Tensor
    cu_seqlens_q: torch.Tensor
    page_table: torch.Tensor

    @classmethod
    def create(cls, max_bs: int, max_seq_len: int, device: torch.device):
        """Allocate for the largest captured batch, filled as a decode of one-token sequences."""
        return cls(
            seq_lens=torch.ones((max_bs,), dtype=torch.int32, device=device),
            cu_seqlens_k=torch.arange(0, max_bs + 1, dtype=torch.int32, device=device),
            cu_seqlens_q=torch.arange(0, max_bs + 1, dtype=torch.int32, device=device),
            page_table=torch.zeros((max_bs, max_seq_len), dtype=torch.int32, device=device),
        )


logger = init_logger(__name__)


@dataclass
class FIMetadata:
    """What FlashInfer plans a batch from: sequence boundaries on the CPU, KV slots on the GPU."""

    cu_seqlens_q_cpu: torch.Tensor
    cu_seqlens_k_cpu: torch.Tensor
    indices: torch.Tensor  # GPU physical token slots, concatenated across requests.
    last_page_len_cpu: torch.Tensor
    seq_lens_cpu: torch.Tensor
    wrapper: BatchPrefillWithPagedKVCacheWrapper | BatchDecodeWithPagedKVCacheWrapper
    initialized: bool = False


class FlashInferBackend:
    """FlashInfer's FA2 kernels, reading the KV pool as pages of one token.

    A batch is planned once, by the first layer that runs it. Later layers reuse the plan.
    """

    def __init__(self, config: ModelConfig, kv_cache: MHAKVCache, page_table: torch.Tensor) -> None:
        """Create the prefill and decode wrappers over one shared workspace."""
        from flashinfer import (
            BatchDecodeWithPagedKVCacheWrapper,
            BatchPrefillWithPagedKVCacheWrapper,
        )

        self.config = config
        self.kvcache = kv_cache
        self.page_table = page_table
        self.device = self.kvcache.device
        self.float_workspace_buffer = torch.zeros(
            128 * 1024 * 1024, dtype=torch.uint8, device=self.device
        )
        self.prefill_wrapper = BatchPrefillWithPagedKVCacheWrapper(
            self.float_workspace_buffer,
            kv_layout="NHD",
            backend="fa2",  # Portable default; kernel alternatives are explicit backends.
        )
        self.decode_wrapper = BatchDecodeWithPagedKVCacheWrapper(
            self.float_workspace_buffer,
            use_tensor_cores=self.use_tensor_cores,
            kv_layout="NHD",
            backend="fa2",  # Portable default; kernel alternatives are explicit backends.
        )

        # Both planners share workspace; last_event below guards its asynchronous reuse.
        self.int_workspace_buffer = self.prefill_wrapper._int_workspace_buffer
        self.decode_wrapper._int_workspace_buffer = self.int_workspace_buffer

        tp_size = get_tp_info().size
        self.qo_head_local = div_even(self.config.num_qo_heads, tp_size)
        self.kv_head_local = div_even(self.config.num_kv_heads, tp_size, allow_replicate=True)

        self.cached_ones_cpu: torch.Tensor = torch.tensor([], dtype=torch.int32, pin_memory=True)
        self.capture_bs: list[int] = []
        self.graph_wrappers: dict[int, BatchDecodeWithPagedKVCacheWrapper] = {}
        self.capture: CaptureBuffers | None = None
        self.last_event = torch.cuda.Event()
        self.last_event.record()

    def _initialize_metadata_once(self, metadata: FIMetadata) -> None:
        """Plan the batch's attention on first use. The other layers reuse the plan."""
        if metadata.initialized:
            return

        from flashinfer import BatchDecodeWithPagedKVCacheWrapper

        metadata.initialized = True
        # FlashInfer planning reuses a pinned host staging buffer and launches an
        # async H2D copy. Wait here before the next plan mutates that host buffer.
        self.last_event.synchronize()
        if isinstance(metadata.wrapper, BatchDecodeWithPagedKVCacheWrapper):
            metadata.wrapper.plan(
                indptr=metadata.cu_seqlens_k_cpu,
                indices=metadata.indices,
                last_page_len=metadata.last_page_len_cpu,
                num_qo_heads=self.qo_head_local,
                num_kv_heads=self.kv_head_local,
                head_dim=self.config.head_dim,
                page_size=1,
                pos_encoding_mode="NONE",
                seq_lens=metadata.seq_lens_cpu,
                data_type=self.kvcache.dtype,
                q_data_type=self.kvcache.dtype,
                kv_data_type=self.kvcache.dtype,
                non_blocking=True,
            )
        else:
            metadata.wrapper.plan(
                qo_indptr=metadata.cu_seqlens_q_cpu,
                paged_kv_indptr=metadata.cu_seqlens_k_cpu,
                paged_kv_indices=metadata.indices,
                paged_kv_last_page_len=metadata.last_page_len_cpu,
                num_qo_heads=self.qo_head_local,
                num_kv_heads=self.kv_head_local,
                head_dim_qk=self.config.head_dim,
                page_size=1,
                pos_encoding_mode="NONE",
                seq_lens=metadata.seq_lens_cpu,
                q_data_type=self.kvcache.dtype,
                kv_data_type=self.kvcache.dtype,
                non_blocking=True,
                causal=True,
            )
        self.last_event.record()

    def _get_ones_cpu(self, bs: int) -> torch.Tensor:
        """Pinned ones [bs]: with pages of one token, every last page holds one token."""
        if bs <= len(self.cached_ones_cpu):
            return self.cached_ones_cpu[:bs]
        # padding to next pow of 2
        next_len = 1 << (bs - 1).bit_length()
        self.cached_ones_cpu = torch.ones(next_len, dtype=torch.int32, pin_memory=True)
        return self.cached_ones_cpu[:bs]

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch
    ) -> torch.Tensor:
        """Store the new K and V, then attend: q [T, q_heads, head_dim] -> the same shape."""

        def _flatten_cache(cache: torch.Tensor) -> torch.Tensor:
            """[page, token, head, dim] -> [slot, 1, head, dim]: one page per token."""
            # FI sees token-sized pages, independently of the allocator's page
            # size. Thus its indices are the original physical token offsets.
            return cache.view(-1, 1, cache.shape[2], cache.shape[3])

        metadata = batch.attn_metadata
        assert isinstance(metadata, FIMetadata)
        self.kvcache.store_kv(k, v, batch.out_loc, layer_id)
        self._initialize_metadata_once(metadata)
        kv_cache = (self.kvcache.k[layer_id], self.kvcache.v[layer_id])
        kv_cache = (_flatten_cache(kv_cache[0]), _flatten_cache(kv_cache[1]))
        return metadata.wrapper.run(q=q, paged_kv_cache=kv_cache)  # [T, q_heads, head_dim]

    def prepare_metadata(self, batch: Batch) -> None:
        """Describe the batch to FlashInfer: per-request query and key lengths, and KV slots."""
        reqs = batch.padded_reqs

        padded_size = len(reqs)
        seqlens_q = [req.num_new_tokens for req in reqs]
        seqlens_k = [req.scheduled_len for req in reqs]
        cached_lens = [req.cached_len for req in reqs]
        max_seqlen_q = max(seqlens_q)
        CPU_KWARGS = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}

        seq_len_cpu = torch.tensor(seqlens_k, **CPU_KWARGS)
        cu_seqlens_k_cpu = torch.tensor([0] + seqlens_k, **CPU_KWARGS).cumsum_(dim=0)
        if max_seqlen_q == 1:  # decode with all num_new_tokens = 1
            cu_seqlens_q_cpu = torch.arange(0, padded_size + 1, **CPU_KWARGS)
        elif all(l == 0 for l in cached_lens):  # prefill with no cache hit
            cu_seqlens_q_cpu = cu_seqlens_k_cpu
        else:  # normal extend prefill, with partial cache hit
            cu_seqlens_q_cpu = torch.tensor([0] + seqlens_q, **CPU_KWARGS).cumsum_(dim=0)

        page_table = self.page_table
        batch.attn_metadata = FIMetadata(
            cu_seqlens_q_cpu=cu_seqlens_q_cpu,
            cu_seqlens_k_cpu=cu_seqlens_k_cpu,
            indices=torch.cat([page_table[req.table_idx, : req.scheduled_len] for req in reqs]),
            last_page_len_cpu=self._get_ones_cpu(padded_size),
            seq_lens_cpu=seq_len_cpu,
            wrapper=self.decode_wrapper if batch.is_decode else self.prefill_wrapper,
        )

    def init_capture_graph(self, max_seq_len: int, bs_list: list[int]) -> None:
        """Allocate the buffers that captured decode graphs of these batch sizes read."""
        assert self.capture is None, "Capture already initialized."
        max_bs = max(bs_list)
        capture = CaptureBuffers.create(max_bs, max_seq_len, self.kvcache.device)
        capture.page_table = capture.page_table.view(-1)  # use 1D as ragged indices
        self.capture = capture
        self.capture_bs = sorted(bs_list)

    @cached_property
    def use_tensor_cores(self) -> bool:
        """Whether decode uses the tensor-core kernel: by default, from 4 Q heads per KV head."""
        if (override := FLASHINFER_USE_TENSOR_CORES) is not None:
            logger.warning(f"Overriding FlashInfer tensor core usage to {override}")
            return override
        GQA = self.config.num_qo_heads // self.config.num_kv_heads
        return GQA >= 4

    def prepare_for_capture(self, batch: Batch) -> None:
        """Create this batch size's graph wrapper over the fixed buffers, and plan a first batch."""
        from flashinfer import BatchDecodeWithPagedKVCacheWrapper

        bs = batch.size
        assert bs in self.capture_bs and bs not in self.graph_wrappers and self.capture
        capture = self.capture
        self.graph_wrappers[bs] = BatchDecodeWithPagedKVCacheWrapper(
            self.float_workspace_buffer,
            kv_layout="NHD",
            use_tensor_cores=self.use_tensor_cores,
            use_cuda_graph=True,
            backend="fa2",
            paged_kv_indptr_buffer=capture.cu_seqlens_k[: bs + 1],
            paged_kv_indices_buffer=capture.page_table,
            paged_kv_last_page_len_buffer=capture.seq_lens[:bs],
        )
        self.graph_wrappers[bs]._int_workspace_buffer = self.int_workspace_buffer
        self.prepare_metadata(batch)
        metadata = batch.attn_metadata
        assert isinstance(metadata, FIMetadata)
        metadata.wrapper = self.graph_wrappers[bs]
        self._initialize_metadata_once(metadata)

    def prepare_for_replay(self, batch: Batch) -> None:
        """Plan the real batch through its graph wrapper, which fills the fixed buffers."""
        metadata, bs = batch.attn_metadata, batch.padded_size
        assert isinstance(metadata, FIMetadata) and not metadata.initialized
        assert self.capture is not None and bs in self.capture_bs
        metadata.wrapper = self.graph_wrappers[bs]
        self._initialize_metadata_once(metadata)


@dataclass
class PagedAttentionMetadata:
    """What the TRT-LLM kernels read for one batch: GPU lengths and a table of page numbers."""

    cu_seqlens_k: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cache_seqlens: torch.Tensor
    max_seqlen_k: int
    max_seqlen_q: int

    page_table: torch.Tensor


class TRTLLMBackend:
    """TRT-LLM reads whole allocator pages, so its metadata holds page numbers."""

    def __init__(
        self,
        config: ModelConfig,
        kv_cache: MHAKVCache,
        page_table: torch.Tensor,
        page_size: int,
    ):
        """Keep the KV pool and its page size, and allocate a zeroed kernel workspace."""
        self.config = config
        self.kvcache = kv_cache
        self.page_table = page_table
        self.page_size = page_size
        self.capture: CaptureBuffers | None = None
        self.capture_bs: list[int] = []
        self.scale = config.head_dim**-0.5
        # XQA uses this workspace for synchronization counters; first use needs zeros.
        # https://docs.flashinfer.ai/generated/flashinfer.decode.xqa_batch_decode_with_kv_cache.html
        self.workspace_buffer = torch.zeros(
            128 * 1024 * 1024, dtype=torch.uint8, device=self.kvcache.device
        )

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch
    ) -> torch.Tensor:
        """Store the new K and V, then run the prefill or decode kernel: [T, q_heads, head_dim]."""
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
        from flashinfer.prefill import trtllm_batch_context_with_kv_cache

        metadata = batch.attn_metadata
        assert isinstance(metadata, PagedAttentionMetadata)
        self.kvcache.store_kv(k, v, batch.out_loc, layer_id)
        kv_cache = (self.kvcache.k[layer_id], self.kvcache.v[layer_id])
        # Q is a strided slice of fused QKV, but these kernels read packed rows. A
        # single-request batch hides the mismatch; later rows would read garbage.
        q = q.contiguous()
        if batch.is_prefill:
            return trtllm_batch_context_with_kv_cache(
                query=q,
                kv_cache=kv_cache,
                workspace_buffer=self.workspace_buffer,
                block_tables=metadata.page_table,
                seq_lens=metadata.cache_seqlens,
                max_q_len=metadata.max_seqlen_q,
                max_kv_len=metadata.max_seqlen_k,
                bmm1_scale=self.scale,
                bmm2_scale=1.0,
                cum_seq_lens_q=metadata.cu_seqlens_q,
                cum_seq_lens_kv=metadata.cu_seqlens_k,
                kv_layout="NHD",
                batch_size=batch.size,
                out_dtype=q.dtype,
            )
        return trtllm_batch_decode_with_kv_cache(
            query=q,
            kv_cache=kv_cache,
            workspace_buffer=self.workspace_buffer,
            block_tables=metadata.page_table,
            seq_lens=metadata.cache_seqlens,
            max_seq_len=metadata.max_seqlen_k,
            bmm1_scale=self.scale,
            bmm2_scale=1.0,
            kv_layout="NHD",
            out_dtype=q.dtype,
        )

    def prepare_metadata(self, batch: Batch) -> None:
        """Send the batch's lengths to the GPU, and turn its token slots into page numbers."""
        reqs = batch.padded_reqs

        padded_size = len(reqs)
        seqlens_q = [req.num_new_tokens for req in reqs]
        seqlens_k = [req.scheduled_len for req in reqs]
        cached_lens = [req.cached_len for req in reqs]
        max_seqlen_k = max(seqlens_k)
        max_seqlen_q = max(seqlens_q)
        CPU_KWARGS = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}

        device = self.kvcache.device
        cache_seqlens = torch.tensor(seqlens_k, **CPU_KWARGS)
        cache_seqlens = cache_seqlens.to(device, non_blocking=True)
        cu_seqlens_k = torch.tensor([0] + seqlens_k, **CPU_KWARGS).cumsum_(dim=0)
        cu_seqlens_k = cu_seqlens_k.to(device, non_blocking=True)

        if max_seqlen_q == 1:
            cu_seqlens_q = torch.arange(0, padded_size + 1, device=device, dtype=torch.int32)
        elif all(l == 0 for l in cached_lens):  # prefill with no cache hit
            cu_seqlens_q = cu_seqlens_k
        else:  # normal extend prefill, with partial cache hit
            cu_seqlens_q = torch.tensor([0] + seqlens_q, **CPU_KWARGS).cumsum_(dim=0)
            cu_seqlens_q = cu_seqlens_q.to(self.kvcache.device, non_blocking=True)

        page_table = self.page_table
        # The scheduler stores token slots. Keep one entry per physical page,
        # then convert its starting token offset to the kernel's page number.
        new_page_table = torch.stack(
            [page_table[req.table_idx, : max_seqlen_k : self.page_size] for req in reqs]
        )
        if self.page_size > 1:
            new_page_table.div_(self.page_size, rounding_mode="floor")
        batch.attn_metadata = PagedAttentionMetadata(
            cu_seqlens_k=cu_seqlens_k,
            cu_seqlens_q=cu_seqlens_q,
            cache_seqlens=cache_seqlens,
            max_seqlen_k=max_seqlen_k,
            max_seqlen_q=max_seqlen_q,
            page_table=new_page_table,
        )

    def init_capture_graph(self, max_seq_len: int, bs_list: list[int]) -> None:
        """Allocate the buffers that captured decode graphs read: one table entry per page."""
        assert self.capture is None, "Capture already initialized."
        max_bs = max(bs_list)
        capture = CaptureBuffers.create(
            max_bs, div_ceil(max_seq_len, self.page_size), self.kvcache.device
        )
        self.capture = capture
        self.capture_bs = sorted(bs_list)

    def prepare_for_capture(self, batch: Batch) -> None:
        """Give the batch metadata that views the fixed buffers; the graph records the addresses."""
        assert (bs := batch.size) in self.capture_bs and self.capture
        capture = self.capture
        metadata = PagedAttentionMetadata(
            cu_seqlens_k=capture.cu_seqlens_k[: bs + 1],
            cu_seqlens_q=capture.cu_seqlens_q[: bs + 1],
            cache_seqlens=capture.seq_lens[:bs],
            max_seqlen_k=capture.page_table.size(1) * self.page_size,
            max_seqlen_q=1,  # decode only
            page_table=capture.page_table[:bs, :],
        )
        batch.attn_metadata = metadata

    def prepare_for_replay(self, batch: Batch) -> None:
        """Copy the real batch's lengths and page numbers into the fixed buffers."""
        metadata, bs = batch.attn_metadata, batch.padded_size
        assert isinstance(metadata, PagedAttentionMetadata)
        assert self.capture is not None and bs in self.capture_bs
        # cu_seqlens_q is always [0, 1, 2, ..., bs] for decode (i.e. no-op)
        table_len = metadata.page_table.size(1)
        self.capture.cu_seqlens_k[: bs + 1].copy_(metadata.cu_seqlens_k)
        self.capture.seq_lens[:bs].copy_(metadata.cache_seqlens)
        self.capture.page_table[:bs, :table_len].copy_(metadata.page_table)


def validate_attn_backend(backend: str, allow_auto: bool = True) -> str:
    """SDPA supports eager operation and can hand decode off to FlashInfer."""
    if backend in ("sdpa", "sdpa,fi"):
        return backend
    if backend == "auto" and allow_auto:
        return backend
    names = backend.split(",")
    if len(names) not in (1, 2) or any(n not in ("fi", "trtllm") for n in names):
        raise ValueError(
            "Attention backend must be sdpa, fi, trtllm, or a supported prefill,decode pair"
        )
    return backend


def create_attention_backend(
    backend: str,
    config: ModelConfig,
    kv_cache: MHAKVCache,
    page_table: torch.Tensor,
    page_size: int,
) -> AttentionBackend:
    """Build the named backend. Two different names make a HybridBackend."""
    validate_attn_backend(backend, allow_auto=False)
    names = backend.split(",")
    if len(names) == 2 and names[0] != names[1]:
        return HybridBackend(
            create_attention_backend(names[0], config, kv_cache, page_table, page_size),
            create_attention_backend(names[1], config, kv_cache, page_table, page_size),
        )
    if names[0] == "sdpa":
        return SDPABackend(config, kv_cache, page_table)
    if names[0] == "fi":
        return FlashInferBackend(config, kv_cache, page_table)
    return TRTLLMBackend(config, kv_cache, page_table, page_size)


# These types document the concrete choices; no plugin registry or abstract
# class is needed to dispatch these kernels.
AttentionBackend = SDPABackend | FlashInferBackend | TRTLLMBackend | HybridBackend
AttentionMetadata = list[torch.Tensor | None] | FIMetadata | PagedAttentionMetadata
