"""Attention over a paged KV pool with PyTorch SDPA, FlashInfer FA2 or TRT-LLM.

T counts new tokens across the batch. Each layer passes Q as [T, query_heads, head_dim]
and K and V as [T, kv_heads * head_dim]. Head counts are local to this rank.
"""

from __future__ import annotations

from dataclasses import dataclass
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
    from nanosgl.kvcache import PagedKVCache


class SDPABackend:
    """Eager PyTorch SDPA over equal-length sequences, or individual ragged rows.

    Each request gathers a different number of past tokens. Those shapes change
    at every step, so CUDA graphs need the paged decode backend instead.
    """

    def __init__(self, config: ModelConfig, kv_cache: PagedKVCache, page_table: torch.Tensor):
        """Keep the KV pool, address table and per-device attention geometry."""
        self.kv_cache, self.page_table = kv_cache, page_table
        self.head_dim = config.head_dim
        self.tp_size = get_tp_info().size
        self.query_heads_per_kv_head = div_even(config.num_qo_heads, self.tp_size) // div_even(
            config.num_kv_heads, self.tp_size, allow_replicate=True
        )
        # Estimate when FlashAttention may split KV across workers. Below
        # 80% occupancy with two 64-row query blocks per SM, a split can
        # change BF16 rounding. Keep the explicit mask for those small tails.
        self.min_flash_blocks = 0
        if config.reference and page_table.is_cuda:
            multiprocessors = torch.cuda.get_device_properties(
                page_table.device
            ).multi_processor_count
            self.min_flash_blocks = 0.8 * 2 * multiprocessors

    def prepare_metadata(self, batch: Batch) -> None:
        """Snapshot slot IDs before the scheduler can reuse a row on another stream."""
        if batch.uniform:
            first = batch.requests[0]
            # Snapshot [B, S] physical addresses in request order. A single
            # index_select later gathers the whole batch from each layer's KV.
            slots = None
            if first.cached_len:
                slots = (
                    self.page_table[:, : first.scheduled_len]
                    .index_select(0, batch.table_rows)
                    .flatten()
                )
            batch.attn_metadata = [slots]
            return
        batch.attn_metadata = [
            self.page_table[request.table_row, : request.scheduled_len].clone()
            if request.cached_len
            else None
            for request in batch.requests
        ]

    def forward(self, q, k, v, cache_id, batch):
        """Fresh prompts use projected KV directly. Continuations read the whole prefix."""
        from torch.nn import functional as F
        from torch.nn.attention.bias import causal_lower_right

        sequences = batch.size if batch.uniform else 1

        def as_sdpa_input(projection):
            """Restore [B, L, heads, D] and move heads before tokens for SDPA."""
            # Q and gathered KV already have separate head axes. The same view
            # also splits the last dimension of freshly projected K and V.
            return projection.view(
                sequences, len(projection) // sequences, -1, self.head_dim
            ).transpose(1, 2)

        self.kv_cache.store_kv(k, v, batch.kv_write_slots, cache_id)
        request_outputs = []
        token_start = 0
        # A rectangular group has one shared length and one packed slot map.
        # Ragged requests each need their own length and map.
        groups = batch.requests[:1] if batch.uniform else batch.requests
        for request, kv_slots in zip(groups, batch.attn_metadata, strict=True):
            token_end = token_start + sequences * request.num_new_tokens
            token_rows = slice(token_start, token_end)
            query = as_sdpa_input(q[token_rows])  # [B, query_heads, new_tokens, head_dim]
            attention_mask = batch.attention_mask
            expand_kv_heads = attention_mask is not None or q.dtype == torch.float32
            if kv_slots is None:
                keys, values = as_sdpa_input(k[token_rows]), as_sdpa_input(v[token_rows])
            else:
                # Flatten pages into [slots, Hkv, D]. Gather S slots in sequence
                # order, including this chunk, then reshape for SDPA to [B, Hkv, S, D].
                keys, values = (
                    as_sdpa_input(cache[cache_id].flatten(0, 1).index_select(0, kv_slots))
                    for cache in (self.kv_cache.k, self.kv_cache.v)
                )
                # Queries are the last rows of the full causal triangle.
                # With 2 cached tokens and 2 new ones the rows are 1110, 1111.
                padding = batch.prefill_padding // sequences
                query_length = request.num_new_tokens + padding
                if query_length > 1:
                    global_query_blocks = (
                        sequences * self.tp_size * q.size(1) * div_ceil(query_length, 64)
                    )
                    if q.dtype == torch.bfloat16 and global_query_blocks >= self.min_flash_blocks:
                        # Pad on the left so the real queries stay on the last
                        # causal rows. No extra keys or values enter attention.
                        if padding:
                            query = F.pad(query, (0, 0, padding, 0))
                        # Query i sees keys 0 through S - query_length + i.
                        attention_mask = causal_lower_right(query_length, request.scheduled_len)
                    else:
                        # Broadcasting [kv_length] against [new_tokens, 1] gives
                        # one [new_tokens, kv_length] visibility mask shared by all heads.
                        key_positions = torch.arange(request.scheduled_len, device=q.device)
                        query_positions = batch.positions[
                            token_start : token_start + request.num_new_tokens, None
                        ]
                        attention_mask = key_positions <= query_positions
                        expand_kv_heads = True  # Memory-efficient SDPA needs equal head counts.
            if expand_kv_heads:
                # Each KV head serves consecutive query heads. For a ratio of
                # two, repeat_interleave maps [K0, K1] to [K0, K0, K1, K1].
                keys = keys.repeat_interleave(self.query_heads_per_kv_head, dim=1)
                values = values.repeat_interleave(self.query_heads_per_kv_head, dim=1)
            # FlashAttention chooses how to split KV from batch * heads * query
            # blocks. A TP shard can fall below the cutoff even on a fresh
            # prompt. Restore that count and keep one copy of each sequence.
            local_query_blocks = sequences * query.size(1) * div_ceil(query.size(2), 64)
            if (
                self.tp_size > 1
                and q.dtype == torch.bfloat16
                and batch.attention_mask is None  # Masked SDPA does not use FlashAttention.
                and local_query_blocks < self.min_flash_blocks
            ):
                # [B, heads, length, D] -> [TP * B, heads, length, D].
                query, keys, values = (
                    tensor.expand(self.tp_size, -1, -1, -1)
                    if sequences == 1
                    else tensor.repeat(self.tp_size, 1, 1, 1)
                    for tensor in (query, keys, values)
                )
            output = F.scaled_dot_product_attention(
                query,
                keys,
                values,
                attn_mask=attention_mask,
                is_causal=kv_slots is None and attention_mask is None,
                enable_gqa=not expand_kv_heads,
            )
            # Keep one copy, skip left padding and restore token-major order.
            real_output = output[:sequences, :, -request.num_new_tokens :]
            request_outputs.append(real_output.transpose(1, 2).flatten(0, 1))
            token_start = token_end
        return torch.cat(request_outputs)  # [T, query_heads, head_dim]


def _token_offsets(lengths: list[int]) -> torch.Tensor:
    """Turn lengths [5, 3] into offsets [0, 5, 8]. Request two owns rows 5 through 7."""
    return torch.tensor([0, *lengths], dtype=torch.int32, pin_memory=True).cumsum_(0)


logger = init_logger(__name__)


@dataclass
class FlashInferMetadata:
    """What FlashInfer plans a batch from: sequence boundaries on the CPU, KV slots on the GPU."""

    kv_lengths: torch.Tensor  # [B] on CPU
    kv_offsets: torch.Tensor  # [B + 1] on CPU
    kv_slots: torch.Tensor  # [sum(kv_lengths)] on GPU
    query_offsets: torch.Tensor | None  # Only prefill has variable query lengths.
    wrapper: BatchPrefillWithPagedKVCacheWrapper | BatchDecodeWithPagedKVCacheWrapper | None = None


class FlashInferBackend:
    """FlashInfer's FA2 kernels, reading the KV pool as pages of one token.

    A batch is planned once, by the first layer that runs it. Later layers reuse the plan.
    """

    def __init__(
        self, config: ModelConfig, kv_cache: PagedKVCache, page_table: torch.Tensor
    ) -> None:
        """Create the prefill and decode wrappers over one shared workspace."""
        from flashinfer import (
            BatchDecodeWithPagedKVCacheWrapper,
            BatchPrefillWithPagedKVCacheWrapper,
        )

        self.kv_cache = kv_cache
        self.page_table = page_table
        self.device = self.kv_cache.device
        # FA2 decode normally uses tensor cores with at least four queries per KV head.
        self.use_tensor_cores = config.num_qo_heads // config.num_kv_heads >= 4
        if FLASHINFER_USE_TENSOR_CORES is not None:
            self.use_tensor_cores = FLASHINFER_USE_TENSOR_CORES
            logger.warning(f"Overriding FlashInfer tensor core usage to {self.use_tensor_cores}")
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

        # Both planners share workspace; plan_ready below guards its asynchronous reuse.
        self.int_workspace_buffer = self.prefill_wrapper._int_workspace_buffer
        self.decode_wrapper._int_workspace_buffer = self.int_workspace_buffer

        tp_size = get_tp_info().size
        self.local_query_heads = div_even(config.num_qo_heads, tp_size)
        self.local_kv_heads = div_even(config.num_kv_heads, tp_size, allow_replicate=True)
        self.head_dim = config.head_dim
        self.graph_wrappers: dict[int, BatchDecodeWithPagedKVCacheWrapper] = {}
        self.plan_ready = torch.cuda.Event()
        self.plan_ready.record()

    def prepare_metadata(self, batch: Batch) -> None:
        """Snapshot all slots, in sequence order, before the scheduler can reuse a row."""
        requests = batch.padded_requests
        lengths = [request.scheduled_len for request in requests]
        batch.attn_metadata = FlashInferMetadata(
            kv_lengths=torch.tensor(lengths, dtype=torch.int32, pin_memory=True),
            kv_offsets=_token_offsets(lengths),
            kv_slots=torch.cat(
                [
                    self.page_table[request.table_row, : request.scheduled_len]
                    for request in requests
                ]
            ),
            query_offsets=_token_offsets([request.num_new_tokens for request in requests])
            if batch.is_prefill
            else None,
        )

    def _plan(self, batch: Batch, wrapper) -> None:
        """Plan on the engine stream. Later layers reuse the planned wrapper."""
        metadata = batch.attn_metadata
        # FlashInfer reuses a pinned host buffer for an asynchronous copy.
        # Wait for that copy before the next plan overwrites the buffer.
        self.plan_ready.synchronize()
        # FlashInfer sees pages of one token, so every last page contains one token.
        last_page_lengths = torch.ones_like(metadata.kv_lengths, pin_memory=True)
        geometry = {
            "num_qo_heads": self.local_query_heads,
            "num_kv_heads": self.local_kv_heads,
            "page_size": 1,
            "pos_encoding_mode": "NONE",
            "seq_lens": metadata.kv_lengths,
            "q_data_type": self.kv_cache.dtype,
            "kv_data_type": self.kv_cache.dtype,
            "non_blocking": True,
        }
        if batch.is_prefill:
            wrapper.plan(
                qo_indptr=metadata.query_offsets,
                paged_kv_indptr=metadata.kv_offsets,
                paged_kv_indices=metadata.kv_slots,
                paged_kv_last_page_len=last_page_lengths,
                head_dim_qk=self.head_dim,
                causal=True,
                **geometry,
            )
        else:
            wrapper.plan(
                indptr=metadata.kv_offsets,
                indices=metadata.kv_slots,
                last_page_len=last_page_lengths,
                head_dim=self.head_dim,
                data_type=self.kv_cache.dtype,
                **geometry,
            )
        self.plan_ready.record()
        metadata.wrapper = wrapper

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cache_id: int, batch: Batch
    ) -> torch.Tensor:
        """Store the new K and V, then attend: q [T, q_heads, head_dim] -> the same shape."""

        self.kv_cache.store_kv(k, v, batch.kv_write_slots, cache_id)
        if batch.attn_metadata.wrapper is None:
            self._plan(batch, self.prefill_wrapper if batch.is_prefill else self.decode_wrapper)
        # [pages, page_size, heads, dim] -> [slots, 1, heads, dim] without copying.
        # Physical slot IDs then work for any allocator page size.
        kv_cache = tuple(
            cache[cache_id].flatten(0, 1).unsqueeze(1)
            for cache in (self.kv_cache.k, self.kv_cache.v)
        )
        return batch.attn_metadata.wrapper.run(q=q, paged_kv_cache=kv_cache)

    def init_capture_graph(self, max_seq_len: int, max_batch_size: int) -> None:
        """Every captured size shares these fixed GPU addresses for the next decode."""
        self.graph_offsets = torch.arange(max_batch_size + 1, dtype=torch.int32, device=self.device)
        self.graph_slots = torch.zeros(
            max_batch_size * max_seq_len, dtype=torch.int32, device=self.device
        )
        self.graph_last_page_lengths = torch.ones(
            max_batch_size, dtype=torch.int32, device=self.device
        )

    def prepare_for_capture(self, batch: Batch) -> None:
        """Capture one decode wrapper per batch size, initially with one token per row."""
        from flashinfer import BatchDecodeWithPagedKVCacheWrapper

        wrapper = BatchDecodeWithPagedKVCacheWrapper(
            self.float_workspace_buffer,
            kv_layout="NHD",
            use_tensor_cores=self.use_tensor_cores,
            use_cuda_graph=True,
            backend="fa2",
            paged_kv_indptr_buffer=self.graph_offsets[: batch.size + 1],
            paged_kv_indices_buffer=self.graph_slots,
            paged_kv_last_page_len_buffer=self.graph_last_page_lengths[: batch.size],
        )
        wrapper._int_workspace_buffer = self.int_workspace_buffer
        self.graph_wrappers[batch.size] = wrapper
        self.prepare_metadata(batch)
        self._plan(batch, wrapper)

    def prepare_for_replay(self, batch: Batch) -> None:
        """The wrapper copies the real batch's slot IDs into the captured buffers."""
        self._plan(batch, self.graph_wrappers[batch.padded_size])


class TRTLLMBackend:
    """TRT-LLM reads whole allocator pages, so its metadata holds page numbers."""

    def __init__(
        self,
        config: ModelConfig,
        kv_cache: PagedKVCache,
        page_table: torch.Tensor,
        page_size: int,
    ):
        """Keep the KV pool and its page size, and allocate a zeroed kernel workspace."""
        self.kv_cache = kv_cache
        self.page_table = page_table
        self.page_size = page_size
        self.scale = config.head_dim**-0.5
        # XQA uses this workspace for synchronization counters; first use needs zeros.
        # https://docs.flashinfer.ai/generated/flashinfer.decode.xqa_batch_decode_with_kv_cache.html
        self.workspace_buffer = torch.zeros(
            128 * 1024 * 1024, dtype=torch.uint8, device=self.kv_cache.device
        )

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cache_id: int, batch: Batch
    ) -> torch.Tensor:
        """Store the new K and V, then run the prefill or decode kernel: [T, q_heads, head_dim]."""
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
        from flashinfer.prefill import trtllm_batch_context_with_kv_cache

        self.kv_cache.store_kv(k, v, batch.kv_write_slots, cache_id)
        kv_cache = (self.kv_cache.k[cache_id], self.kv_cache.v[cache_id])
        # Q is a strided slice of fused QKV, but these kernels read packed rows. A
        # single-request batch hides the mismatch; later rows would read garbage.
        kernel = (
            trtllm_batch_context_with_kv_cache
            if batch.is_prefill
            else trtllm_batch_decode_with_kv_cache
        )
        return kernel(
            query=q.contiguous(),
            kv_cache=kv_cache,
            workspace_buffer=self.workspace_buffer,
            bmm1_scale=self.scale,
            bmm2_scale=1.0,
            kv_layout="NHD",
            out_dtype=q.dtype,
            **batch.attn_metadata,
        )

    def prepare_metadata(self, batch: Batch) -> None:
        """Send lengths to the GPU and turn each page's first token slot into a page number."""
        requests = batch.padded_requests
        kv_lengths = [request.scheduled_len for request in requests]
        max_kv_length = max(kv_lengths)
        device = self.kv_cache.device
        # With 16-token pages, slots [32, 33, ..., 47, 0, 1] give starts [32, 0]
        # and then page numbers [2, 0]. Sequence lengths bound each row's reads.
        page_numbers = torch.stack(
            [
                self.page_table[request.table_row, : max_kv_length : self.page_size]
                for request in requests
            ]
        )
        page_numbers.div_(self.page_size, rounding_mode="floor")
        lengths = torch.tensor(kv_lengths, dtype=torch.int32, pin_memory=True)
        # Build the kernel's keyword arguments once for all layers in this batch.
        batch.attn_metadata = {
            "block_tables": page_numbers,  # [B, max_pages]
            "seq_lens": lengths.to(device, non_blocking=True),  # [B]
        }
        if batch.is_prefill:
            query_lengths = [request.num_new_tokens for request in requests]
            batch.attn_metadata.update(
                batch_size=batch.size,
                max_q_len=max(query_lengths),
                max_kv_len=max_kv_length,
                cum_seq_lens_q=_token_offsets(query_lengths).to(device, non_blocking=True),
                cum_seq_lens_kv=_token_offsets(kv_lengths).to(device, non_blocking=True),
            )
        else:
            batch.attn_metadata["max_seq_len"] = max_kv_length

    def init_capture_graph(self, max_seq_len: int, max_batch_size: int) -> None:
        """Decode only needs a length and a row of whole page numbers per request."""
        device = self.kv_cache.device
        max_pages = div_ceil(max_seq_len, self.page_size)
        self.graph_lengths = torch.ones(max_batch_size, dtype=torch.int32, device=device)
        self.graph_pages = torch.zeros(
            (max_batch_size, max_pages), dtype=torch.int32, device=device
        )

    def prepare_for_capture(self, batch: Batch) -> None:
        """Record views of the fixed addresses for this graph size."""
        batch.attn_metadata = {
            "block_tables": self.graph_pages[: batch.size],
            "seq_lens": self.graph_lengths[: batch.size],
            "max_seq_len": self.graph_pages.size(1) * self.page_size,
        }

    def prepare_for_replay(self, batch: Batch) -> None:
        """Only the occupied columns need refreshing. The lengths bound all reads."""
        pages = batch.attn_metadata["block_tables"]
        self.graph_lengths[: batch.padded_size].copy_(batch.attn_metadata["seq_lens"])
        self.graph_pages[: batch.padded_size, : pages.size(1)].copy_(pages)


def validate_attn_backend(backend: str, allow_auto: bool = True) -> str:
    """SDPA supports eager operation and can hand decode off to FlashInfer."""
    if backend in ("sdpa", "sdpa,fi"):
        return backend
    if backend == "auto" and allow_auto:
        return backend
    names = backend.split(",")
    if len(names) not in (1, 2) or any(name not in ("fi", "trtllm") for name in names):
        raise ValueError(
            "Attention backend must be sdpa, fi, trtllm, or a supported prefill,decode pair"
        )
    return backend


AttentionBackend = SDPABackend | FlashInferBackend | TRTLLMBackend
AttentionMetadata = list[torch.Tensor | None] | FlashInferMetadata | dict[str, torch.Tensor | int]


def create_attention_backends(
    backend: str,
    config: ModelConfig,
    kv_cache: PagedKVCache,
    page_table: torch.Tensor,
    page_size: int,
) -> dict[str, AttentionBackend]:
    """Pick kernels once at startup. A single name shares one workspace across both phases."""
    names = validate_attn_backend(backend, allow_auto=False).split(",")

    def build(name):
        if name == "sdpa":
            return SDPABackend(config, kv_cache, page_table)
        if name == "fi":
            return FlashInferBackend(config, kv_cache, page_table)
        return TRTLLMBackend(config, kv_cache, page_table, page_size)

    prefill = build(names[0])
    decode = prefill if names[-1] == names[0] else build(names[-1])
    return {"prefill": prefill, "decode": decode}
