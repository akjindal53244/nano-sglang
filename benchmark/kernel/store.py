"""Check the Triton KV store against PyTorch indexing, then time both in CUDA graphs."""

from __future__ import annotations

import torch
from nanosgl.distributed import DistributedInfo, set_parallel_info
from nanosgl.kvcache import PagedKVCache
from triton.testing import do_bench_cudagraph


def main():
    """Check store_kv for 1 to 32768 tokens, and print its time next to PyTorch indexing."""
    head_dim, num_slots = 128, 1 << 20
    single_rank = DistributedInfo(0, 1)
    set_parallel_info(single_rank, single_rank)
    cache = PagedKVCache(
        num_kv_heads=1,
        num_layers=1,
        head_dim=head_dim,
        num_pages=num_slots,
        page_size=1,
        dtype=torch.float16,
        device=torch.device("cuda"),
    )
    key_cache, value_cache = cache.k.view(num_slots, head_dim), cache.v.view(num_slots, head_dim)
    for num_tokens in [2**exponent for exponent in range(16)]:
        # Slots must be unique because duplicates make the expected result ambiguous.
        slots = torch.randperm(num_slots, device="cuda")[:num_tokens].to(torch.int32)
        packed = torch.randn((num_tokens, head_dim * 4), device="cuda", dtype=torch.float16)
        keys, values = packed[:, :head_dim], packed[:, head_dim : 2 * head_dim]  # Strided views.
        cache.store_kv(keys, values, slots, cache_id=0)
        assert torch.equal(key_cache[slots], keys) and torch.equal(value_cache[slots], values), (
            num_tokens
        )

        def store_with_indexing(indices=slots.long()):
            """Store the same keys and values with two PyTorch assignments."""
            key_cache[indices] = keys
            value_cache[indices] = values

        triton_ms = do_bench_cudagraph(lambda: cache.store_kv(keys, values, slots, cache_id=0))
        torch_ms = do_bench_cudagraph(store_with_indexing)
        bytes_written = 2 * num_tokens * head_dim * key_cache.element_size()
        print(
            f"T={num_tokens:6d}: Triton {triton_ms * 1e3:7.2f} us "
            f"({bytes_written / triton_ms / 1e6:6.1f} GB/s), indexing {torch_ms * 1e3:7.2f} us"
        )


if __name__ == "__main__":
    main()
