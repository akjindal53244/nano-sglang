"""The KV allocator and the radix prefix cache on a CPU: who owns each page, and when."""

from types import SimpleNamespace

import pytest
import torch
from nanosgl.kvcache import KVCacheManager


@pytest.fixture
def cache():
    """Four pages of four tokens. Row 0 of the table maps position p to slot p."""
    table = torch.arange(16, dtype=torch.int32).view(1, 16)
    return KVCacheManager(4, 4, table, cache_type="radix")


def test_empty_prefix_has_valid_empty_indices(cache):
    """A miss returns the root: zero tokens and an empty slot tensor, not an error."""
    handle = cache.prefix_cache.match_prefix(torch.tensor([], dtype=torch.int32))
    assert handle.cached_len == 0
    assert handle.get_matched_indices().numel() == 0


def test_split_locks_and_eviction_keep_accounting_consistent(cache):
    """A partial match splits an edge; locking its first half leaves only the second evictable."""
    tree = cache.prefix_cache
    ids = torch.arange(8, dtype=torch.int32)
    tree.insert_prefix(ids, ids.clone())
    prefix = tree.match_prefix(ids[:4])  # Splits the eight-token edge in two.
    tree.lock_handle(prefix)
    tree.check_integrity()
    assert tree.protected_size == 4
    assert tree.evict(4).tolist() == [4, 5, 6, 7]  # Only the unlocked half can go.
    tree.check_integrity()
    tree.lock_handle(prefix, unlock=True)
    tree.check_integrity()


def test_integrity_check_detects_corrupt_counters(cache):
    """The check recounts the tree, so a counter that has drifted from it is reported."""
    cache.prefix_cache.evictable_size = 4
    with pytest.raises(RuntimeError, match="accounting"):
        cache.prefix_cache.check_integrity()


@pytest.mark.parametrize("page_size", [4, 8])
def test_eviction_returns_whole_aligned_pages(page_size):
    """Evicted token slots return to the free list as whole pages, each named by its first slot."""
    cache = KVCacheManager(4, page_size, torch.empty(1), cache_type="radix")
    cache._allocate(4)  # Exhaust the pool, then let the tree own three of its pages.
    slots = torch.arange(3 * page_size, dtype=torch.int32)
    cache.prefix_cache.insert_prefix(slots.clone(), slots)
    pages = torch.cat([cache._allocate(1), cache._allocate(2)])  # The first evicts the node.
    # The free list holds each page's first token slot: a multiple of the page size.
    assert sorted(pages.tolist()) == [0, page_size, 2 * page_size]
    assert cache._page_to_token(pages).sort().values.tolist() == slots.tolist()
    assert cache.prefix_cache.total_size == 0 and len(cache.free_pages) == 0


def test_duplicate_prefix_repoints_the_live_row_before_freeing_its_pages():
    """Two misses on one prompt: the loser keeps decoding after its copy is freed."""
    table = torch.zeros((2, 16), dtype=torch.int32)
    cache = KVCacheManager(8, 1, table, cache_type="radix")
    ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32)

    def admit(row):
        """Miss the cache, give the row four fresh slots, and return the request that owns them."""
        handle = cache.prefix_cache.match_prefix(ids[:-1])
        cache.lock(handle)
        table[row, :4] = cache._page_to_token(cache._allocate(4))
        return SimpleNamespace(
            input_ids=ids.clone(), cached_len=4, table_idx=row, cache_handle=handle
        )

    winner, loser = admit(0), admit(1)
    cache.cache_req(winner, finished=False)
    cache.cache_req(loser, finished=False)

    # The loser now reads the winner's pages; its own are free for reallocation.
    assert table[1, :4].tolist() == table[0, :4].tolist()
    assert not set(cache.free_pages.tolist()) & set(table[1, :4].tolist())
    assert sorted(cache.free_pages.tolist()) == [4, 5, 6, 7]
