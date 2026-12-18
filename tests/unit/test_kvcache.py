"""The KV allocator and the radix prefix cache on a CPU: who owns each page, and when."""

from types import SimpleNamespace

import pytest
import torch
from nanosgl.kvcache import KVCacheManager


@pytest.fixture
def cache():
    """Four pages of four tokens. Row 0 of the table maps position p to slot p."""
    page_table = torch.arange(16, dtype=torch.int32).view(1, 16)
    return KVCacheManager(4, 4, page_table, cache_type="radix")


def test_empty_prefix_has_valid_empty_indices(cache):
    """A miss returns the root: zero tokens and an empty slot tensor, not an error."""
    prefix = cache.prefix_cache.match_prefix(torch.tensor([], dtype=torch.int32))
    assert prefix.prefix_length == 0
    assert prefix.collect_kv_slots().numel() == 0


def test_active_prefix_survives_repeated_edge_splits(cache):
    """Shorter matches can split a long edge while the original request still decodes."""
    tree = cache.prefix_cache
    tokens = torch.arange(12, dtype=torch.int32)
    slots = torch.roll(tokens, 4)
    _, full = tree.insert_prefix(tokens, slots)
    tree.update_locks(full, +1)
    for length in (8, 4):
        assert tree.match_prefix(tokens[:length]).prefix_length == length
        assert tree.match_prefix(tokens) is full
        assert full.prefix_length == tree.protected_size == 12
        assert torch.equal(full.collect_kv_slots(), slots)
        tree.check_integrity()
    tree.update_locks(full, -1)
    assert tree.evictable_size == 12


def test_private_pages_skip_the_tree_and_live_through_decode():
    table = torch.empty(1, 8, dtype=torch.int32)
    cache = KVCacheManager(2, 4, table, cache_type="naive")
    assert cache.prefix_cache is None
    request = SimpleNamespace(table_row=0, cached_len=0, scheduled_len=5)
    cache.allocate_paged([request])
    request.cached_len = 5
    cache.cache_request_prefix(request, finished=False)
    assert cache.available_tokens == 0
    cache.cache_request_prefix(request, finished=True)
    assert cache.available_tokens == 8
    cache.check_integrity()


def test_split_locks_and_eviction_keep_accounting_consistent(cache):
    """A partial match splits an edge; locking its first half leaves only the second evictable."""
    tree = cache.prefix_cache
    token_ids = torch.arange(8, dtype=torch.int32)
    tree.insert_prefix(token_ids, token_ids.clone())
    prefix = tree.match_prefix(token_ids[:4])  # Splits the eight-token edge in two.
    tree.update_locks(prefix, +1)
    tree.check_integrity()
    assert tree.protected_size == 4
    assert tree.evict(4).tolist() == [4, 5, 6, 7]  # Only the unlocked half can go.
    tree.check_integrity()
    tree.update_locks(prefix, -1)
    tree.check_integrity()


def test_integrity_check_detects_corrupt_counters(cache):
    """The check recounts the tree, so a counter that has drifted from it is reported."""
    cache.prefix_cache.evictable_size = 4
    with pytest.raises(RuntimeError, match="accounting"):
        cache.prefix_cache.check_integrity()


def test_idle_cache_detects_an_unreleased_prefix_lock(cache):
    """A leaked lock keeps a page unavailable even when the page count still adds up."""
    slots = cache._expand_pages_to_slots(cache._allocate_pages(1))
    _, prefix = cache.prefix_cache.insert_prefix(torch.arange(4), slots)
    cache.prefix_cache.update_locks(prefix, +1)
    with pytest.raises(RuntimeError, match="locked"):
        cache.check_integrity()
    cache.prefix_cache.update_locks(prefix, -1)
    cache.check_integrity()


@pytest.mark.parametrize("page_size", [4, 8])
def test_eviction_returns_whole_aligned_pages(page_size):
    """Evicted token slots return to the free list as whole pages, each named by its first slot."""
    cache = KVCacheManager(4, page_size, torch.empty(1), cache_type="radix")
    cache._allocate_pages(4)  # Exhaust the pool, then let the tree own three of its pages.
    slots = torch.arange(3 * page_size, dtype=torch.int32)
    cache.prefix_cache.insert_prefix(slots.clone(), slots)
    pages = torch.cat(
        [cache._allocate_pages(1), cache._allocate_pages(2)]
    )  # The first evicts the node.
    # The free list holds each page's first token slot: a multiple of the page size.
    assert sorted(pages.tolist()) == [0, page_size, 2 * page_size]
    assert cache._expand_pages_to_slots(pages).sort().values.tolist() == slots.tolist()
    assert cache.prefix_cache.total_size == 0 and len(cache.free_page_starts) == 0


def test_duplicate_prefix_repoints_the_live_row_before_freeing_its_pages():
    """Two misses on one prompt: the second request keeps decoding after its copy is freed."""
    page_table = torch.zeros((2, 16), dtype=torch.int32)
    cache = KVCacheManager(8, 1, page_table, cache_type="radix")
    token_ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32)

    def admit_request(row):
        """Miss the cache, give the row four fresh slots, and return the request that owns them."""
        prefix = cache.prefix_cache.match_prefix(token_ids[:-1])
        cache.prefix_cache.update_locks(prefix, +1)
        page_table[row, :4] = cache._expand_pages_to_slots(cache._allocate_pages(4))
        return SimpleNamespace(
            input_ids=token_ids.clone(), cached_len=4, table_row=row, cached_prefix=prefix
        )

    first_request, second_request = admit_request(0), admit_request(1)
    cache.cache_request_prefix(first_request, finished=False)
    cache.cache_request_prefix(second_request, finished=False)

    # The second request now reads the first request's pages; its own are free for reallocation.
    assert page_table[1, :4].tolist() == page_table[0, :4].tolist()
    assert not set(cache.free_page_starts.tolist()) & set(page_table[1, :4].tolist())
    assert sorted(cache.free_page_starts.tolist()) == [4, 5, 6, 7]
