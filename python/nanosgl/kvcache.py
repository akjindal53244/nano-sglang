"""KV storage, physical page allocation, and reusable prompt prefixes."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from itertools import count

import numpy as np
import torch
import triton
import triton.language as tl
from nanosgl.core import Request
from nanosgl.distributed import get_tp_info
from nanosgl.utils import align_ceil, align_down, div_even


@triton.jit
def _store_kv_kernel(
    k, v, k_cache, v_cache, kv_write_slots, k_stride, v_stride, row_width, BLOCK: tl.constexpr
):
    """One program copies one token's local KV heads into its physical slot."""
    token = tl.program_id(0)
    # The slot fits in int32, but slot * row_width can exceed it in a large pool.
    slot = tl.load(kv_write_slots + token).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < row_width  # BLOCK rounds up to a power of two.
    # A fused QKV projection can have gaps between rows. Cache rows are packed.
    cache_offsets = slot * row_width + offsets
    tl.store(k_cache + cache_offsets, tl.load(k + token * k_stride + offsets, mask=mask), mask)
    tl.store(v_cache + cache_offsets, tl.load(v + token * v_stride + offsets, mask=mask), mask)


def store_kv(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_write_slots: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> None:
    """Scatter K and V from [T, row_width] into [slots, row_width] using kv_write_slots [T]."""
    assert k.stride(-1) == v.stride(-1) == 1 and k_cache.is_contiguous() and v_cache.is_contiguous()
    if not k_cache.is_cuda:  # The same scatter for CPU model tests.
        k_cache[kv_write_slots], v_cache[kv_write_slots] = k, v
        return
    row_width = k_cache.shape[1]  # local_kv_heads * head_dim
    grid = (len(kv_write_slots),)
    _store_kv_kernel[grid](
        k,
        v,
        k_cache,
        v_cache,
        kv_write_slots,
        k.stride(0),
        v.stride(0),
        row_width,
        BLOCK=triton.next_power_of_2(row_width),
    )


class PagedKVCache:
    """Paged storage: [K/V, layer, page, token, local KV head, head dimension]."""

    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        """Record the layout and allocate the pages. Under TP a rank stores only its heads."""
        local_heads = div_even(num_kv_heads, get_tp_info().size, allow_replicate=True)
        self.layout = (num_layers, page_size, local_heads, head_dim)
        self.device, self.dtype = device, dtype
        self.resize(num_pages)

    def resize(self, num_pages: int) -> None:
        """Replace the storage. Startup sizes it twice: for a warm-up, then for real."""
        self.k = self.v = None
        torch.cuda.empty_cache()
        num_layers, page_size, local_heads, head_dim = self.layout
        buffer = torch.empty(
            (2, num_layers, num_pages, page_size, local_heads, head_dim),
            device=self.device,
            dtype=self.dtype,
        )
        # unbind gives two views of the same allocation. Each layer now
        # indexes [num_pages, page_size, local_heads, head_dim].
        self.k, self.v = buffer.unbind(0)

    def store_kv(
        self, k: torch.Tensor, v: torch.Tensor, kv_write_slots: torch.Tensor, cache_id: int
    ):
        """Write one layer's new K and V rows [T, heads * head_dim] to the slots in kv_write_slots."""
        # Flatten [page, token, head, dim] to [slot, head * dim]: kv_write_slots holds
        # physical token slots even when attention kernels address whole pages.
        store_kv(
            self.k[cache_id].flatten(0, 1).flatten(1),
            self.v[cache_id].flatten(0, 1).flatten(1),
            kv_write_slots,
            k,
            v,
        )


# A logical clock orders LRU eviction. Wall time could tie differently per process,
# and every TP rank must evict the same nodes to keep identical batches.
_lru_clock = count()


@dataclass(eq=False)
class RadixTreeNode:
    """One edge of the prefix tree: a run of tokens and the KV slots that hold them.

    The edges from the root to a node spell one cached prefix. ``lock_count`` counts
    the requests whose locked prefix passes through here, and ``timestamp`` orders
    eviction. Nodes compare by identity for equality, and by age for the heap.
    """

    token_ids: torch.Tensor  # CPU token IDs on this compressed edge.
    kv_slots: torch.Tensor  # Corresponding physical KV token slots.
    parent: RadixTreeNode | None = None
    children: dict = field(default_factory=dict)
    lock_count: int = 0
    timestamp: int = field(default_factory=lambda: next(_lru_clock))
    prefix_length: int = field(init=False)

    def __post_init__(self):
        # A split shortens this edge, but the full path still spells the same prefix.
        parent_length = self.parent.prefix_length if self.parent is not None else 0
        self.prefix_length = parent_length + len(self.token_ids)

    def __lt__(self, other: RadixTreeNode) -> bool:
        """Older first: the order in which eviction pops leaves from its heap."""
        return self.timestamp < other.timestamp

    def collect_kv_slots(self) -> torch.Tensor:
        """Join the edges from the root to this node in token order."""
        node = self
        slot_segments: list[torch.Tensor] = []
        while node.parent is not None:
            slot_segments.append(node.kv_slots)
            node = node.parent
        slot_segments.reverse()
        return torch.cat(slot_segments) if slot_segments else node.kv_slots


class RadixPrefixCache:
    """Share full-page prefixes and evict the least-recently-used unlocked leaves.

    Locks cover the entire path to the root, protecting KV still read by active
    requests. Background: https://lmsys.org/blog/2024-01-17-sglang/
    """

    def __init__(self, device: torch.device, page_size: int):
        """Start with an empty tree. Sizes are counted in tokens."""
        self.page_size = page_size
        self.evictable_size = 0
        self.protected_size = 0
        empty = torch.empty(0, dtype=torch.int32)  # No tokens, no KV slots.
        # The empty root is always protected.
        self.root_node = RadixTreeNode(empty, empty.to(device), lock_count=1)

    def _make_page_key(self, token_ids: torch.Tensor):
        """A child's key in its parent: the first page of token IDs on its edge."""
        return (
            token_ids[0].item()
            if self.page_size == 1
            else tuple(token_ids[: self.page_size].tolist())
        )

    def _split_edge(self, node: RadixTreeNode, length: int) -> RadixTreeNode:
        """Cut an edge after ``length`` tokens. Return the new node that holds the first part."""
        assert 0 < length < len(node.token_ids)
        prefix = RadixTreeNode(
            node.token_ids[:length],
            node.kv_slots[:length],
            node.parent,
            lock_count=node.lock_count,
            timestamp=node.timestamp,
        )
        node.parent.children[self._make_page_key(prefix.token_ids)] = prefix
        node.token_ids, node.kv_slots = node.token_ids[length:], node.kv_slots[length:]
        node.parent = prefix
        prefix.children[self._make_page_key(node.token_ids)] = node
        # Active requests still point to node. Its new parent preserves the
        # same full prefix and inherits locks; no KV storage moves during a split.
        return prefix

    def update_locks(self, node: RadixTreeNode, delta: int) -> None:
        """Add (+1) or release (-1) a request's lock along this whole path."""
        while node.parent is not None:
            previous_lock_count = node.lock_count
            node.lock_count += delta
            assert node.lock_count >= 0
            # Only 0 <-> 1 transitions change capacity. Several active requests
            # can share one path; every ancestor must remain protected.
            if previous_lock_count == 0 or node.lock_count == 0:
                locked_tokens = delta * len(node.token_ids)
                self.evictable_size -= locked_tokens
                self.protected_size += locked_tokens
            node = node.parent

    def match_prefix(self, input_ids: torch.Tensor) -> RadixTreeNode:
        """Find the longest whole-page match, splitting an edge if the match ends inside it."""
        node = self.root_node
        access_time = next(_lru_clock)
        while node.prefix_length + self.page_size <= len(input_ids):
            remaining = input_ids[node.prefix_length :]
            child = node.children.get(self._make_page_key(remaining))
            if child is None:
                break
            # The lookup key guarantees the first page matches.
            matched = _count_matching_prefix_tokens(child.token_ids, remaining)
            if matched < len(child.token_ids):
                node = self._split_edge(child, align_down(matched, self.page_size))
                node.timestamp = access_time
                break
            node = child
            node.timestamp = access_time
        return node

    def insert_prefix(
        self, input_ids: torch.Tensor, kv_slots: torch.Tensor
    ) -> tuple[int, RadixTreeNode]:
        """Return the previous match length and the node for the new whole-page prefix."""
        assert len(input_ids) == len(kv_slots), "Each cached token needs one KV location"
        end = align_down(len(input_ids), self.page_size)
        node = self.match_prefix(input_ids[:end])
        start = node.prefix_length
        if start < end:
            # Clone locations because the scheduler reuses the page-table row.
            child = RadixTreeNode(input_ids[start:end], kv_slots[start:end].clone(), node)
            node.children[self._make_page_key(child.token_ids)] = child
            self.evictable_size += end - start
            node = child
        return start, node

    def evict(self, size: int) -> torch.Tensor:
        """Drop unlocked leaves, least recently used first, until ``size`` tokens are freed.

        Return the KV token slots of every dropped node; whole nodes may exceed ``size``.
        """
        assert 0 < size <= self.evictable_size, (
            f"Cannot evict {size}, only {self.evictable_size} is evictable"
        )

        leaves = self._collect_evictable_leaves()
        heapq.heapify(leaves)
        evicted_slots: list[torch.Tensor] = []
        evicted_size = 0

        while evicted_size < size:
            assert leaves, f"Cannot evict enough cache, need {size}, only {evicted_size} evicted"
            node = heapq.heappop(leaves)
            assert node.lock_count == 0 and not node.children and node.parent is not None
            evicted_size += len(node.token_ids)
            evicted_slots.append(node.kv_slots)
            self.evictable_size -= len(node.token_ids)
            parent = node.parent
            del parent.children[self._make_page_key(node.token_ids)]
            # The empty root stays protected and never enters the eviction heap.
            if (not parent.children) and parent.lock_count == 0:
                heapq.heappush(leaves, parent)

        return torch.cat(evicted_slots)

    @property
    def total_size(self) -> int:
        """Tokens the tree holds, locked or not."""
        return self.evictable_size + self.protected_size

    def check_integrity(self) -> None:
        """Check tree links, whole pages, locks, and token accounting on CPU.

        Inspect tensor metadata only: copying all KV indices to CPU here would
        turn an idle-time diagnostic into a costly GPU synchronization.
        """
        evictable_tokens = protected_tokens = 0
        pending = [self.root_node]
        while pending:
            parent = pending.pop()
            for key, node in parent.children.items():
                # A lock covers a whole path, so no node is locked more often than its parent.
                max_locks = node.lock_count if parent is self.root_node else parent.lock_count
                if not (
                    node.parent is parent
                    and key == self._make_page_key(node.token_ids)
                    and 0 < len(node.token_ids) == len(node.kv_slots)
                    and node.prefix_length == parent.prefix_length + len(node.token_ids)
                    and len(node.token_ids) % self.page_size == 0
                    and 0 <= node.lock_count <= max_locks
                ):
                    raise RuntimeError("Radix cache has a broken link, edge, or lock count")
                if node.lock_count:
                    protected_tokens += len(node.token_ids)
                else:
                    evictable_tokens += len(node.token_ids)
                pending.append(node)
        if (evictable_tokens, protected_tokens) != (self.evictable_size, self.protected_size):
            raise RuntimeError("Radix cache token accounting does not match its tree")

    def _collect_evictable_leaves(self) -> list[RadixTreeNode]:
        """Every unlocked node without children: what eviction may drop first."""
        nodes: list[RadixTreeNode] = [self.root_node]
        leaves: list[RadixTreeNode] = []

        while nodes:
            node = nodes.pop()
            if not node.children and node.lock_count == 0:
                leaves.append(node)
            nodes.extend(node.children.values())

        return leaves


def _count_matching_prefix_tokens(cached_ids: torch.Tensor, input_ids: torch.Tensor) -> int:
    """Length of the equal prefix of two 1-D CPU token tensors."""
    comparison_length = min(len(cached_ids), len(input_ids))
    mismatches = np.flatnonzero(
        cached_ids[:comparison_length].numpy() != input_ids[:comparison_length].numpy()
    )
    return int(mismatches[0]) if len(mismatches) else comparison_length


class KVCacheManager:
    """Allocate physical pages and coordinate ownership with the prefix cache.

    Free-list entries are page-aligned *token offsets*, not page numbers.
    All capacity properties exposed to admission are measured in tokens.
    """

    def __init__(self, num_pages: int, page_size: int, page_table: torch.Tensor, cache_type: str):
        """Start with every page free and an empty prefix cache."""
        # For page_size=4, [0, 4, 8] denotes three free pages, not three tokens.
        device = page_table.device
        self.free_page_starts = (
            torch.arange(num_pages, dtype=torch.int32, device=device) * page_size
        )
        # With private recurrent state, a KV prefix alone cannot resume a request.
        self.prefix_cache = RadixPrefixCache(device, page_size) if cache_type == "radix" else None
        self.device = device
        self.num_pages = num_pages
        self.page_table = page_table
        self.page_size = page_size

    @property
    def available_tokens(self) -> int:
        """Tokens an allocation can get: free pages, plus cached prefixes that can be evicted."""
        evictable = self.prefix_cache.evictable_size if self.prefix_cache is not None else 0
        return evictable + len(self.free_page_starts) * self.page_size

    def allocate_paged(self, requests: list[Request]) -> None:
        """Give each request whole pages for its new tokens, and name their slots in its row."""
        table_rows, positions = [], []  # One entry per slot in every newly allocated page.
        for request in requests:
            start = align_ceil(request.cached_len, self.page_size)  # Pages exist up to here.
            end = align_ceil(request.scheduled_len, self.page_size)
            table_rows += [request.table_row] * (end - start)
            positions += range(start, end)
        if positions:
            slots = self._expand_pages_to_slots(
                self._allocate_pages(len(positions) // self.page_size)
            )
            table_rows = torch.tensor(table_rows, pin_memory=self.device.type == "cuda").to(
                self.device, non_blocking=True
            )
            positions = torch.tensor(positions, pin_memory=self.device.type == "cuda").to(
                self.device, non_blocking=True
            )
            # All three vectors have length N. Advanced indexing pairs their
            # entries so (table_rows[i], positions[i]) receives slots[i].
            self.page_table[table_rows, positions] = slots

    def cache_request_prefix(self, request: Request, *, finished: bool) -> None:
        """Retain reusable KV, free duplicate pages, and release an unshared tail.

        Another request may have cached the same tokens since admission.
        Keep the old prefix locked until insertion has finished splitting edges.
        """
        token_slots = self.page_table[request.table_row, : request.cached_len]
        tree = self.prefix_cache
        if tree is None:  # Private pages stay with the request until it finishes.
            if finished:
                self._release_pages(token_slots)
            return

        token_ids = torch.as_tensor(request.input_ids[: request.cached_len], dtype=torch.int32)
        old_prefix = request.cached_prefix
        existing_length, new_prefix = tree.insert_prefix(token_ids, token_slots)
        tree.update_locks(old_prefix, -1)
        duplicate_range = slice(old_prefix.prefix_length, existing_length)
        self._release_pages(token_slots[duplicate_range])
        if finished:
            self._release_pages(token_slots[new_prefix.prefix_length :])
        else:  # The request still needs its partial last page for decode.
            request.cached_prefix = new_prefix
            tree.update_locks(new_prefix, +1)
            # This request keeps decoding, so its row must stop naming the pages
            # freed above: a later allocation would overwrite KV it still reads.
            # An in-flight lookahead already holds the old slots, but it runs
            # before any new owner on the engine stream, so that copy stays valid.
            if existing_length > old_prefix.prefix_length:
                token_slots[duplicate_range] = new_prefix.collect_kv_slots()[duplicate_range]

    def check_integrity(self) -> None:
        """Check, while no request runs, that every page is free or in the prefix cache."""
        cache_pages = 0
        if self.prefix_cache is not None:
            self.prefix_cache.check_integrity()
            if self.prefix_cache.protected_size:
                raise RuntimeError("Idle KV cache still has locked prefix pages")
            cache_pages = self.prefix_cache.total_size // self.page_size
        if len(self.free_page_starts) + cache_pages != self.num_pages:
            raise RuntimeError(
                "KVCacheManager integrity check failed:"
                f" free_page_starts({len(self.free_page_starts)}) +"
                f" cache_pages({cache_pages}) != num_pages({self.num_pages})"
            )

    def _allocate_pages(self, needed_pages: int) -> torch.Tensor:
        """Take pages off the free list, first evicting cached prefixes if it is too short."""
        if needed_pages > (num_free_pages := len(self.free_page_starts)):
            assert self.prefix_cache is not None, "Out of private KV pages"
            evicted_slots = self.prefix_cache.evict(
                (needed_pages - num_free_pages) * self.page_size
            )
            self.free_page_starts = torch.cat(
                [self.free_page_starts, evicted_slots[:: self.page_size]]
            )
            assert len(self.free_page_starts) >= needed_pages, "Eviction did not free enough space."
        allocated_pages = self.free_page_starts[:needed_pages]
        self.free_page_starts = self.free_page_starts[needed_pages:]
        return allocated_pages

    def _release_pages(self, token_slots: torch.Tensor) -> None:
        """Return whole pages to the free list, given their token slots."""
        if len(token_slots) > 0:
            # Keep only each page's first slot. cat copies those IDs before the
            # scheduler can overwrite the page-table row that token_slots views.
            self.free_page_starts = torch.cat(
                [self.free_page_starts, token_slots[:: self.page_size]]
            )

    def _expand_pages_to_slots(self, page_starts: torch.Tensor) -> torch.Tensor:
        """Expand each page's first token slot into the slots of all its tokens."""
        if self.page_size == 1:
            return page_starts
        # [num_pages, 1] + [page_size] broadcasts to [num_pages, page_size].
        # At page size 2, starts [6, 2] yield [[6, 7], [2, 3]], then [6, 7, 2, 3].
        offsets = torch.arange(self.page_size, device=self.device, dtype=torch.int32)
        return (page_starts.unsqueeze(1) + offsets).flatten()
