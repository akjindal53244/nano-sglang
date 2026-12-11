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
def _store_kv_kernel(k, v, k_cache, v_cache, out_loc, k_stride, v_stride, D, BLOCK: tl.constexpr):
    """One program per new token: copy its D = heads * head_dim features to its slot."""
    token = tl.program_id(0)
    slot = tl.load(out_loc + token).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < D
    tl.store(k_cache + slot * D + offsets, tl.load(k + token * k_stride + offsets, mask=mask), mask)
    tl.store(v_cache + slot * D + offsets, tl.load(v + token * v_stride + offsets, mask=mask), mask)


def store_kv(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out_loc: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> None:
    """k_cache/v_cache: [slots, D]. k/v: [T, D] rows, possibly strided slices of fused QKV."""
    assert k.stride(-1) == v.stride(-1) == 1 and k_cache.is_contiguous() and v_cache.is_contiguous()
    D = k_cache.shape[1]
    grid = (len(out_loc),)
    _store_kv_kernel[grid](
        k,
        v,
        k_cache,
        v_cache,
        out_loc,
        k.stride(0),
        v.stride(0),
        D,
        BLOCK=triton.next_power_of_2(D),
    )


class MHAKVCache:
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
        layers, page_size, heads, head_dim = self.layout
        # One big allocation. self.k[layer] is [page, token, local head, head_dim].
        buffer = torch.empty(
            (2, layers, num_pages, page_size, heads, head_dim), device=self.device, dtype=self.dtype
        )
        self.k, self.v = buffer.unbind(0)

    def store_kv(self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int):
        """Write one layer's new K and V rows [T, heads * head_dim] to the slots in out_loc."""
        # Flatten [page, token, head, dim] to [slot, head * dim]: out_loc holds
        # physical token slots even when attention kernels address whole pages.
        store_kv(
            self.k[layer_id].flatten(0, 1).flatten(1),
            self.v[layer_id].flatten(0, 1).flatten(1),
            out_loc,
            k,
            v,
        )


# A logical clock orders LRU eviction. Wall time could tie differently per process,
# and every TP rank must evict the same nodes to keep identical batches.
_lru_clock = count()


@dataclass(eq=False)
class RadixTreeNode:
    """One edge of the prefix tree: a run of tokens and the KV slots that hold them.

    The edges from the root to a node spell one cached prefix. ``ref_count`` counts
    the requests whose locked prefix passes through here, and ``timestamp`` orders
    eviction. Nodes compare by identity for equality, and by age for the heap.
    """

    key: torch.Tensor  # CPU token IDs on this compressed edge.
    value: torch.Tensor  # Corresponding physical KV token slots.
    parent: RadixTreeNode | None = None
    children: dict = field(default_factory=dict)
    ref_count: int = 0
    timestamp: int = field(default_factory=lambda: next(_lru_clock))

    @property
    def length(self) -> int:
        """Tokens on this edge."""
        return len(self.key)

    def __lt__(self, other: RadixTreeNode) -> bool:
        """Older first: the order in which eviction pops leaves from its heap."""
        return self.timestamp < other.timestamp


@dataclass(frozen=True)
class CacheHandle:
    """A matched prefix: its length in tokens, and the tree node where it ends."""

    cached_len: int
    node: RadixTreeNode

    def get_matched_indices(self) -> torch.Tensor:
        """The prefix's KV token slots [cached_len], in token order."""
        node = self.node
        value_list: list[torch.Tensor] = []
        while node.parent is not None:
            value_list.append(node.value)
            node = node.parent
        value_list.reverse()
        return torch.cat(value_list) if value_list else node.value


class RadixPrefixCache:
    """Share full-page prefixes and evict the least-recently-used unlocked leaves.

    With enabled=False, every match is empty and KV is freed when a request ends.

    Locks cover the entire path to the root, protecting KV still read by active
    requests. Background: https://lmsys.org/blog/2024-01-17-sglang/
    """

    def __init__(self, device: torch.device, page_size: int, enabled: bool = True):
        """Start with an empty tree. Sizes are counted in tokens."""
        self.enabled = enabled
        self.page_size = page_size
        self.evictable_size = 0
        self.protected_size = 0
        empty = torch.empty(0, dtype=torch.int32)  # No tokens, no KV slots.
        # The empty root is always protected.
        self.root_node = RadixTreeNode(empty, empty.to(device), ref_count=1)

    def _page_key(self, ids: torch.Tensor):
        """A child's key in its parent: the first page of token IDs on its edge."""
        return ids[0].item() if self.page_size == 1 else tuple(ids[: self.page_size].tolist())

    def _split_edge(self, node: RadixTreeNode, length: int) -> RadixTreeNode:
        """Cut an edge after ``length`` tokens. Return the new node that holds the first part."""
        assert 0 < length < node.length
        prefix = RadixTreeNode(
            node.key[:length],
            node.value[:length],
            node.parent,
            ref_count=node.ref_count,
            timestamp=node.timestamp,
        )
        node.parent.children[self._page_key(prefix.key)] = prefix
        node.key, node.value = node.key[length:], node.value[length:]
        node.parent = prefix
        prefix.children[self._page_key(node.key)] = node
        # Existing handles still point to node. Its new parent preserves the
        # same full prefix and inherits locks; no KV storage moves during a split.
        return prefix

    def lock_handle(self, handle: CacheHandle, unlock: bool = False) -> None:
        """Add or remove one request's hold on every node of the handle's prefix."""
        node, delta = handle.node, -1 if unlock else 1
        while node.parent is not None:
            old_count = node.ref_count
            node.ref_count += delta
            assert node.ref_count >= 0
            # Only 0 <-> 1 transitions change capacity. Several active requests
            # can share one path; every ancestor must remain protected.
            if old_count == 0:
                self.evictable_size -= node.length
                self.protected_size += node.length
            elif node.ref_count == 0:
                self.evictable_size += node.length
                self.protected_size -= node.length
            node = node.parent

    def match_prefix(self, input_ids: torch.Tensor) -> CacheHandle:
        """The longest cached prefix of input_ids, in whole pages.

        Eviction may still take the match until the handle is locked. Matching part
        of an edge splits it.
        """
        if not self.enabled:
            return CacheHandle(0, self.root_node)
        node, prefix_len = self._tree_walk(input_ids)
        return CacheHandle(prefix_len, node)

    def insert_prefix(
        self, input_ids: torch.Tensor, indices: torch.Tensor
    ) -> tuple[int, CacheHandle]:
        """Add the whole pages of a computed sequence; ``indices`` are its KV token slots.

        Return (tokens the tree already held, a handle to the inserted prefix).
        """
        if not self.enabled:
            return 0, CacheHandle(0, self.root_node)
        assert len(input_ids) == len(indices), "Each cached token needs one KV location"
        insert_len = align_down(len(input_ids), self.page_size)
        input_ids, indices = input_ids[:insert_len], indices[:insert_len]
        node, prefix_len = self._tree_walk(input_ids)
        if prefix_len != insert_len:
            # Clone locations: the request's mutable page-table row will be reused.
            new_node = RadixTreeNode(input_ids[prefix_len:], indices[prefix_len:].clone(), node)
            node.children[self._page_key(new_node.key)] = new_node
            self.evictable_size += new_node.length
            node = new_node
        return prefix_len, CacheHandle(insert_len, node)

    def evict(self, size: int) -> torch.Tensor:
        """Drop unlocked leaves, least recently used first, until ``size`` tokens are freed.

        Return the KV token slots of every dropped node; whole nodes may exceed ``size``.
        """
        assert 0 < size <= self.evictable_size, (
            f"Cannot evict {size}, only {self.evictable_size} is evictable"
        )

        leaves = self._collect_evictable_leaves()
        heapq.heapify(leaves)
        evicted_indices: list[torch.Tensor] = []
        evicted_size = 0

        while evicted_size < size:
            assert leaves, f"Cannot evict enough cache, need {size}, only {evicted_size} evicted"
            node = heapq.heappop(leaves)
            assert node.ref_count == 0 and not node.children and node.parent is not None
            evicted_size += node.length
            evicted_indices.append(node.value)
            self.evictable_size -= node.length
            parent = node.parent
            del parent.children[self._page_key(node.key)]
            # The empty root stays protected and never enters the eviction heap.
            if (not parent.children) and parent.ref_count == 0:
                heapq.heappush(leaves, parent)

        return torch.cat(evicted_indices)

    @property
    def total_size(self) -> int:
        """Tokens the tree holds, locked or not."""
        return self.evictable_size + self.protected_size

    def check_integrity(self) -> None:
        """Check tree links, whole pages, locks, and token accounting on CPU.

        Inspect tensor metadata only: copying all KV indices to CPU here would
        turn an idle-time diagnostic into a costly GPU synchronization.
        """
        evictable = protected = 0
        pending = [self.root_node]
        while pending:
            parent = pending.pop()
            for key, node in parent.children.items():
                # A lock covers a whole path, so no node is locked more often than its parent.
                max_locks = node.ref_count if parent is self.root_node else parent.ref_count
                if not (
                    node.parent is parent
                    and key == self._page_key(node.key)
                    and 0 < len(node.key) == len(node.value)
                    and node.length % self.page_size == 0
                    and 0 <= node.ref_count <= max_locks
                ):
                    raise RuntimeError("Radix cache has a broken link, edge, or lock count")
                if node.ref_count:
                    protected += node.length
                else:
                    evictable += node.length
                pending.append(node)
        if (evictable, protected) != (self.evictable_size, self.protected_size):
            raise RuntimeError("Radix cache token accounting does not match its tree")

    def _collect_evictable_leaves(self) -> list[RadixTreeNode]:
        """Every unlocked node without children: what eviction may drop first."""
        nodes: list[RadixTreeNode] = [self.root_node]
        leaves: list[RadixTreeNode] = []

        while nodes:
            node = nodes.pop()
            if not node.children and node.ref_count == 0:
                leaves.append(node)
            nodes.extend(node.children.values())

        return leaves

    def _tree_walk(self, input_ids: torch.Tensor) -> tuple[RadixTreeNode, int]:
        """Follow input_ids down the tree; return (deepest matched node, tokens matched).

        A match that ends inside an edge splits it. Each node on the way counts as used.
        """
        prefix_len = 0
        input_len = len(input_ids)
        node = self.root_node
        tic = next(_lru_clock)

        while prefix_len < input_len:
            child_node = node.children.get(self._page_key(input_ids[prefix_len:]))
            if child_node is None:
                return node, prefix_len
            node = child_node  # walk to child node

            # The child key guarantees at least the first page matches.
            match_len = _common_prefix_len(node.key, input_ids[prefix_len:])
            match_len = align_down(match_len, self.page_size)
            prefix_len += match_len

            # need to split the node if not fully matched
            if match_len != node.length:
                node = self._split_edge(node, match_len)
                node.timestamp = tic
                return node, prefix_len

            # update timestamp for accessed node
            node.timestamp = tic

        return node, prefix_len


def _common_prefix_len(a: torch.Tensor, b: torch.Tensor) -> int:
    """Length of the equal prefix of two 1-D CPU token tensors."""
    n = min(len(a), len(b))
    differ = np.flatnonzero(a[:n].numpy() != b[:n].numpy())
    return int(differ[0]) if len(differ) else n


class KVCacheManager:
    """Allocate physical pages and coordinate ownership with the prefix cache.

    Free-list entries are page-aligned *token offsets*, not page numbers.
    All capacity properties exposed to admission are measured in tokens.
    """

    def __init__(self, num_pages: int, page_size: int, page_table: torch.Tensor, cache_type: str):
        """Start with every page free and an empty prefix cache."""
        # For page_size=4, [0, 4, 8] denotes three free pages, not three tokens.
        device = page_table.device
        self.free_pages = torch.arange(num_pages, dtype=torch.int32, device=device) * page_size
        self.prefix_cache = RadixPrefixCache(
            device=device, page_size=page_size, enabled=cache_type == "radix"
        )
        self.device = device
        self.num_pages = num_pages
        self.page_table = page_table
        self.page_size = page_size

    @property
    def available_tokens(self) -> int:
        """Tokens an allocation can get: free pages, plus cached prefixes that can be evicted."""
        return self.prefix_cache.evictable_size + len(self.free_pages) * self.page_size

    def lock(self, handle: CacheHandle) -> None:
        """Protect a handle's prefix from eviction while a request reads it."""
        self.prefix_cache.lock_handle(handle, unlock=False)

    def unlock(self, handle: CacheHandle) -> None:
        """Release one request's hold on a handle's prefix."""
        self.prefix_cache.lock_handle(handle, unlock=True)

    def allocate_paged(self, reqs: list[Request]) -> None:
        """Give each request whole pages for its new tokens, and name their slots in its row."""
        rows, positions = [], []  # One entry per token slot of every page that is missing.
        for req in reqs:
            start = align_ceil(req.cached_len, self.page_size)  # Pages exist up to here.
            end = align_ceil(req.scheduled_len, self.page_size)
            rows += [req.table_idx] * (end - start)
            positions += range(start, end)
        if positions:
            slots = self._page_to_token(self._allocate(len(positions) // self.page_size))
            rows = torch.tensor(rows, pin_memory=True).to(self.device, non_blocking=True)
            positions = torch.tensor(positions, pin_memory=True).to(self.device, non_blocking=True)
            self.page_table[rows, positions] = slots

    def cache_req(self, req: Request, *, finished: bool) -> None:
        """Retain reusable KV, free duplicate pages, and release an unshared tail.

        The old handle protects prefixes shared at admission. Another request
        may have inserted additional matching tokens since then; free our
        duplicate allocation for that interval. Only full pages enter the tree.
        """
        insert_ids = torch.as_tensor(req.input_ids[: req.cached_len], dtype=torch.int32)
        page_indices = self.page_table[req.table_idx, : req.cached_len]
        old_handle = req.cache_handle
        existing_len, new_handle = self.prefix_cache.insert_prefix(insert_ids, page_indices)
        # Keep the old prefix protected through insertion and tree splitting.
        self.unlock(old_handle)
        duplicate = slice(old_handle.cached_len, existing_len)
        self._free(page_indices[duplicate])
        if finished:  # this tail part should be freed
            self._free(page_indices[new_handle.cached_len :])
        else:  # keep the tail part, update the handle
            req.cache_handle = new_handle
            self.lock(new_handle)
            # This request keeps decoding, so its row must stop naming the pages
            # freed above: a later allocation would overwrite KV it still reads.
            # An in-flight lookahead already holds the old slots, but it runs
            # before any new owner on the engine stream, so that copy stays valid.
            if existing_len > old_handle.cached_len:
                page_indices[duplicate] = new_handle.get_matched_indices()[duplicate]

    def check_integrity(self) -> None:
        """Check, while no request runs, that every page is free or in the prefix cache."""
        self.prefix_cache.check_integrity()
        cache_pages = self.prefix_cache.total_size // self.page_size
        if len(self.free_pages) + cache_pages != self.num_pages:
            raise RuntimeError(
                "KVCacheManager integrity check failed:"
                f" free_pages({len(self.free_pages)}) +"
                f" cache_pages({cache_pages}) != num_pages({self.num_pages})"
            )

    def _allocate(self, needed_pages: int) -> torch.Tensor:
        """Take pages off the free list, first evicting cached prefixes if it is too short."""
        if needed_pages > (free_pages := len(self.free_pages)):
            evicted = self.prefix_cache.evict((needed_pages - free_pages) * self.page_size)
            self.free_pages = torch.cat([self.free_pages, evicted[:: self.page_size]])
            assert len(self.free_pages) >= needed_pages, "Eviction did not free enough space."
        allocated = self.free_pages[:needed_pages]
        self.free_pages = self.free_pages[needed_pages:]
        return allocated

    def _free(self, indices: torch.Tensor) -> None:
        """Return whole pages to the free list, given their token slots."""
        if len(indices) > 0:
            # cat copies: indices may view a page-table row that changes after this call.
            self.free_pages = torch.cat([self.free_pages, indices[:: self.page_size]])

    def _page_to_token(self, pages: torch.Tensor) -> torch.Tensor:
        """Expand each page's first token slot into the slots of all its tokens."""
        if self.page_size == 1:
            return pages
        # [X * page_size] -> [X * page_size, ..., X * page_size + page_size - 1]
        offsets = torch.arange(self.page_size, device=self.device, dtype=torch.int32)
        return (pages.unsqueeze(1) + offsets).flatten()
