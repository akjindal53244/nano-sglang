"""Scheduler.step from end to end on a CPU, against a forward that checks what it reads.

The fake forward runs when it is submitted, the order one GPU stream guarantees. It writes
(token, position) into each new KV slot, reads every request's whole prefix back through
the batch's own copy of its page-table row, and samples from that history. A page freed
too early, a row shared by two requests, a wrong position, or a stale next_tokens entry
makes some request read a history that is not its own.
"""

import contextlib
import random
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from nanosgl.config import Config
from nanosgl.core import Request, SamplingParams
from nanosgl.engine import ForwardOutput
from nanosgl.kvcache import KVCacheManager
from nanosgl.scheduler import Scheduler
from nanosgl.utils import align_ceil

EOS = 0


class FakeEngine:
    """A CPU engine whose forward checks the KV each request reads; see the module docstring."""

    def __init__(self, config, num_pages, max_seq_len):
        """A page table with its padding row. Dictionaries stand in for KV storage and the model."""
        self.config, self.max_seq_len = config, max_seq_len
        self.page_table = torch.zeros((config.max_running_req + 1, 64), dtype=torch.int32)
        self.page_table[-1].fill_(num_pages * config.page_size)  # The padding row's dummy page.
        self.dummy_req = Request(-1, [0], SamplingParams(max_tokens=1), config.max_running_req)
        self.stream = SimpleNamespace(wait_stream=lambda other: None)
        self.graph_runner = SimpleNamespace(pad_batch=self.pad_batch)
        self.attn_backend = SimpleNamespace(prepare_metadata=self.prepare_metadata)
        self.kv, self.history = {}, {}  # slot -> (token, position); uid -> every token so far

    def pad_batch(self, batch):
        """Pad decode batches to a multiple of four, as captured graphs pad them."""
        padding = -batch.size % 4 if batch.is_decode else 0
        batch.padded_reqs = batch.reqs + [self.dummy_req] * padding

    def prepare_metadata(self, batch):
        """Copy each request's page-table row, as the attention adapters do."""
        rows = [self.page_table[r.table_idx, : r.scheduled_len] for r in batch.padded_reqs]
        batch.attn_metadata = [row.clone() for row in rows]

    def forward_batch(self, batch, args):
        """Write the new tokens' KV, check that each request reads its own history, and sample."""
        new_tokens = sum(r.num_new_tokens for r in batch.reqs)
        assert batch.size <= self.config.max_running_req
        assert batch.is_decode or new_tokens <= self.config.max_extend_tokens
        slots = batch.out_loc.tolist()
        assert len(batch.input_ids) == len(batch.positions) == len(slots)  # Padding included.
        for token, position, slot in zip(batch.input_ids.tolist(), batch.positions.tolist(), slots):
            self.kv[slot] = (token, position)
        sampled = []
        for request, slots in zip(batch.reqs, batch.attn_metadata):
            history = self.history[request.uid][: request.scheduled_len]
            assert request.num_new_tokens >= 1
            assert [self.kv[s] for s in slots.tolist()] == [(t, p) for p, t in enumerate(history)]
            sampled.append(random.Random(hash(tuple(history))).randrange(8))
            if not request.is_prefill_chunk:  # A chunk's sample is not part of the sequence.
                self.history[request.uid].append(sampled[-1])
            request.advance_after_forward()
        tokens = torch.tensor(sampled, dtype=torch.int32)
        return ForwardOutput(tokens, tokens.clone(), SimpleNamespace(synchronize=lambda: None))


def make_scheduler(page_size, num_pages, rows, budget, overlap):
    """A Scheduler built without a GPU, around a FakeEngine and a real KVCacheManager."""
    config = Config(
        "unused",
        page_size=page_size,
        max_running_req=rows,
        max_extend_tokens=budget,
        overlap=overlap,
    )
    object.__setattr__(config, "model_config", SimpleNamespace(vocab_size=8))
    scheduler = object.__new__(Scheduler)
    scheduler.config, scheduler.device, scheduler.stream = config, torch.device("cpu"), None
    scheduler.engine = FakeEngine(config, num_pages, max_seq_len=min(24, num_pages * page_size))
    table = scheduler.engine.page_table
    scheduler.cache_manager = KVCacheManager(num_pages, page_size, table, "radix")
    scheduler.next_tokens = torch.zeros(len(table), dtype=torch.int32)
    scheduler.free_rows, scheduler.eos_token_ids = list(range(rows)), {EOS}
    scheduler.pending, scheduler.running, scheduler.rejected, scheduler.aborted = [], [], [], []
    scheduler.in_flight = None
    return scheduler


def check_owners(scheduler):
    """Every row and every page has exactly one owner, and every lock has its holders."""
    manager, tree = scheduler.cache_manager, scheduler.cache_manager.prefix_cache
    tree.check_integrity()
    known = scheduler.pending + scheduler.running
    known += scheduler.in_flight[0].reqs if scheduler.in_flight else []
    live = {id(r): r for r in known if r.table_idx >= 0 and not r.is_finished}.values()
    rows = scheduler.free_rows + [r.table_idx for r in live]
    assert sorted(rows) == list(range(scheduler.config.max_running_req))
    nodes, stack = [], [tree.root_node]
    while stack:
        children = list(stack.pop().children.values())
        nodes, stack = nodes + children, stack + children
    size = manager.page_size
    pages = manager.free_pages.tolist() + [p for n in nodes for p in n.value[::size].tolist()]
    holders = Counter()
    for request in live:  # A request owns the pages after its locked prefix.
        handle, top = request.cache_handle, align_ceil(request.cached_len, size)
        row = scheduler.engine.page_table[request.table_idx]
        assert row[: handle.cached_len].tolist() == handle.get_matched_indices().tolist()
        pages += row[handle.cached_len : top : size].tolist()
        node = handle.node
        while node.parent is not None:
            holders[id(node)], node = holders[id(node)] + 1, node.parent
    assert sorted(pages) == [page * size for page in range(manager.num_pages)]
    assert all(node.ref_count == holders[id(node)] for node in nodes)
    needed = sum(
        align_ceil(r.max_total_len - 1, size) - align_ceil(r.cached_len, size) for r in live
    )
    assert needed <= manager.available_tokens  # No admitted request can run out of KV.


@pytest.mark.parametrize("seed", range(40))
def test_random_traffic_delivers_each_requests_own_tokens_and_leaks_nothing(seed, monkeypatch):
    """Under random submits and aborts, each request gets its own tokens and finish reason.

    After every step each row and page has one owner. At the end nothing is left running.
    """
    # The fake engine has no CUDA stream to switch to or record, even where a GPU is visible.
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
    rng = random.Random(seed)
    scheduler = make_scheduler(
        page_size=rng.choice([1, 4]),
        num_pages=rng.choice([6, 12, 24]),
        rows=rng.choice([1, 3, 6]),
        budget=rng.choice([2, 5, 64]),
        overlap=rng.random() < 0.7,
    )
    history = scheduler.engine.history
    prompts, params, delivered, ended, aborted = {}, {}, {}, set(), set()
    for tick in range(300):
        if tick < 80 and rng.random() < 0.7:
            uid = len(prompts)
            # Prefixes of one sequence share KV; a prompt of 30 tokens is over the limit.
            prompts[uid] = ([1, 2, 3, 4, 5, 6, 7] * 5)[: rng.choice([0, 1, 3, 4, 5, 8, 9, 13, 30])]
            if rng.random() < 0.2:
                prompts[uid] = prompts[uid][:-1] + [7]
            params[uid] = SamplingParams(
                max_tokens=rng.choice([1, 2, 5, 40]), ignore_eos=uid % 2 == 0
            )
            history[uid], delivered[uid] = list(prompts[uid]), []
            scheduler.submit(uid, prompts[uid], params[uid])
        if tick < 80 and prompts and rng.random() < 0.2:
            aborted.add(uid := rng.randrange(len(prompts)))
            scheduler.abort(uid)
        for output in scheduler.step():
            uid, room = output.uid, scheduler.engine.max_seq_len - len(prompts[output.uid])
            assert uid not in ended
            if output.error:
                assert not prompts[uid] or room < 1
                ended.add(uid)
                continue
            assert uid not in aborted
            delivered[uid].append(output.token_id)
            start, count = len(prompts[uid]), len(delivered[uid])
            assert delivered[uid] == history[uid][start : start + count]
            reason = None
            if output.token_id == EOS and not params[uid].ignore_eos:
                reason = "stop"
            elif count >= min(params[uid].max_tokens, room):
                reason = "length"
            assert output.finish_reason == reason
            if reason:
                ended.add(uid)
                if rng.random() < 0.5:  # A client may leave just as its last token arrives.
                    scheduler.abort(uid)
        check_owners(scheduler)
        if scheduler.idle:  # As the serving loop does: nothing may be left with a request.
            scheduler.cache_manager.check_integrity()
    assert scheduler.idle and ended | aborted == set(prompts)
