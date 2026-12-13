"""Exercise Scheduler.step end to end on a CPU against a forward pass that checks its reads.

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
from nanosgl.engine import Engine
from nanosgl.kvcache import KVCacheManager
from nanosgl.scheduler import Scheduler
from nanosgl.utils import align_ceil

EOS_TOKEN_ID = 0


class FakeEngine(Engine):
    """Check which KV slots each request reads on the CPU."""

    def __init__(self, config, num_pages, max_seq_len):
        """Use dictionaries for KV storage and the expected token history per request."""
        self.config, self.max_context_len = config, max_seq_len
        self.page_table = torch.zeros((config.max_running_req + 1, 64), dtype=torch.int32)
        self.page_table[-1].fill_(num_pages * config.page_size)  # The padding row's dummy page.
        self.padding_request = Request(
            -1, [0], SamplingParams(max_tokens=1), config.max_running_req
        )
        self.device = torch.device("cpu")
        self.next_tokens = torch.zeros(len(self.page_table), dtype=torch.int32)
        self.stream = SimpleNamespace(
            wait_stream=lambda other: None,
            record_event=lambda: SimpleNamespace(synchronize=lambda: None),
        )
        self.graph_runner = SimpleNamespace(pad_batch=self.pad_batch, graphs={})
        self.attention = {"prefill": self, "decode": self}
        self.kv_slots = {}
        self.token_history = {}
        self.state_owners = {}

    def pad_batch(self, batch):
        """Pad decode batches to a multiple of four, as captured graphs pad them."""
        padding = -batch.size % 4 if batch.is_decode else 0
        batch.padded_requests = batch.requests + [self.padding_request] * padding

    def prepare_metadata(self, batch):
        """Copy each request's page-table row, as the attention adapters do."""
        rows = [
            self.page_table[request.table_row, : request.scheduled_len]
            for request in batch.padded_requests
        ]
        batch.attn_metadata = [row.clone() for row in rows]

    def model(self, batch, backend):
        """Write the new tokens' KV, check that each request reads its own history, and sample."""
        num_new_tokens = sum(request.num_new_tokens for request in batch.requests)
        assert batch.size <= self.config.max_running_req
        assert batch.is_decode or num_new_tokens <= self.config.max_extend_tokens
        write_slots = batch.kv_write_slots.tolist()
        assert len(batch.input_ids) == len(batch.positions) == len(write_slots)  # Padding included.
        for token, position, slot in zip(
            batch.input_ids.tolist(), batch.positions.tolist(), write_slots
        ):
            self.kv_slots[slot] = (token, position)
        sampled_ids = []
        for request, read_slots in zip(batch.requests, batch.attn_metadata):
            if self.config.cache_type == "naive":
                # A resumed GDN chunk must find exactly this request's previous state.
                if request.cached_len:
                    assert self.state_owners[request.table_row] == (request.uid, request.cached_len)
                    if batch.is_prefill and self.config.reference:
                        assert batch.size == 1
                self.state_owners[request.table_row] = request.uid, request.scheduled_len
            expected_tokens = self.token_history[request.uid][: request.scheduled_len]
            assert request.num_new_tokens >= 1
            assert [self.kv_slots[slot] for slot in read_slots.tolist()] == [
                (token, position) for position, token in enumerate(expected_tokens)
            ]
            sampled_ids.append(random.Random(hash(tuple(expected_tokens))).randrange(8))
            if not request.is_intermediate_prefill:  # A chunk's sample is not part of the sequence.
                self.token_history[request.uid].append(sampled_ids[-1])
        # The real Engine.forward_batch handles greedy sampling, row reuse and the CPU copy.
        return torch.nn.functional.one_hot(torch.tensor(sampled_ids), num_classes=8).float()


def make_scheduler(page_size, num_pages, max_running_requests, max_prefill_tokens, overlap, mode):
    """Build a CPU scheduler around a FakeEngine and a real KVCacheManager."""
    config = Config(
        "unused",
        page_size=page_size,
        max_running_req=max_running_requests,
        max_extend_tokens=max_prefill_tokens,
        overlap=overlap,
        reference=mode == "reference",
        cache_type="radix" if mode == "radix" else "naive",
    )
    object.__setattr__(config, "model_config", SimpleNamespace(vocab_size=8))
    scheduler = object.__new__(Scheduler)
    scheduler.config, scheduler.device, scheduler.stream = config, torch.device("cpu"), None
    scheduler.engine = FakeEngine(config, num_pages, max_seq_len=min(24, num_pages * page_size))
    page_table = scheduler.engine.page_table
    scheduler.cache_manager = KVCacheManager(num_pages, page_size, page_table, config.cache_type)
    scheduler.free_rows, scheduler.eos_token_ids = list(range(max_running_requests)), {EOS_TOKEN_ID}
    scheduler.pending, scheduler.running, scheduler.rejected, scheduler.aborted = [], [], [], []
    scheduler.in_flight = None
    return scheduler


def check_cache_ownership(scheduler):
    """Check each row and page has one owner and each lock has the expected holders."""
    cache = scheduler.cache_manager
    prefix_tree = cache.prefix_cache
    if prefix_tree:
        prefix_tree.check_integrity()
    requests = scheduler.pending + scheduler.running
    requests += scheduler.in_flight.requests if scheduler.in_flight else []
    active_requests = {
        id(request): request
        for request in requests
        if request.table_row >= 0 and not request.is_finished
    }.values()
    rows = scheduler.free_rows + [request.table_row for request in active_requests]
    assert sorted(rows) == list(range(scheduler.config.max_running_req))

    cached_nodes, stack = [], [prefix_tree.root_node] if prefix_tree else []
    while stack:
        children = list(stack.pop().children.values())
        cached_nodes.extend(children)
        stack.extend(children)

    page_size = cache.page_size
    page_starts = cache.free_page_starts.tolist()
    for node in cached_nodes:
        page_starts.extend(node.kv_slots[::page_size].tolist())
    lock_counts = Counter()
    for request in active_requests:  # A request owns the pages after its locked prefix.
        prefix = request.cached_prefix
        allocated_tokens = align_ceil(request.cached_len, page_size)
        row = scheduler.engine.page_table[request.table_row]
        prefix_length = prefix.prefix_length if prefix else 0
        if prefix:
            assert row[:prefix_length].tolist() == prefix.collect_kv_slots().tolist()
        page_starts.extend(row[prefix_length:allocated_tokens:page_size].tolist())
        node = prefix
        while node is not None and node.parent is not None:
            lock_counts[id(node)] += 1
            node = node.parent
    assert sorted(page_starts) == [page * page_size for page in range(cache.num_pages)]
    assert all(node.lock_count == lock_counts[id(node)] for node in cached_nodes)
    remaining_kv_tokens = sum(
        align_ceil(request.max_total_len - 1, page_size) - align_ceil(request.cached_len, page_size)
        for request in active_requests
    )
    assert remaining_kv_tokens <= cache.available_tokens  # No admitted request can run out of KV.


@pytest.mark.parametrize("mode", ["radix", "serving", "reference"])
@pytest.mark.parametrize("seed", range(40))
def test_random_traffic_delivers_each_requests_own_tokens_and_leaks_nothing(
    seed, mode, monkeypatch
):
    """Under random submits and aborts, each request gets its own tokens and finish reason.

    After every step each row and page has one owner. At the end nothing is left running.
    """
    # The fake engine has no CUDA stream to switch to or record, even where a GPU is visible.
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    rng = random.Random(seed)
    scheduler = make_scheduler(
        page_size=rng.choice([1, 4]),
        num_pages=rng.choice([6, 12, 24]),
        max_running_requests=rng.choice([1, 3, 6]),
        max_prefill_tokens=rng.choice([2, 5, 64]),
        mode=mode,
        overlap=rng.random() < 0.7,
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: scheduler.engine.stream)
    token_history = scheduler.engine.token_history
    prompts, sampling_params, delivered_tokens = {}, {}, {}
    finished_ids, aborted_ids = set(), set()
    # Without prefix reuse, a single row can take more than 300 steps to drain.
    for step in range(80 + 80 * (scheduler.engine.max_context_len + 1)):
        if step < 80 and rng.random() < 0.7:
            request_id = len(prompts)
            # Prefixes of one sequence share KV. A prompt of 30 tokens is over the limit.
            prompts[request_id] = ([1, 2, 3, 4, 5, 6, 7] * 5)[
                : rng.choice([0, 1, 3, 4, 5, 8, 9, 13, 30])
            ]
            if rng.random() < 0.2:
                prompts[request_id] = prompts[request_id][:-1] + [7]
            sampling_params[request_id] = SamplingParams(
                max_tokens=rng.choice([1, 2, 5, 40]), ignore_eos=request_id % 2 == 0
            )
            token_history[request_id], delivered_tokens[request_id] = list(prompts[request_id]), []
            scheduler.submit(request_id, prompts[request_id], sampling_params[request_id])
        if step < 80 and prompts and rng.random() < 0.2:
            request_id = rng.randrange(len(prompts))
            aborted_ids.add(request_id)
            scheduler.abort(request_id)
        for output in scheduler.step():
            request_id = output.uid
            prompt_length = len(prompts[request_id])
            remaining_context = scheduler.engine.max_context_len - prompt_length
            assert request_id not in finished_ids
            if output.error:
                assert not prompts[request_id] or remaining_context < 1
                finished_ids.add(request_id)
                continue
            assert request_id not in aborted_ids
            delivered_tokens[request_id].append(output.token_id)
            output_length = len(delivered_tokens[request_id])
            assert (
                delivered_tokens[request_id]
                == token_history[request_id][prompt_length : prompt_length + output_length]
            )
            expected_reason = None
            if output.token_id == EOS_TOKEN_ID and not sampling_params[request_id].ignore_eos:
                expected_reason = "stop"
            elif output_length >= min(sampling_params[request_id].max_tokens, remaining_context):
                expected_reason = "length"
            assert output.finish_reason == expected_reason
            if expected_reason:
                finished_ids.add(request_id)
                if rng.random() < 0.5:  # A client may leave just as its last token arrives.
                    scheduler.abort(request_id)
        check_cache_ownership(scheduler)
        if scheduler.idle:  # As the serving loop does: nothing may be left with a request.
            scheduler.cache_manager.check_integrity()
            if step >= 80:
                break
    assert scheduler.idle and finished_ids | aborted_ids == set(prompts)
