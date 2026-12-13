"""Scheduling on a CPU: admission, chunked prefill, token budgets, and aborts.

A real page table and KV allocator keep rows, locks, and frees observable. Only the
GPU forward is replaced: simulate_forward() below does what it does to a request's state.
"""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from nanosgl.config import Config
from nanosgl.core import Batch, Output, Request, SamplingParams
from nanosgl.engine import GraphRunner
from nanosgl.kvcache import KVCacheManager
from nanosgl.llm import LLM
from nanosgl.media import MediaPrompt
from nanosgl.scheduler import Scheduler
from nanosgl.utils import load_eos_token_ids

EOS = 99


@pytest.fixture
def scheduler():
    """Eight request rows over four pages of four tokens, and a 16-token context."""
    scheduler = object.__new__(Scheduler)
    scheduler.config = Config(
        "unused", page_size=4, max_running_req=8, max_extend_tokens=16, offline_batching=True
    )
    object.__setattr__(scheduler.config, "model_config", SimpleNamespace(vocab_size=100))
    table = torch.zeros((9, 32), dtype=torch.int32)  # The last row feeds graph padding.
    scheduler.device = torch.device("cpu")
    runner = object.__new__(GraphRunner)
    runner.graphs = {}
    runner.padding_request = Request(-1, [0], SamplingParams(max_tokens=1), table_row=8)
    table[8].fill_(16)  # Slot 16 is one past the four real pages of four tokens.
    scheduler.engine = SimpleNamespace(
        config=scheduler.config,
        page_table=table,
        max_context_len=16,
        max_visual_tokens=16,
        stream=None,
        graph_runner=runner,
        attention={"prefill": Mock(), "decode": Mock()},
    )
    scheduler.cache_manager = KVCacheManager(4, 4, table, "radix")
    scheduler.free_rows = list(range(8))
    scheduler.pending, scheduler.running, scheduler.rejected, scheduler.aborted = [], [], [], []
    scheduler.in_flight = scheduler.stream = None  # No stream: these tests run on a CPU.
    scheduler.eos_token_ids = {EOS}
    return scheduler


def admit_request(scheduler, prompt=(1, 2, 3), **params):
    """Submit one prompt as request 0, and return it admitted into a prefill batch."""
    scheduler.submit(0, list(prompt), SamplingParams(**params))
    (request,) = scheduler._build_prefill_batch().requests
    return request


def simulate_forward(scheduler, request):
    """One forward pass, as far as the request can tell: KV is allocated and lengths advance."""
    scheduler.cache_manager.allocate_paged([request])
    request.advance_after_forward()


def make_forward_result(request, token, phase):
    """A single emitted token waiting for the scheduler to consume it."""
    batch = Batch([request], phase)
    batch.emits_token = [True]
    batch.next_tokens_cpu = torch.tensor([token])
    batch.copy_done_event = Mock()
    return batch


def deliver_token(scheduler, request, token, phase="decode"):
    """The sampled token reaches the CPU."""
    return scheduler._finish_batch(make_forward_result(request, token, phase))


def assert_everything_is_released(scheduler):
    """Nothing is left to do, all eight rows are free, and all sixteen KV tokens are available."""
    assert scheduler.idle and len(set(scheduler.free_rows)) == 8
    scheduler.cache_manager.check_integrity()
    assert scheduler.cache_manager.available_tokens == 16


def test_admission_reserves_whole_pages_for_short_requests(scheduler):
    """A one-token request still takes a whole page: four pages admit four requests, not seven."""
    for uid in range(7):
        scheduler.submit(uid, [uid], SamplingParams(max_tokens=1))
    batch = scheduler._build_prefill_batch()
    assert len(batch.requests) == 4  # Four physical pages, not sixteen one-token slots.
    assert len(scheduler.pending) == 3
    scheduler.cache_manager.allocate_paged(batch.requests)
    assert scheduler.cache_manager.free_page_starts.numel() == 0
    for request in batch.requests:
        request.advance_after_forward()
        scheduler._retire_request(request)
    scheduler.cache_manager.check_integrity()


def test_prepared_batch_owns_its_flattened_inputs_kv_slots_and_sampling_tensors(scheduler):
    """Two ragged prompts become flat [T] inputs, positions, and KV slots, plus sampling tensors."""
    scheduler.submit(0, [5, 6, 7], SamplingParams(temperature=0.5, max_tokens=1))
    scheduler.submit(1, [8, 9], SamplingParams(max_tokens=1))
    batch = scheduler._build_prefill_batch()
    scheduler._prepare_batch(batch)
    assert batch.input_ids.tolist() == [5, 6, 7, 8, 9]  # Ragged prompts, flattened: T = 5.
    assert batch.positions.tolist() == [0, 1, 2, 0, 1]
    assert batch.last_token_indices.tolist() == [2, 4]  # One logit row per request.
    assert batch.kv_write_slots.tolist() == [
        0,
        1,
        2,
        4,
        5,
    ]  # Each request writes KV to its own page.
    assert batch.table_rows.tolist() == [request.table_row for request in batch.requests]
    # An overlapped forward samples after step() returns, so the batch keeps these alive.
    assert batch.sampling_args.temperatures.tolist() == [0.5, 1.0]
    assert batch.sampling_args.greedy_mask.tolist() == [False, True]


def test_mixed_batch_keeps_logical_and_rotary_positions_separate(scheduler):
    """A visual prefix shortens only its own rotary coordinates on the next step."""
    visual_positions = torch.tensor([[0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 0, 1]])
    media = SimpleNamespace(rotary_positions=visual_positions, rope_delta=-2)
    visual = Request(0, [5] * 4, SamplingParams(), table_row=0, media=media)
    text = Request(1, [8, 9], SamplingParams(), table_row=1)
    batch = Batch([visual, text], "prefill")
    scheduler._prepare_batch(batch)
    assert batch.positions.tolist() == [0, 1, 2, 3, 0, 1]
    assert torch.equal(batch.rotary_positions[:, :4], visual_positions)
    assert batch.rotary_positions[:, 4:].tolist() == [[0, 1]] * 3
    visual.advance_after_forward()
    text.advance_after_forward()
    decode = Batch([text, visual], "decode")
    scheduler._prepare_batch(decode)
    assert decode.positions.tolist() == [2, 4]
    assert decode.rotary_positions.tolist() == [2, 2]


def test_graph_padding_rows_write_only_to_the_dummy_page(scheduler):
    """A decode graph pads its batch with dummy requests, whose KV writes must miss live rows.

    They land on the page no request owns. In a live request's row they would overwrite its KV.
    """
    table = scheduler.engine.page_table
    runner = scheduler.engine.graph_runner
    runner.graphs = {1: Mock(), 4: Mock()}
    scheduler.submit(0, [1, 2, 3], SamplingParams(max_tokens=4))
    scheduler.submit(1, [4, 5], SamplingParams(max_tokens=4))
    first, second = scheduler._build_prefill_batch().requests
    simulate_forward(scheduler, first)
    simulate_forward(scheduler, second)

    batch = Batch([first, second], "decode")
    scheduler._prepare_batch(batch)
    assert batch.table_rows.tolist() == [first.table_row, second.table_row, 8, 8]
    assert batch.positions.tolist() == [3, 2, 0, 0]  # Each request's next position.
    live_slots = [int(table[first.table_row, 3]), int(table[second.table_row, 2])]
    assert batch.kv_write_slots.tolist() == [*live_slots, 16, 16]


def test_chunked_prefill_splits_the_prompt_and_keeps_one_row(scheduler):
    """A 7-token prompt under a 3-token budget runs as chunks of 3, 3 and 1, in one table row."""
    object.__setattr__(scheduler.config, "max_extend_tokens", 3)
    scheduler.submit(0, list(range(7)), SamplingParams(max_tokens=2))
    rows = set()
    for length, intermediate in [(3, True), (3, True), (1, False)]:
        (request,) = scheduler._build_prefill_batch().requests
        assert request.num_new_tokens == length
        assert request.is_intermediate_prefill == intermediate
        rows.add(request.table_row)
        simulate_forward(scheduler, request)
    assert len(rows) == 1
    assert not scheduler.pending
    scheduler._retire_request(request)
    assert_everything_is_released(scheduler)


def test_hybrid_prefill_keeps_chunk_boundaries_independent_of_neighbours(scheduler):
    """Two short prompts share a batch. A long one keeps its own 5 + 1 split."""
    object.__setattr__(scheduler.config, "reference", True)
    object.__setattr__(scheduler.config, "max_extend_tokens", 5)
    for uid, length in enumerate([2, 1, 6, 2]):
        scheduler.submit(uid, [uid] * length, SamplingParams(max_tokens=1))
    for widths, padding in [([2, 1], 0), ([5], 0), ([1], 4), ([2], 0)]:
        batch = scheduler._build_prefill_batch()
        assert [request.num_new_tokens for request in batch.requests] == widths
        assert batch.prefill_padding == padding
        for request in batch.requests:
            simulate_forward(scheduler, request)
            if not request.is_intermediate_prefill:
                scheduler._retire_request(request)
    assert_everything_is_released(scheduler)


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize(("max_tokens", "abort_after_eos"), [(3, False), (5, False), (5, True)])
def test_offline_batch_keeps_rows_through_chunking_and_early_eos(
    scheduler, monkeypatch, overlap, max_tokens, abort_after_eos
):
    """Two 67-token prompts keep both rows, even after one has stopped emitting tokens."""
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    object.__setattr__(scheduler.config, "reference", True)
    object.__setattr__(scheduler.config, "overlap", overlap)
    object.__setattr__(scheduler.config, "max_extend_tokens", 130)
    # 65 tokens per request round down to 64 for FLA. Each row needs at most
    # 67 + 5 - 1 = 71 KV slots, rounded up to 18 pages of four.
    table = torch.zeros((9, 144), dtype=torch.int32)
    scheduler.engine.page_table = table
    scheduler.engine.max_context_len = 144
    scheduler.engine.stream = Mock()
    scheduler.cache_manager = KVCacheManager(36, 4, table, "naive")
    for uid in range(2):
        scheduler.submit(uid, [uid + 1] * 67, SamplingParams(max_tokens=max_tokens))
    scheduler.plan_offline_batch()
    requests = list(scheduler.pending)
    row_orders = set()
    forwards = []
    last_token = EOS if max_tokens == 5 else 12
    # The intermediate chunk's EOS and any speculative lookahead must be ignored.
    predictions = iter([[EOS, EOS], [EOS, 10], [20, 11], [21, last_token], [22, 23]])

    def forward(batch):
        assert batch.uniform and batch.requests == requests
        row_orders.add(tuple(batch.table_rows.tolist()))
        assert len(batch.kv_write_slots.unique()) == len(batch.positions)
        forwards.append((batch.phase, len(batch.positions), batch.prefill_padding))
        for request in batch.requests:
            request.advance_after_forward()
        batch.next_tokens_cpu = torch.tensor(next(predictions))
        batch.copy_done_event = Mock()

    scheduler.engine.forward_batch = forward
    outputs = []
    for _ in range(6):  # Two prefills, two decodes, at most one lookahead and its drain.
        delivered = scheduler.step()
        outputs.extend(delivered)
        if abort_after_eos and Output(0, EOS, "stop") in delivered:
            # A disconnect racing with EOS must not retire the still-live second request.
            scheduler.abort(0)
        if scheduler.idle:
            break
    assert forwards[:2] == [("prefill", 128, 0), ("prefill", 6, 122)]
    assert len(row_orders) == 1
    decode_steps = 3 if overlap and max_tokens == 5 else 2
    assert forwards[2:] == [("decode", 2, 0)] * decode_steps
    assert outputs == [
        Output(0, EOS, "stop"),
        Output(1, 10),
        Output(1, 11),
        Output(1, last_token, "stop" if last_token == EOS else "length"),
    ]
    assert [request.num_output_tokens for request in requests] == [1, 3]
    assert scheduler.idle and scheduler.stopped_ids is None
    assert sorted(scheduler.free_rows) == list(range(8))
    scheduler.cache_manager.check_integrity()


def test_offline_left_padding_masks_keys_and_preserves_visual_coordinates(scheduler):
    """KV counts two extra slots, but the model sees the original four image positions."""
    object.__setattr__(scheduler.config, "reference", True)
    object.__setattr__(
        scheduler.config,
        "hf_config",
        SimpleNamespace(
            image_token_id=5, video_token_id=6, vision_start_token_id=7, vision_end_token_id=8
        ),
    )
    scheduler.cache_manager = KVCacheManager(4, 4, scheduler.engine.page_table, "naive")
    grid = torch.tensor([[0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 0, 1]])
    media = MediaPrompt(
        [5] * 4, grid, -2, {"mm_token_type_ids": torch.ones(1, 4, dtype=torch.long)}
    )
    scheduler.submit(0, media, SamplingParams(max_tokens=2))
    scheduler.submit(1, [1] * 6, SamplingParams(max_tokens=2))
    scheduler.plan_offline_batch()
    assert media.input_ids == [5] * 4
    prefill = scheduler._build_prefill_batch()
    prefill.uniform = True
    scheduler._prepare_batch(prefill)
    assert torch.equal(prefill.rotary_positions[:, 2:6], grid)
    assert prefill.rotary_positions[:, 6:].tolist() == [list(range(6))] * 3
    causal = torch.ones(6, 6, dtype=torch.bool).tril()
    assert torch.equal(prefill.attention_mask[1, 0], causal)
    causal[:, :2] = False
    assert torch.equal(prefill.attention_mask[0, 0], causal)
    for request in prefill.requests:
        request.advance_after_forward()
    decode = Batch(prefill.requests, "decode")
    decode.uniform = True
    scheduler._prepare_batch(decode)
    assert decode.positions.tolist() == [6, 6]
    assert decode.rotary_positions.tolist() == [2, 6]
    assert decode.attention_mask[:, 0, 0].tolist() == [[False] * 2 + [True] * 5, [True] * 7]


def test_continuous_scheduler_cannot_group_histories_without_memory_for_them(scheduler):
    object.__setattr__(scheduler.config, "reference", True)
    object.__setattr__(scheduler.config, "offline_batching", False)
    for uid in range(2):
        scheduler.submit(uid, [1, 2], SamplingParams(max_tokens=2))
    scheduler.plan_offline_batch()
    assert scheduler.stopped_ids is None


def test_context_clipping_keeps_different_output_budgets(scheduler, monkeypatch):
    """A short prompt can generate longer than one which nearly fills the context."""
    object.__setattr__(scheduler.config, "reference", True)
    debug = Mock()
    monkeypatch.setattr("nanosgl.scheduler.logger.debug", debug)
    for uid, length in enumerate([2, 14]):
        scheduler.submit(uid, [1] * length, SamplingParams(max_tokens=4))
    scheduler.plan_offline_batch()
    assert scheduler.stopped_ids is None
    assert [r.sampling_params.max_tokens for r in scheduler.pending] == [4, 2]
    assert "context limit" in debug.call_args.args[0]


def test_offline_batch_reserves_whole_pages_after_padding(scheduler):
    """Two requests fit the KV pool before left padding, but not after it."""
    object.__setattr__(scheduler.config, "reference", True)
    scheduler.cache_manager = KVCacheManager(3, 4, scheduler.engine.page_table, "naive")
    # With two outputs, the prompts need 4 + 6 slots. Three pages suffice.
    # Padding both prompts to five would require two pages apiece.
    for uid, length in enumerate([3, 5]):
        scheduler.submit(uid, [uid + 1] * length, SamplingParams(max_tokens=2))
    scheduler.plan_offline_batch()
    batch = scheduler._build_prefill_batch()
    assert [request.num_new_tokens for request in batch.requests] == [3, 5]
    assert scheduler.stopped_ids is None
    for request in batch.requests:
        simulate_forward(scheduler, request)
        simulate_forward(scheduler, request)
    assert scheduler.cache_manager.available_tokens == 0
    for request in batch.requests:
        scheduler._retire_request(request)
    scheduler.cache_manager.check_integrity()


def test_matching_prefix_is_locked_and_mapped_before_the_row_is_used(scheduler):
    """Admission locks a cached prefix and copies its slots into the row: one token is computed."""
    token_ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    pages = scheduler.cache_manager._allocate_pages(1)
    kv_slots = scheduler.cache_manager._expand_pages_to_slots(pages)
    scheduler.cache_manager.prefix_cache.insert_prefix(token_ids, kv_slots)
    request = admit_request(scheduler, prompt=[1, 2, 3, 4, 5], max_tokens=2)
    assert request.cached_len == 4
    assert scheduler.cache_manager.prefix_cache.protected_size == 4
    assert torch.equal(scheduler.engine.page_table[request.table_row, :4], kv_slots)
    assert request.num_new_tokens == 1  # Only the token after the cached prefix is computed.


def test_abort_during_chunking_releases_its_row_and_pages_once(scheduler):
    """An abort takes effect at the next step, and a repeated abort frees nothing twice."""
    object.__setattr__(scheduler.config, "max_extend_tokens", 3)
    request = admit_request(scheduler, prompt=range(7), max_tokens=2)
    simulate_forward(scheduler, request)
    scheduler.abort(0)
    # Releasing KV is GPU work. It waits for the step, which runs it on the stream
    # that allocates KV; from any other stream it would race with that one.
    assert not request.is_finished
    scheduler.step()
    assert request.is_finished
    scheduler.abort(0)  # A second abort finds nothing.
    scheduler.step()
    assert_everything_is_released(scheduler)


def test_abort_drops_visual_data_before_the_next_overlapped_prefill(scheduler):
    """The old batch still references its request when the next image starts encoding."""
    object.__setattr__(scheduler.config, "max_extend_tokens", 3)
    request = admit_request(scheduler, prompt=range(7), max_tokens=2)
    request.media = MediaPrompt(request.input_ids, torch.zeros(3, 7), 0, {})
    request.visual_features[1] = torch.zeros(2, 4)
    simulate_forward(scheduler, request)
    scheduler.in_flight = make_forward_result(request, 10, "prefill")

    scheduler._release_aborted_request(request.uid)
    assert request.media is None and not request.visual_features
    assert scheduler.step() == []
    assert_everything_is_released(scheduler)


def test_context_clipping_does_not_mutate_shared_sampling_settings(scheduler):
    """max_tokens is clipped to the context on a copy, so a shared SamplingParams stays intact."""
    params = SamplingParams(max_tokens=10)
    scheduler.submit(0, list(range(14)), params)
    scheduler.submit(1, list(range(3)), params)
    assert [request.sampling_params.max_tokens for request in scheduler.pending] == [2, 10]
    assert params.max_tokens == 10


@pytest.mark.parametrize("length", [0, 16, 17])
def test_a_prompt_that_cannot_run_is_answered_with_an_error(scheduler, length):
    """An empty prompt, or one that leaves no room for output, gets an error and is never queued."""
    scheduler.submit(42, list(range(length)), SamplingParams())
    assert not scheduler.pending and not scheduler.idle  # The next step returns the error.
    (output,) = scheduler.rejected
    assert output.uid == 42 and "context limit" in output.error


@pytest.mark.parametrize("token", [-1, 100, 2**64, 1.5, True, "7"])
def test_invalid_token_ids_fail_before_prefill_and_leave_the_llm_usable(scheduler, token):
    """An invalid prompt leaves no work behind and the next valid prompt runs normally."""
    llm = object.__new__(LLM)
    llm.scheduler = scheduler
    with pytest.raises(ValueError, match="token IDs"):
        llm.generate([[1, token, 2]], SamplingParams())
    assert_everything_is_released(scheduler)
    request = admit_request(scheduler, prompt=[0, 99], max_tokens=1)
    simulate_forward(scheduler, request)
    assert deliver_token(scheduler, request, 5, "prefill") == [Output(0, 5, "length")]
    assert_everything_is_released(scheduler)


def test_admission_keeps_the_validated_value_of_integer_scalars(scheduler):
    """Reusing a caller's tensor cannot change a token that the scheduler already checked."""
    token = torch.tensor(99)
    scheduler.submit(0, [0, token], SamplingParams(max_tokens=1))
    token.fill_(100)  # The caller can reuse the tensor before prefill.
    assert scheduler.pending[0].input_ids == [0, 99]


def test_overlap_delivers_the_full_output_budget_before_finishing(scheduler):
    """With a lookahead decode in flight, both budgeted tokens arrive, and only the last ends it."""
    request = admit_request(scheduler, max_tokens=2)
    simulate_forward(scheduler, request)  # Prefill samples token 10.
    simulate_forward(scheduler, request)  # The next decode samples 11 before 10 reaches the CPU.
    assert not request.can_decode
    assert deliver_token(scheduler, request, 10, "prefill") == [Output(0, 10)]
    assert request.num_output_tokens == 1 and not request.is_finished
    assert deliver_token(scheduler, request, 11) == [Output(0, 11, "length")]
    assert request.num_output_tokens == 2
    assert_everything_is_released(scheduler)


@pytest.mark.parametrize("max_tokens", [1, 2, 5])
def test_serial_completion_has_the_same_token_budget(scheduler, max_tokens):
    """Without overlap, exactly max_tokens tokens are delivered, and only the last says 'length'."""
    request = admit_request(scheduler, max_tokens=max_tokens)
    for token_index in range(max_tokens):
        simulate_forward(scheduler, request)
        (output,) = deliver_token(scheduler, request, 10 + token_index)
        assert (output.finish_reason == "length") == (token_index == max_tokens - 1)
    assert_everything_is_released(scheduler)


def test_eos_discards_the_overlapped_lookahead_and_frees_once(scheduler):
    """After an EOS, the lookahead's token is dropped and the request is not freed a second time."""
    request = admit_request(scheduler, max_tokens=5)
    simulate_forward(scheduler, request)
    simulate_forward(scheduler, request)  # Submitted before the EOS below was seen.
    assert deliver_token(scheduler, request, EOS) == [Output(0, EOS, "stop")]
    assert deliver_token(scheduler, request, 10) == []
    assert request.num_output_tokens == 1
    assert_everything_is_released(scheduler)


def test_ignored_eos_counts_toward_the_output_budget(scheduler):
    """With ignore_eos an EOS is ordinary output: delivered, counted, and no reason to stop."""
    request = admit_request(scheduler, max_tokens=2, ignore_eos=True)
    simulate_forward(scheduler, request)
    assert deliver_token(scheduler, request, EOS) == [Output(0, EOS)]
    simulate_forward(scheduler, request)
    assert deliver_token(scheduler, request, EOS) == [Output(0, EOS, "length")]
    assert request.input_ids[-2:] == [EOS, EOS]


def test_aborted_inflight_request_does_not_reply_or_free_twice(scheduler):
    """An abort while the token is in flight suppresses the reply and frees the request once."""
    request = admit_request(scheduler, max_tokens=1)  # After its prefill, only the batch holds it.
    simulate_forward(scheduler, request)
    scheduler.in_flight = make_forward_result(request, 10, "prefill")
    scheduler.abort(0)
    assert scheduler.step() == []  # Its token was already on the way.
    assert_everything_is_released(scheduler)


def make_scripted_llm(steps):
    """An LLM whose scheduler replays scripted step results."""
    llm = object.__new__(LLM)
    llm.tokenizer = SimpleNamespace(encode=lambda text: [1], decode=lambda ids: f"text{ids}")
    llm.scheduler = SimpleNamespace(submitted=[], idle=True, plan_offline_batch=Mock())

    def submit(*request):
        """Record the request, where Scheduler.submit would queue it."""
        llm.scheduler.submitted.append(request)
        llm.scheduler.idle = False

    def step():
        """Return the next scripted outputs, and turn idle once the script is spent."""
        llm.scheduler.idle = len(steps) == 1
        return steps.pop(0)

    llm.scheduler.submit, llm.scheduler.step = submit, step
    return llm


def test_offline_generation_collects_each_prompt_and_drops_a_stopping_eos():
    """generate() tokenizes strings, passes token lists through, and leaves a stopping EOS out."""
    llm = make_scripted_llm([[Output(0, 5), Output(1, 7, "length")], [Output(0, EOS, "stop")]])
    params = SamplingParams(max_tokens=4)
    outputs = llm.generate(["text", [3, 4]], params)
    assert llm.scheduler.submitted == [(0, [1], params), (1, [3, 4], params)]
    assert outputs == [{"text": "text[5]", "token_ids": [5]}, {"text": "text[7]", "token_ids": [7]}]


def test_offline_generation_reports_a_bad_prompt_after_the_others_finish():
    """A rejected prompt raises only after the others finish; invalid arguments queue nothing."""
    llm = make_scripted_llm(
        [[Output(1, None, error="too long"), Output(0, 5)], [Output(0, 6, "length")]]
    )
    with pytest.raises(ValueError, match="too long"):
        llm.generate(["first", "second"], SamplingParams())
    assert llm.scheduler.idle  # Nothing is left running, so this LLM stays usable.
    with pytest.raises(ValueError, match="one SamplingParams per prompt"):
        llm.generate(["first", "second"], [SamplingParams()])
    with pytest.raises(TypeError):  # None is no prompt. The valid one before it is not queued.
        llm.generate([[3, 4], None], SamplingParams())
    assert len(llm.scheduler.submitted) == 2  # Only the first call's two prompts.


def test_offline_generation_refuses_to_mix_with_an_interrupted_call():
    """Leftover requests would share uids with the new call's, so generate() refuses to start."""
    llm = make_scripted_llm([])
    llm.scheduler.idle = False  # Ctrl-C left the last call's requests in the scheduler.
    with pytest.raises(RuntimeError, match="did not finish"):
        llm.generate([[3, 4]], SamplingParams())
    assert llm.scheduler.submitted == []


def test_offline_generation_after_shutdown_says_the_llm_is_closed():
    """After shutdown, generate() raises a clear error, and a second shutdown does nothing."""
    llm = make_scripted_llm([])
    llm.scheduler.shutdown = lambda: None
    llm.shutdown()
    with pytest.raises(RuntimeError, match="closed"):
        llm.generate([[3, 4]], SamplingParams())
    llm.shutdown()  # Closing twice is harmless.


def test_stop_tokens_come_from_every_config(tmp_path):
    """Stop tokens are the union of config.json, generation_config.json, and the text decoder's."""
    assert load_eos_token_ids(str(tmp_path), SimpleNamespace(eos_token_id=[1, 2])) == {1, 2}
    # Qwen3's config.json names <|im_end|>; only generation_config adds <|endoftext|>.
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": [151645, 151643]}')
    config = SimpleNamespace(eos_token_id=151645)
    assert load_eos_token_ids(str(tmp_path), config) == {151645, 151643}
    # A multimodal checkpoint may name its stop token only in the text decoder's config.
    config = SimpleNamespace(eos_token_id=None, text_config=SimpleNamespace(eos_token_id=2))
    assert load_eos_token_ids(str(tmp_path), config) == {2, 151645, 151643}


def test_text_token_policy_distinguishes_eos_media_and_padding(scheduler):
    """An added EOS is usable even when the model has spare logits past the tokenizer."""
    from nanosgl.engine import BatchSamplingArgs, sample
    from nanosgl.scheduler import get_excluded_token_ids

    hf_config = SimpleNamespace(text_config=SimpleNamespace(vocab_size=8), image_token_id=3)
    tokenizer = SimpleNamespace(
        get_vocab=lambda: {
            "hello": 0,
            "there": 1,
            "<|vision_pad|>": 2,
            "<image>": 3,
            "<end>": 5,
        }
    )
    excluded_ids = get_excluded_token_ids(hf_config, tokenizer)
    assert excluded_ids == {2, 3, 4, 6, 7}
    scheduler.excluded_ids = frozenset(excluded_ids)
    for uid, token in enumerate(sorted(excluded_ids)):
        scheduler.submit(uid, [token], SamplingParams())
    assert not scheduler.pending
    assert all("media" in result.error for result in scheduler.rejected)
    scheduler.submit(99, [5], SamplingParams())
    assert scheduler.pending[0].input_ids == [5]
    logits = torch.arange(8).float().view(1, 8)
    mask = torch.tensor([token_id in excluded_ids for token_id in range(8)])
    assert sample(logits, BatchSamplingArgs(None, excluded=mask)).item() == 5
    assert logits.argmax().item() == 7  # Parity still sees the raw distribution.


def test_visual_memory_rejection_happens_before_admission(scheduler):
    """All PP stages can count visual tokens, even when only stage zero has pixels."""
    hf_config = SimpleNamespace(
        image_token_id=5, video_token_id=6, vision_start_token_id=7, vision_end_token_id=8
    )
    object.__setattr__(scheduler.config, "hf_config", hf_config)
    prompt = MediaPrompt([7, 5, 5, 6, 8], torch.zeros(3, 5), 0, {})
    scheduler.engine.max_visual_tokens = 2
    scheduler.submit(0, prompt, SamplingParams())
    assert "3 visual tokens" in scheduler.rejected.pop().error
    assert_everything_is_released(scheduler)
    scheduler.engine.max_visual_tokens = 3
    scheduler.submit(1, prompt, SamplingParams())
    assert scheduler.pending[0].media is prompt


@pytest.mark.parametrize("visual", [True, False])
def test_resumed_media_releases_features_before_another_large_image(scheduler, visual):
    """A text continuation leaves room for more work. Vision holds features until forward ends."""
    object.__setattr__(scheduler.config, "max_extend_tokens", 5)
    scheduler.cache_manager = KVCacheManager(4, 4, scheduler.engine.page_table, "naive")
    for uid in range(2):
        scheduler.submit(uid, [uid] * 6, SamplingParams(max_tokens=1))
        if visual:
            scheduler.pending[-1].media = SimpleNamespace(rope_delta=0)
    (first,) = scheduler._build_prefill_batch().requests
    simulate_forward(scheduler, first)
    batch = scheduler._build_prefill_batch()
    assert [r.num_new_tokens for r in batch.requests] == ([1] if visual else [1, 4])
    assert batch.prefill_padding == 0
