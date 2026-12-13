"""Admission and one scheduling step: which requests run next, and what they return.

Start at Scheduler.step: choose prefill or decode, submit GPU work, then retire a
completed batch. Callers use three methods: submit, abort, and step. llm.py drives
them in one process; server.py drives them from a queue.
"""

from __future__ import annotations

import operator
from dataclasses import replace
from itertools import accumulate, chain

import torch
from nanosgl.config import Config
from nanosgl.core import Batch, Output, Request, SamplingParams
from nanosgl.engine import (
    Engine,
    make_device_tensor,
    prepare_sampling_args,
)
from nanosgl.kvcache import KVCacheManager
from nanosgl.media import MediaPrompt
from nanosgl.utils import align_ceil, load_eos_token_ids, load_tokenizer


def get_unsupported_text_ids(hf_config, tokenizer) -> set[int]:
    """Separate tokenizer IDs from the extra embedding rows and vision placeholders."""
    vocabulary = tokenizer.get_vocab()
    vocab_size = hf_config.text_config.vocab_size
    excluded_ids = set(range(vocab_size)).difference(vocabulary.values())
    for token_field in (
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
    ):
        token_id = getattr(hf_config, token_field, None)
        if token_id is not None and 0 <= token_id < vocab_size:
            excluded_ids.add(token_id)
    if "<|vision_pad|>" in vocabulary:
        excluded_ids.add(vocabulary["<|vision_pad|>"])
    return excluded_ids


class Scheduler:
    """One rank's engine, request queues, and KV admission.

    A request waits in ``pending``, decodes in ``running``, and leaves through
    _free_request. With overlap, ``in_flight`` is the batch whose tokens have not
    reached the CPU yet.
    """

    excluded_ids: frozenset[int] = frozenset()
    sampling_mask: torch.Tensor | None = None

    def __init__(self, config: Config, tokenizer=None):
        """Build the engine, then the bookkeeping around it: rows, KV allocator, and queues."""
        self.engine = Engine(config)
        self.config = config = self.engine.config  # Resolved backend and allocation page size.
        self.device = self.engine.device
        # Scheduling is GPU work too: the page table, the free list, and batch metadata
        # are tensors. With overlap it has its own stream, so it does not queue behind
        # the forward that is still running on the engine's.
        self.stream = torch.cuda.Stream(self.device) if config.overlap else self.engine.stream
        self.free_rows = list(range(config.max_running_req))
        self.cache_manager = KVCacheManager(
            self.engine.num_pages, config.page_size, self.engine.page_table, config.cache_type
        )
        self.eos_token_ids = load_eos_token_ids(config.model_path, config.hf_config)
        if getattr(config.hf_config, "model_type", None) == "qwen3_5":
            tokenizer = tokenizer if tokenizer is not None else load_tokenizer(config.model_path)
            self.excluded_ids = frozenset(get_unsupported_text_ids(config.hf_config, tokenizer))
            if self.eos_token_ids & self.excluded_ids:
                raise ValueError("A stop token is outside the text tokenizer vocabulary")
            sampling_mask = torch.zeros(config.model_config.vocab_size, dtype=torch.bool)
            sampling_mask[list(self.excluded_ids)] = True
            self.sampling_mask = sampling_mask.to(self.device)
        if config.overlap:
            # Startup created the page table and free list on the engine stream.
            # Wait once before the scheduler takes ownership of both.
            self.stream.wait_stream(self.engine.stream)
        self.pending: list[Request] = []  # Waiting, or partway through a chunked prefill.
        self.running: list[Request] = []  # Decoding. Lists keep the same order on every rank.
        self.in_flight: Batch | None = None
        self.rejected: list[Output] = []  # Errors that the next step returns.
        self.aborted: list[int] = []  # Requests that the next step stops.

    @property
    def idle(self) -> bool:
        """Whether nothing is queued, running, or still to report."""
        # A final GPU-to-CPU copy can still be pending after decode becomes empty.
        active_work = self.pending or self.running or self.in_flight
        return not (active_work or self.rejected or self.aborted)

    def submit(self, uid: int, input_ids: list[int] | MediaPrompt, params: SamplingParams) -> None:
        """Queue a request. If it cannot run, the next step returns its error."""
        media = input_ids if isinstance(input_ids, MediaPrompt) else None
        if media is not None:
            input_ids = media.input_ids
        output_capacity = self.engine.max_seq_len - len(input_ids)
        if not input_ids or output_capacity < 1:
            error = (
                "Prompt must contain tokens and leave room for output "
                f"within the {self.engine.max_seq_len}-token context limit."
            )
            self.rejected.append(Output(uid, None, error=error))
            return
        # An invalid ID can fail embedding on one GPU or silently map to zero under TP.
        # Keep plain integers so the caller can't change a tensor after validation.
        vocab_size = self.config.model_config.vocab_size
        token_ids = []
        try:
            for token in input_ids:
                token_id = operator.index(token)  # Accept integer scalars, never truncate floats.
                if isinstance(token, bool) or not 0 <= token_id < vocab_size:
                    raise ValueError
                token_ids.append(token_id)
        except (TypeError, ValueError):
            error = f"Prompt token IDs must be integers in [0, {vocab_size})."
            self.rejected.append(Output(uid, None, error=error))
            return
        forbidden_ids = self.excluded_ids.intersection(token_ids)
        if media is not None:
            # The frontend validated the pixels before submission. Later
            # pipeline stages receive only the IDs and rotary coordinates.
            hf_config = self.config.hf_config
            num_visual_tokens = token_ids.count(hf_config.image_token_id) + token_ids.count(
                hf_config.video_token_id
            )
            if num_visual_tokens > self.engine.max_visual_tokens:
                error = (
                    f"Prompt needs {num_visual_tokens} visual tokens, but GPU memory allows "
                    f"about {self.engine.max_visual_tokens}. Use fewer attachments or a smaller KV pool."
                )
                self.rejected.append(Output(uid, None, error=error))
                return
            forbidden_ids = forbidden_ids.difference(
                (
                    hf_config.image_token_id,
                    hf_config.video_token_id,
                    hf_config.vision_start_token_id,
                    hf_config.vision_end_token_id,
                )
            )
        if forbidden_ids:
            error = "Text prompts cannot contain media placeholders or unassigned token IDs."
            self.rejected.append(Output(uid, None, error=error))
            return
        # Clip a copy: callers often share one SamplingParams between prompts.
        params = replace(params, max_tokens=min(params.max_tokens, output_capacity))
        self.pending.append(Request(uid, token_ids, params, media=media))

    def abort(self, uid: int) -> None:
        """Stop a request wherever it is. It returns no more tokens."""
        # The next step does it. Releasing KV pages is GPU work, and only a step
        # runs GPU work, on one stream: a second stream could read the free list
        # before the first had finished writing it.
        self.aborted.append(uid)

    def _release_aborted_request(self, uid: int) -> None:
        """Release a request's row and KV, wherever it is. A finished or unknown uid is ignored."""
        for index, pending_request in enumerate(self.pending):
            if pending_request.uid == uid:
                self.pending.pop(index)
                if pending_request.table_row >= 0:  # Admitted: a chunked prefill is underway.
                    # The in-flight batch can keep this request alive through the next prefill.
                    pending_request.release_media()
                    self._free_request(pending_request)
                return
        candidates = list(self.running)
        if self.in_flight is not None:
            candidates += self.in_flight.requests
        for request in candidates:
            if request.uid == uid and not request.is_finished:
                self._free_request(request)
                return

    @torch.inference_mode()
    def step(self) -> list[Output]:
        """Submit one batch, and return the tokens that are ready to deliver."""
        # With overlap, this step's bookkeeping runs while the previous forward does.
        # That forward reads only its own copies of the metadata, never page_table.
        with torch.cuda.stream(self.stream):
            for uid in self.aborted:
                self._release_aborted_request(uid)
            self.aborted = []
            outputs, self.rejected = self.rejected, []
            # Prompts first; otherwise all running requests decode.
            batch = self._build_prefill_batch()
            if batch is None and self.running:
                batch = Batch(list(self.running), "decode")
            if batch is not None:
                self._prepare_batch(batch)
                with torch.cuda.stream(self.engine.stream):
                    if self.config.overlap:
                        self.engine.stream.wait_stream(self.stream)
                    self.engine.forward_batch(batch)
                # Decode already contains every running request. Only prefill
                # can add new ones. A partial prompt stays pending for its next chunk.
                if batch.is_prefill:
                    self.running.extend(batch.requests)
                self.running = [request for request in self.running if request.can_decode]

            # Overlap queues the next forward BEFORE waiting for the prior CPU
            # token copy. Serial mode consumes this forward in the same step.
            if self.config.overlap:
                batch, self.in_flight = self.in_flight, batch
            if batch is not None:
                outputs += self._finish_batch(batch)
            return outputs

    def _count_additional_kv_slots(self, cached_len: int, target_len: int) -> int:
        """Count the extra slots to reserve, including unused space on the last page."""
        # Reserve whole pages, not just token counts. The last sampled token
        # needs no KV: it is never fed through the model again.
        page_size = self.config.page_size
        return align_ceil(target_len, page_size) - align_ceil(cached_len, page_size)

    def _build_prefill_batch(self) -> Batch | None:
        """Form the next prefill batch from the front of the queue, or return None.

        Prompts are taken in order until the token budget is spent or one cannot be
        admitted. The budget may cut a prompt: the rest follows as a later chunk.
        """
        remaining_tokens = self.config.max_extend_tokens
        preserve_chunk_boundaries = (
            self.config.attention_backend.startswith("sdpa") and not self.config.fp32_decoder
        )
        reserved_kv_slots = sum(
            self._count_additional_kv_slots(request.cached_len, request.max_total_len - 1)
            for request in self.running
        )
        scheduled_requests = []
        for request in self.pending:
            # Keep a long hybrid prompt's chunk boundaries independent of its
            # neighbours. Short prompts that fit still share the same batch.
            if (
                preserve_chunk_boundaries
                and scheduled_requests
                and request.prompt_len > remaining_tokens
            ):
                break
            if remaining_tokens == 0 or (
                request.table_row < 0 and not self._admit(request, reserved_kv_slots)
            ):
                break
            reserved_kv_slots += self._count_additional_kv_slots(
                request.cached_len, request.max_total_len - 1
            )
            request.scheduled_len = min(request.cached_len + remaining_tokens, request.prompt_len)
            remaining_tokens -= request.num_new_tokens
            scheduled_requests.append(request)
            if preserve_chunk_boundaries and request.cached_len:
                break
        # An unfinished prompt keeps its place at the front of the queue.
        unfinished_prompts = [
            request for request in scheduled_requests if request.is_intermediate_prefill
        ]
        self.pending = unfinished_prompts + self.pending[len(scheduled_requests) :]
        if not scheduled_requests:
            return None
        batch = Batch(scheduled_requests, "prefill")
        if preserve_chunk_boundaries and scheduled_requests[0].cached_len:
            batch.prefill_padding = remaining_tokens
        return batch

    def _admit(self, request: Request, reserved_kv_slots: int) -> bool:
        """Give a new request a row and its cached prefix, if its KV budget fits."""
        if not self.free_rows:
            return False
        tree = self.cache_manager.prefix_cache
        prefix = None
        if tree is not None:
            # Recompute the last token because the tree stores KV, not logits.
            token_ids = torch.tensor(request.input_ids[:-1], dtype=torch.int32)
            prefix = tree.match_prefix(token_ids)
            # Lock before counting. Eviction cannot reclaim a page we just matched.
            tree.update_locks(prefix, +1)

        cached_len = prefix.prefix_length if prefix is not None else 0
        needed_kv_slots = self._count_additional_kv_slots(cached_len, request.max_total_len - 1)
        if needed_kv_slots + reserved_kv_slots > self.cache_manager.available_tokens:
            if prefix is not None:
                tree.update_locks(prefix, -1)
            return False

        request.table_row = self.free_rows.pop()
        request.cached_prefix = prefix
        request.cached_len = cached_len
        if cached_len:
            self.engine.page_table[request.table_row, :cached_len] = prefix.collect_kv_slots()
        return True

    def _prepare_batch(self, batch: Batch) -> None:
        """Allocate KV pages, then copy the batch's inputs and metadata to the GPU."""
        self.engine.graph_runner.pad_batch(batch)
        self.cache_manager.allocate_paged(batch.requests)
        device, requests = self.device, batch.padded_requests
        # Flatten in request order. If row 7 resumes at position 4 with three
        # tokens and row 2 starts with two, the paired indices are
        # rows [7, 7, 7, 2, 2] and positions [4, 5, 6, 0, 1].
        positions = list(
            chain(*(range(request.cached_len, request.scheduled_len) for request in requests))
        )
        page_rows_per_token = list(
            chain(*([request.table_row] * request.num_new_tokens for request in requests))
        )
        batch.positions = make_device_tensor(positions, torch.int32, device)
        if batch.is_prefill and any(request.media is not None for request in requests):
            # Slice the full grid, even inside an image. expand broadcasts
            # text positions [length] to [3, length] without copying them.
            rotary_positions = [
                request.media.positions[:, request.cached_len : request.scheduled_len]
                if request.media is not None
                else torch.arange(request.cached_len, request.scheduled_len).expand(3, -1)
                for request in requests
            ]
            cpu_rotary_positions = torch.empty(
                3, len(positions), dtype=torch.long, pin_memory=device.type == "cuda"
            )
            # Concatenate along the token axis, keeping time, height and width separate.
            torch.cat(rotary_positions, dim=1, out=cpu_rotary_positions)  # [3, T]
            batch.rotary_positions = cpu_rotary_positions.to(device, non_blocking=True)
        elif batch.is_decode and any(request.rope_delta for request in requests):
            batch.rotary_positions = make_device_tensor(
                [request.cached_len + request.rope_delta for request in requests],
                torch.int32,
                device,
            )
        page_rows = make_device_tensor(page_rows_per_token, torch.int64, device)
        # Two [T] index tensors select T pairs from [request slots, context length].
        batch.kv_write_slots = self.engine.page_table[page_rows, batch.positions.long()]
        batch.request_rows = make_device_tensor(
            [request.table_row for request in requests], torch.int64, device
        )
        if batch.is_prefill:  # Prompt tokens come from CPU; decode reads next_tokens instead.
            prompt_chunks = (
                request.input_ids[request.cached_len : request.scheduled_len]
                for request in batch.requests
            )
            batch.input_ids = make_device_tensor(list(chain(*prompt_chunks)), torch.int32, device)
            # For lengths [3, 2], the last hidden states are rows [2, 4].
            # Selecting those rows before the LM head reduces [T, H] to [B, H].
            chunk_ends = accumulate(request.num_new_tokens for request in batch.requests)
            batch.last_token_indices = make_device_tensor(
                [end - 1 for end in chunk_ends], torch.int64, device
            )
        self.engine.attention[batch.phase].prepare_metadata(batch)
        if getattr(self.engine, "state_pool", None) is not None:
            batch.bind_recurrent_state(self.engine.state_pool)
        vocab_size = self.config.model_config.vocab_size
        sampling_params = [request.sampling_params for request in batch.requests]
        batch.sampling_args = prepare_sampling_args(sampling_params, device, vocab_size)
        batch.sampling_args.excluded = self.sampling_mask
        batch.emits_token = [not request.is_intermediate_prefill for request in batch.requests]

    def _finish_batch(self, batch: Batch) -> list[Output]:
        """Wait for a batch's tokens to reach the CPU, then retire the requests that end."""
        batch.copy_done_event.synchronize()
        outputs = []
        for index, (request, emits_token) in enumerate(zip(batch.requests, batch.emits_token)):
            # Overlap may submit a lookahead before EOS/cancellation is
            # observed. Intermediate chunks and retired requests never reply.
            if not emits_token or request.is_finished:
                continue
            token_id, finish_reason = int(batch.next_tokens_cpu[index]), None
            request.input_ids.append(token_id)
            # Only delivered CPU tokens count toward the output budget;
            # scheduled_len may already include the following forward.
            if not request.sampling_params.ignore_eos and token_id in self.eos_token_ids:
                finish_reason = "stop"
            elif request.num_output_tokens >= request.sampling_params.max_tokens:
                finish_reason = "length"
            outputs.append(Output(request.uid, token_id, finish_reason))
            if finish_reason is not None:
                self._free_request(request)
            elif batch.is_prefill:
                self.cache_manager.cache_request_prefix(request, finished=False)
        return outputs

    def _free_request(self, request: Request) -> None:
        """Retire a request: free its row, cache its whole-page prefix, and free the other KV."""
        request.is_finished = True
        if request in self.running:
            self.running.remove(request)
        self.free_rows.append(request.table_row)
        self.cache_manager.cache_request_prefix(request, finished=True)

    def shutdown(self) -> None:
        """Wait for queued GPU work, then release the engine's graphs and process group."""
        torch.cuda.synchronize(self.device)
        self.engine.shutdown()
