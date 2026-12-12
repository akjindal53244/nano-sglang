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
    ForwardOutput,
    make_device_tensor,
    prepare_linear_metadata,
    prepare_sampling_args,
)
from nanosgl.kvcache import KVCacheManager
from nanosgl.media import MediaPrompt
from nanosgl.utils import align_ceil, load_eos_token_ids, load_tokenizer


def unsupported_text_ids(hf_config, tokenizer) -> set[int]:
    """Separate tokenizer IDs from the extra embedding rows and vision placeholders."""
    vocab = tokenizer.get_vocab()
    size = hf_config.text_config.vocab_size
    excluded = set(range(size)).difference(vocab.values())
    for name in (
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
    ):
        token = getattr(hf_config, name, None)
        if token is not None and 0 <= token < size:
            excluded.add(token)
    if "<|vision_pad|>" in vocab:
        excluded.add(vocab["<|vision_pad|>"])
    return excluded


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
        # [requests + 1]: each row's latest sampled token, which its next decode reads
        # on the GPU without waiting for the CPU copy. The extra row feeds graph padding.
        rows = len(self.engine.page_table)
        self.next_tokens = torch.zeros(rows, dtype=torch.int32, device=self.device)
        self.free_rows = list(range(config.max_running_req))
        self.cache_manager = KVCacheManager(
            self.engine.num_pages, config.page_size, self.engine.page_table, config.cache_type
        )
        self.eos_token_ids = load_eos_token_ids(config.model_path, config.hf_config)
        if getattr(config.hf_config, "model_type", None) == "qwen3_5":
            tokenizer = tokenizer if tokenizer is not None else load_tokenizer(config.model_path)
            self.excluded_ids = frozenset(unsupported_text_ids(config.hf_config, tokenizer))
            if self.eos_token_ids & self.excluded_ids:
                raise ValueError("A stop token is outside the text tokenizer vocabulary")
            mask = torch.zeros(config.model_config.vocab_size, dtype=torch.bool)
            mask[list(self.excluded_ids)] = True
            self.sampling_mask = mask.to(self.device)
        if config.overlap:
            # Startup created the page table and free list on the engine stream.
            # Wait once before the scheduler takes ownership of both.
            self.stream.wait_stream(self.engine.stream)
        self.pending: list[Request] = []  # Waiting, or partway through a chunked prefill.
        self.running: list[Request] = []  # Decoding. Lists keep the same order on every rank.
        self.in_flight: tuple[Batch, ForwardOutput] | None = None
        self.rejected: list[Output] = []  # Errors that the next step returns.
        self.aborted: list[int] = []  # Requests that the next step stops.

    @property
    def idle(self) -> bool:
        """Whether nothing is queued, running, or still to report."""
        # A final GPU-to-CPU copy can still be pending after decode becomes empty.
        waiting = self.pending or self.running or self.in_flight
        return not (waiting or self.rejected or self.aborted)

    def submit(self, uid: int, input_ids: list[int] | MediaPrompt, params: SamplingParams) -> None:
        """Queue a request. If it cannot run, the next step returns its error."""
        media = input_ids if isinstance(input_ids, MediaPrompt) else None
        if media is not None:
            input_ids = media.input_ids
        room = self.engine.max_seq_len - len(input_ids)
        if not input_ids or room < 1:
            error = (
                "Prompt must contain tokens and leave room for output "
                f"within the {self.engine.max_seq_len}-token context limit."
            )
            self.rejected.append(Output(uid, None, error=error))
            return
        # An invalid ID can fail embedding on one GPU or silently map to zero under TP.
        # Keep plain integers so the caller can't change a tensor after validation.
        vocab_size = self.config.model_config.vocab_size
        ids = []
        try:
            for token in input_ids:
                token_id = operator.index(token)  # Accept integer scalars, never truncate floats.
                if isinstance(token, bool) or not 0 <= token_id < vocab_size:
                    raise ValueError
                ids.append(token_id)
        except (TypeError, ValueError):
            error = f"Prompt token IDs must be integers in [0, {vocab_size})."
            self.rejected.append(Output(uid, None, error=error))
            return
        forbidden = self.excluded_ids.intersection(ids)
        if media is not None:
            # The frontend validated the pixels before submission. Later
            # pipeline stages receive only the IDs and rotary coordinates.
            config = self.config.hf_config
            forbidden = forbidden.difference(
                (
                    config.image_token_id,
                    config.video_token_id,
                    config.vision_start_token_id,
                    config.vision_end_token_id,
                )
            )
        if forbidden:
            error = "Text prompts cannot contain media placeholders or unassigned token IDs."
            self.rejected.append(Output(uid, None, error=error))
            return
        # Clip a copy: callers often share one SamplingParams between prompts.
        params = replace(params, max_tokens=min(params.max_tokens, room))
        self.pending.append(Request(uid, ids, params, media=media))

    def abort(self, uid: int) -> None:
        """Stop a request wherever it is. It returns no more tokens."""
        # The next step does it. Releasing KV pages is GPU work, and only a step
        # runs GPU work, on one stream: a second stream could read the free list
        # before the first had finished writing it.
        self.aborted.append(uid)

    def _abort(self, uid: int) -> None:
        """Release a request's row and KV, wherever it is. A finished or unknown uid is ignored."""
        for index, pending in enumerate(self.pending):
            if pending.uid == uid:
                self.pending.pop(index)
                if pending.table_idx >= 0:  # Admitted: a chunked prefill is underway.
                    self._free_request(pending)
                return
        candidates = list(self.running)
        if self.in_flight is not None:
            candidates += self.in_flight[0].reqs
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
                self._abort(uid)
            self.aborted = []
            outputs, self.rejected = self.rejected, []
            batch = self._prefill_batch()  # Prompts first; otherwise all running requests decode.
            if batch is None and self.running:
                batch = Batch(list(self.running), "decode")
            current = None
            if batch is not None:
                self._prepare_batch(batch)
                with torch.cuda.stream(self.engine.stream):
                    if self.config.overlap:
                        self.engine.stream.wait_stream(self.stream)
                    current = (batch, self._run_batch(batch))

            # Overlap queues the next forward BEFORE waiting for the prior CPU
            # token copy. Serial mode consumes this forward in the same step.
            completed = self.in_flight if self.config.overlap else current
            if completed is not None:
                outputs += self._finish_batch(*completed)
            self.in_flight = current if self.config.overlap else None
            return outputs

    def _future_kv_tokens(self, cached_len: int, target_len: int) -> int:
        """KV tokens that a request still needs to grow from cached_len to target_len."""
        # Reserve whole pages, not just token counts. The last sampled token
        # needs no KV: it is never fed through the model again.
        page_size = self.config.page_size
        return align_ceil(target_len, page_size) - align_ceil(cached_len, page_size)

    def _prefill_batch(self) -> Batch | None:
        """Form the next prefill batch from the front of the queue, or return None.

        Prompts are taken in order until the token budget is spent or one cannot be
        admitted. The budget may cut a prompt: the rest follows as a later chunk.
        """
        budget = self.config.max_extend_tokens
        hybrid = self.config.attention_backend.startswith("sdpa") and not self.config.fp32_decoder
        reserved = sum(
            self._future_kv_tokens(r.cached_len, r.max_total_len - 1) for r in self.running
        )
        scheduled = []
        for request in self.pending:
            # Keep a long hybrid prompt's chunk boundaries independent of its
            # neighbours. Short prompts that fit still share the same batch.
            if hybrid and scheduled and request.prompt_len > budget:
                break
            if budget == 0 or (request.table_idx < 0 and not self._admit(request, reserved)):
                break
            reserved += self._future_kv_tokens(request.cached_len, request.max_total_len - 1)
            request.scheduled_len = min(request.cached_len + budget, request.prompt_len)
            budget -= request.num_new_tokens
            scheduled.append(request)
            if hybrid and request.cached_len:
                break
        # An unfinished prompt keeps its place at the front of the queue.
        chunks = [r for r in scheduled if r.is_prefill_chunk]
        self.pending = chunks + self.pending[len(scheduled) :]
        if not scheduled:
            return None
        batch = Batch(scheduled, "prefill")
        if hybrid and scheduled[0].cached_len:
            batch.prefill_padding = budget
        return batch

    def _admit(self, request: Request, reserved: int) -> bool:
        """Give a new request a row and its cached prefix, if its KV budget fits."""
        if not self.free_rows:
            return False
        # Cache KV, not logits: recompute at least the final prompt token.
        prefix = torch.tensor(request.input_ids[:-1], dtype=torch.int32)
        handle = self.cache_manager.prefix_cache.match_prefix(prefix)
        needed = self._future_kv_tokens(handle.cached_len, request.max_total_len - 1)
        # Lock before counting: a matched prefix that was evictable is no longer available.
        self.cache_manager.lock(handle)
        if needed + reserved > self.cache_manager.available_tokens:
            self.cache_manager.unlock(handle)
            return False
        request.table_idx, request.cache_handle = self.free_rows.pop(), handle
        request.cached_len = handle.cached_len
        if handle.cached_len:  # Point the row at the shared prefix's KV slots.
            row = self.engine.page_table[request.table_idx, : handle.cached_len]
            row.copy_(handle.get_matched_indices())
        return True

    def _prepare_batch(self, batch: Batch) -> None:
        """Allocate KV pages, then copy the batch's inputs and metadata to the GPU."""
        self.engine.graph_runner.pad_batch(batch)
        self.cache_manager.allocate_paged(batch.reqs)
        device, reqs = self.device, batch.padded_reqs
        # One entry per new token, T in all: its position, and its request's page-table row.
        positions = list(chain(*(range(r.cached_len, r.scheduled_len) for r in reqs)))
        token_rows = list(chain(*([r.table_idx] * r.num_new_tokens for r in reqs)))
        batch.positions = make_device_tensor(positions, torch.int32, device)
        if batch.is_prefill and any(r.media is not None for r in reqs):
            # Slice the complete grid, even when a chunk starts inside an image.
            # Text in the same batch has three identical position axes.
            coords = [
                r.media.positions[:, r.cached_len : r.scheduled_len]
                if r.media is not None
                else torch.arange(r.cached_len, r.scheduled_len).expand(3, -1)
                for r in reqs
            ]
            grid = torch.empty(
                3, len(positions), dtype=torch.long, pin_memory=device.type == "cuda"
            )
            torch.cat(coords, dim=1, out=grid)
            batch.rotary_positions = grid.to(device, non_blocking=True)
        elif batch.is_decode and any(r.rope_delta for r in reqs):
            batch.rotary_positions = make_device_tensor(
                [r.cached_len + r.rope_delta for r in reqs], torch.int32, device
            )
        token_rows = make_device_tensor(token_rows, torch.int64, device)
        batch.out_loc = self.engine.page_table[token_rows, batch.positions.long()]  # [T] KV slots
        batch.rows = make_device_tensor([r.table_idx for r in reqs], torch.int64, device)
        if batch.is_prefill:  # Prompt tokens come from CPU; decode reads next_tokens instead.
            chunks = (r.input_ids[r.cached_len : r.scheduled_len] for r in batch.reqs)
            batch.input_ids = make_device_tensor(list(chain(*chunks)), torch.int32, device)
            # The model needs one logit row per request, regardless of the
            # attention library's private metadata representation.
            ends = accumulate(r.num_new_tokens for r in batch.reqs)
            batch.last_token_indices = make_device_tensor(
                [e - 1 for e in ends], torch.int64, device
            )
        self.engine.attn_backend.prepare_metadata(batch)
        if getattr(self.engine, "state_pool", None) is not None:
            prepare_linear_metadata(batch, self.engine.state_pool)
        vocab_size = self.config.model_config.vocab_size
        batch.sampling_args = prepare_sampling_args(batch, device, vocab_size)
        batch.sampling_args.excluded = self.sampling_mask
        batch.emits = [not r.is_prefill_chunk for r in batch.reqs]

    def _run_batch(self, batch: Batch) -> ForwardOutput:
        """Submit the forward, and stage its samples as the next decode's inputs."""
        rows = batch.rows
        if batch.is_decode:  # The previous samples may not have reached the CPU yet.
            batch.input_ids = self.next_tokens[rows]
        forward = self.engine.forward_batch(batch, batch.sampling_args)
        # A prefill chunk's sample is discarded, and harmless here: the request's
        # final chunk overwrites this slot before any decode reads it.
        self.next_tokens[rows[: batch.size]] = forward.next_tokens_gpu
        # rows was made on the metadata stream. The write above is queued behind
        # copy_done_event, the last thing a later step waits for. Tell the allocator,
        # or it could reuse rows' memory before the write runs.
        rows.record_stream(self.engine.stream)
        # dict.fromkeys drops duplicates and keeps order, identically on every rank.
        self.running = [r for r in dict.fromkeys(self.running + batch.reqs) if r.can_decode]
        return forward

    def _finish_batch(self, batch: Batch, forward: ForwardOutput) -> list[Output]:
        """Wait for a batch's tokens to reach the CPU, then retire the requests that end."""
        forward.copy_done_event.synchronize()
        outputs = []
        for index, (request, emits) in enumerate(zip(batch.reqs, batch.emits)):
            # Overlap may submit a lookahead before EOS/cancellation is
            # observed. Intermediate chunks and retired requests never reply.
            if not emits or request.is_finished:
                continue
            token_id, reason = int(forward.next_tokens_cpu[index]), None
            request.input_ids.append(token_id)
            # Only delivered CPU tokens count toward the output budget;
            # scheduled_len may already include the following forward.
            if not request.sampling_params.ignore_eos and token_id in self.eos_token_ids:
                reason = "stop"
            elif request.num_output_tokens >= request.sampling_params.max_tokens:
                reason = "length"
            outputs.append(Output(request.uid, token_id, reason))
            if reason is not None:
                self._free_request(request)
            elif batch.is_prefill:
                self.cache_manager.cache_req(request, finished=False)
        return outputs

    def _free_request(self, request: Request) -> None:
        """Retire a request: free its row, cache its whole-page prefix, and free the other KV."""
        request.is_finished = True
        if request in self.running:
            self.running.remove(request)
        self.free_rows.append(request.table_idx)
        self.cache_manager.cache_req(request, finished=True)

    def shutdown(self) -> None:
        """Wait for queued GPU work, then release the engine's graphs and process group."""
        torch.cuda.synchronize(self.device)
        self.engine.shutdown()
