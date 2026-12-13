"""The state of one request, and the batch one forward pass consumes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, NamedTuple

import torch

if TYPE_CHECKING:
    from nanosgl.attention import AttentionMetadata
    from nanosgl.engine import BatchSamplingArgs
    from nanosgl.gdn import RecurrentStatePool
    from nanosgl.kvcache import RadixTreeNode
    from nanosgl.media import MediaPrompt


@dataclass
class SamplingParams:
    """Per-request generation settings; ``max_tokens`` counts newly sampled tokens."""

    # Dividing a masked logit (-inf) by an infinite temperature produces NaN.
    MAX_TEMPERATURE = torch.finfo(torch.float32).max

    temperature: float = 0.0
    top_k: int = -1
    top_p: float = 1.0
    ignore_eos: bool = False
    max_tokens: int = 1024

    def __post_init__(self) -> None:
        """Reject invalid sampling inputs before they reach the GPU."""
        if not 0 <= self.temperature <= self.MAX_TEMPERATURE:
            raise ValueError("temperature must be nonnegative and finite in float32")
        if self.top_k < -1:
            raise ValueError("top_k must be -1, zero or positive")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")

    @property
    def is_greedy(self) -> bool:
        """Whether sampling reduces to argmax: zero temperature, or a top-k of one."""
        return self.temperature == 0.0 or self.top_k == 1


class Output(NamedTuple):
    """What a scheduler step returns for one request: a sampled token, or an error."""

    uid: int
    token_id: int | None
    # "stop": the token is an EOS, which is not output text. "length": the budget is spent.
    finish_reason: str | None = None
    error: str | None = None  # Why the request cannot run. It has no token.


@dataclass(eq=False)
class Request:
    """One request, from admission to its last token.

    ``input_ids`` is the prompt plus every output token already copied to CPU.
    Two lengths follow the GPU instead: ``cached_len`` tokens have KV writes
    submitted, and ``scheduled_len`` tokens are, or are being, computed. A prefill
    chunk ends before ``prompt_len``; its sampled token is discarded.

    Example: after prefill of a 4-token prompt, cached_len=4 and scheduled_len=5.
    The sampled fifth token has no KV until the next forward, and its CPU copy may
    still be in flight. Identity-based equality keeps requests hashable.
    """

    uid: int
    input_ids: list[int] = field(repr=False)
    sampling_params: SamplingParams
    table_row: int = -1  # Row in page_table and next_tokens, assigned at admission.
    cached_prefix: RadixTreeNode | None = field(default=None, repr=False)
    cached_len: int = 0
    prompt_len: int = field(init=False)
    scheduled_len: int = field(init=False)
    max_total_len: int = field(init=False)  # Prompt plus the whole output budget.
    is_finished: bool = field(default=False, init=False)
    media: MediaPrompt | None = field(default=None, repr=False)
    # Modality ID -> [merged visual tokens, hidden size], reused across chunks.
    # Decode only needs the offset from a KV position to the next text coordinate.
    visual_features: dict[int, torch.Tensor] = field(default_factory=dict, repr=False)
    rope_delta: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        """Start from the prompt: its length, all of it scheduled, and the total budget."""
        self.prompt_len = self.scheduled_len = len(self.input_ids)
        self.max_total_len = self.prompt_len + self.sampling_params.max_tokens
        if self.media is not None:
            self.rope_delta = self.media.delta

    @property
    def is_intermediate_prefill(self) -> bool:
        """Whether the scheduled tokens end before the prompt does, so that no output follows."""
        return self.scheduled_len < self.prompt_len

    @property
    def num_new_tokens(self) -> int:
        """Tokens the next forward computes: scheduled, but without KV yet."""
        return self.scheduled_len - self.cached_len

    def advance_after_forward(self) -> None:
        """Advance logical GPU state without waiting for the sampled CPU token."""
        self.cached_len = self.scheduled_len
        # During prefill, only the final chunk produces a token for decode.
        if not self.is_intermediate_prefill:
            self.scheduled_len += 1
            if self.media is not None:
                self.release_media()

    def release_media(self) -> None:
        """After the last prefill chunk or an abort, only the rotary offset is needed."""
        self.media = None
        self.visual_features.clear()

    @property
    def num_output_tokens(self) -> int:
        """Count delivered tokens, independently of in-flight GPU work."""
        return len(self.input_ids) - self.prompt_len

    @property
    def can_decode(self) -> bool:
        """Whether one more decode step may be scheduled for this request."""
        has_output_budget = self.scheduled_len < self.max_total_len
        return has_output_budget and not self.is_intermediate_prefill and not self.is_finished


@dataclass
class Batch:
    """Ragged tokens flattened across requests. Decode graphs can add dummy requests.

    B counts requests including graph padding. T counts the tokens processed
    this step. For two prefill chunks of lengths 3 and 2, B = 2 and T = 5.
    Decode has one token per request, so T = B.

    For token i, ``positions[i]`` is its offset in its own sequence and
    ``kv_write_slots[i]`` is the physical slot that receives its new key and value.

    A batch owns every tensor its forward reads. With overlap they are made on one
    CUDA stream and read later on another, so the scheduler keeps the batch until
    its tokens reach the CPU: freed GPU memory could be reused before that read.
    """

    requests: list[Request]
    phase: Literal["prefill", "decode"]
    # Filled by the scheduler before submitting GPU work.
    input_ids: torch.Tensor = field(init=False)  # [T] flattened in request order.
    positions: torch.Tensor = field(init=False)  # [T] logical offsets, including cached tokens.
    # Visual prefill uses [3, T] for time, height and width. A decoded text
    # token has the same coordinate on all three axes, so [T] is enough.
    rotary_positions: torch.Tensor | None = field(init=False, default=None)
    # Extra rows for BF16 projections on a short final chunk. They own no cache slots.
    prefill_padding: int = field(init=False, default=0)
    last_token_indices: torch.Tensor = field(init=False)  # [B] prefill rows for the LM head.
    kv_write_slots: torch.Tensor = field(init=False)  # [T] physical KV slots.
    padded_requests: list[Request] = field(init=False)
    request_rows: torch.Tensor = field(init=False)  # [B] indices into page_table and next_tokens.
    sampling_args: BatchSamplingArgs = field(init=False)
    # One flag per real request. Snapshot it now because overlap can advance
    # a chunked request to its next chunk before this batch completes.
    emits_token: list[bool] = field(init=False)
    # Filled by the selected attention backend.
    attn_metadata: AttentionMetadata = field(init=False)
    state_pool: RecurrentStatePool | None = field(init=False, default=None, repr=False)
    # GDN prefill needs each slot, its packed rows and whether it resumes a prefix.
    # Decode already has one request_rows entry per token.
    prefill_chunks: list[tuple[int, slice, bool]] = field(init=False)
    split_prompt_len: int = field(init=False, default=0)

    # The engine fills both after sampling. Read the CPU copy only once its event completes.
    next_tokens_cpu: torch.Tensor = field(init=False)  # One ID per real request.
    copy_done_event: torch.cuda.Event = field(init=False)

    def bind_recurrent_state(self, pool: RecurrentStatePool) -> None:
        """Save prefill boundaries before overlap can advance or retire the requests."""
        self.state_pool = pool
        if self.is_decode:
            return
        self.prefill_chunks = []
        start = 0
        for request in self.requests:
            end = start + request.num_new_tokens
            self.prefill_chunks.append(
                (request.table_row, slice(start, end), request.cached_len > 0)
            )
            start = end
        # A split BF16 prompt runs alone. Preserve its original projection height.
        if self.size == 1 and start < self.requests[0].prompt_len:
            self.split_prompt_len = self.requests[0].prompt_len

    @property
    def is_prefill(self) -> bool:
        """Whether this batch computes prompt tokens."""
        return self.phase == "prefill"

    @property
    def is_decode(self) -> bool:
        """Whether this batch computes one new token per request."""
        return self.phase == "decode"

    @property
    def size(self) -> int:
        """The number of real requests."""
        return len(self.requests)

    @property
    def padded_size(self) -> int:
        """The number of rows the GPU computes: the requests, plus any CUDA-graph padding."""
        return len(self.padded_requests)
