"""The state of one request, and the batch one forward pass consumes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, NamedTuple

import torch

if TYPE_CHECKING:
    from nanosgl.attention import AttentionMetadata
    from nanosgl.engine import BatchSamplingArgs
    from nanosgl.gdn import RecurrentStatePool
    from nanosgl.kvcache import CacheHandle
    from nanosgl.media import MediaPrompt


@dataclass
class SamplingParams:
    """Per-request generation settings; ``max_tokens`` counts newly sampled tokens."""

    temperature: float = 0.0
    top_k: int = -1
    top_p: float = 1.0
    ignore_eos: bool = False
    max_tokens: int = 1024

    def __post_init__(self) -> None:
        """Reject an output budget that could never hold a token."""
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")

    @property
    def is_greedy(self) -> bool:
        """Whether sampling reduces to argmax: zero temperature, or a top-k of one."""
        return self.temperature <= 0.0 or self.top_k == 1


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
    table_idx: int = -1  # Row in page_table and next_tokens, assigned at admission.
    cache_handle: CacheHandle | None = field(default=None, repr=False)
    cached_len: int = 0
    prompt_len: int = field(init=False)
    scheduled_len: int = field(init=False)
    max_total_len: int = field(init=False)  # Prompt plus the whole output budget.
    is_finished: bool = field(default=False, init=False)
    media: MediaPrompt | None = field(default=None, repr=False)
    # Only an unfinished prefill retains visual features. A completed prompt
    # needs just one offset to position each subsequent text token.
    visual_features: dict[int, torch.Tensor] = field(default_factory=dict, repr=False)
    rope_delta: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        """Start from the prompt: its length, all of it scheduled, and the total budget."""
        self.prompt_len = self.scheduled_len = len(self.input_ids)
        self.max_total_len = self.prompt_len + self.sampling_params.max_tokens
        if self.media is not None:
            self.rope_delta = self.media.delta

    @property
    def is_prefill_chunk(self) -> bool:
        """Whether the scheduled tokens end before the prompt does, so that no output follows."""
        return self.scheduled_len < self.prompt_len

    @property
    def num_new_tokens(self) -> int:
        """Tokens the next forward computes: scheduled, but without KV yet."""
        return self.scheduled_len - self.cached_len

    def advance_after_forward(self) -> None:
        """Advance logical GPU state without waiting for the sampled CPU token."""
        self.cached_len = self.scheduled_len
        if not self.is_prefill_chunk:  # The sampled token is real: the next forward computes it.
            self.scheduled_len += 1
            if self.media is not None:
                self.media = None
                self.visual_features.clear()

    @property
    def num_output_tokens(self) -> int:
        """Count delivered tokens, independently of in-flight GPU work."""
        return len(self.input_ids) - self.prompt_len

    @property
    def can_decode(self) -> bool:
        """Whether one more decode step may be scheduled for this request."""
        budget_left = self.scheduled_len < self.max_total_len
        return budget_left and not self.is_prefill_chunk and not self.is_finished


@dataclass
class LinearMetadata:
    """One slot per request. Decode advances every live slot by exactly one token."""

    slots: torch.Tensor | None = None  # Decode slot IDs on device. Padding uses -1.
    # Each prefill slice carries its slot, token range and whether to continue an old prefix.
    prefill: list[tuple[int, slice, bool]] | None = None


@dataclass
class Batch:
    """Ragged tokens flattened across requests. Decode graphs can add dummy requests.

    input_ids/positions/out_loc have one entry per newly processed token.
    ``positions`` are logical sequence offsets; ``out_loc`` are physical KV
    token slots. These two address spaces must never be interchanged.

    A batch owns every tensor its forward reads. With overlap they are made on one
    CUDA stream and read later on another, so the scheduler keeps the batch until
    its tokens reach the CPU: freed GPU memory could be reused before that read.
    """

    reqs: list[Request]
    phase: Literal["prefill", "decode"]
    # Filled by the scheduler before submitting GPU work.
    input_ids: torch.Tensor = field(init=False)
    positions: torch.Tensor = field(init=False)
    # The KV cache always counts tokens. M-RoPE counts time, rows and columns.
    rotary_positions: torch.Tensor | None = field(init=False, default=None)
    # Extra rows for BF16 projections on a short final chunk. They own no cache slots.
    prefill_padding: int = field(init=False, default=0)
    last_token_indices: torch.Tensor = field(init=False)  # Prefill rows selected for logits.
    out_loc: torch.Tensor = field(init=False)
    padded_reqs: list[Request] = field(init=False)
    rows: torch.Tensor = field(init=False)  # [padded_size] each request's table_idx.
    sampling_args: BatchSamplingArgs = field(init=False)
    # Requests whose sampled token is output. Recorded at scheduling: with overlap, a
    # chunked request has moved on to its next chunk by the time this batch completes.
    emits: list[bool] = field(init=False)
    # Filled by the selected attention backend.
    attn_metadata: AttentionMetadata = field(init=False)
    state_pool: RecurrentStatePool | None = field(init=False, default=None, repr=False)
    linear_metadata: LinearMetadata | None = field(init=False, default=None)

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
        return len(self.reqs)

    @property
    def padded_size(self) -> int:
        """The number of rows the GPU computes: the requests, plus any CUDA-graph padding."""
        return len(self.padded_reqs)
