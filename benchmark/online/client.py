"""HTTP client helpers shared by the online benchmark scripts in this folder.

One event can carry multiple tokens. Measure time to first text and request
latency, skipping role and finish events when looking for the first text.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import asdict, dataclass
from itertools import islice

from nanosgl.utils import init_logger
from tqdm import tqdm

logger = init_logger(__name__)


@dataclass(frozen=True)
class ScheduledRequest:
    """A request to replay with its send time, prompt and token budget."""

    timestamp: float
    message: str
    output_length: int
    input_length: int | None = None


@dataclass(frozen=True)
class RequestTiming:
    """perf_counter times of one request. first_text is None if no text arrived."""

    started: float
    first_text: float | None
    finished: float
    requested_output_tokens: int


def generate_random_prompt(tokenizer, num_tokens: int) -> str:
    """Generate random text that tokenizes to exactly the requested number of tokens.

    Decoding random IDs and re-encoding can change token boundaries. Adjust
    the IDs until the text round-trips to the requested synthetic length.
    """
    token_ids = [random.randint(0, tokenizer.vocab_size // 2) for _ in range(num_tokens)]
    for _ in range(64):
        prompt = tokenizer.decode(token_ids)
        token_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(token_ids) == num_tokens:
            return prompt
        token_ids = token_ids[:num_tokens] + [
            random.randint(0, tokenizer.vocab_size // 2)
            for _ in range(max(0, num_tokens - len(token_ids)))
        ]
    raise ValueError("Could not generate a prompt of the requested token length")


async def benchmark_request(
    client, prompt: str, max_output_tokens: int, model_name: str
) -> RequestTiming:
    """Stream one chat completion, greedy and past any EOS, and return its timing."""
    # Start before awaiting HTTP headers, which may already include prefill.
    start_time, first_text_time = time.perf_counter(), None
    response = await client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        max_tokens=max_output_tokens,
        temperature=0,
        extra_body={"ignore_eos": True, "top_k": 1},
    )
    async for chunk in response:
        if first_text_time is None and chunk.choices and chunk.choices[0].delta.content:
            first_text_time = time.perf_counter()
    return RequestTiming(start_time, first_text_time, time.perf_counter(), max_output_tokens)


async def replay_requests(
    client, requests: list[ScheduledRequest], model_name: str, *, show_progress=True
):
    """Send requests at their recorded times relative to the first arrival."""
    if not requests:
        return []
    start_time = time.perf_counter()
    first_arrival = min(request.timestamp for request in requests)
    with tqdm(total=len(requests), desc="Requests", disable=not show_progress) as progress:

        async def send_at_arrival(request):
            """Wait until the scheduled arrival, then time the request."""
            send_time = start_time + request.timestamp - first_arrival
            await asyncio.sleep(max(0, send_time - time.perf_counter()))
            timing = await benchmark_request(
                client, request.message, request.output_length, model_name
            )
            progress.update()
            return timing

        return await asyncio.gather(*(send_at_arrival(request) for request in requests))


async def benchmark_batch(client, prompts, output_budgets, model_name, *, show_progress=True):
    """Send all prompts at once, with a shared output budget or one budget per prompt."""
    if isinstance(output_budgets, int):
        output_budgets = [output_budgets] * len(prompts)
    requests = [
        ScheduledRequest(0, prompt, max_output_tokens)
        for prompt, max_output_tokens in zip(prompts, output_budgets, strict=True)
    ]
    return await replay_requests(client, requests, model_name, show_progress=show_progress)


def report_request_timings(timings: list[RequestTiming]):
    """Log latency percentiles and throughput, then return the timings as dictionaries."""
    if not timings:
        return []
    elapsed_seconds = max(timing.finished for timing in timings) - min(
        timing.started for timing in timings
    )

    def log_latency_statistics(label, latencies_ms):
        """Log the mean, p50, p90 and p99 of a list of milliseconds."""
        if not latencies_ms:
            return
        latencies_ms = sorted(latencies_ms)
        logger.info(
            "%s: mean %.1f ms; p50 %.1f ms; p90 %.1f ms; p99 %.1f ms",
            label,
            sum(latencies_ms) / len(latencies_ms),
            *(
                latencies_ms[min(int(len(latencies_ms) * quantile), len(latencies_ms) - 1)]
                for quantile in (0.5, 0.9, 0.99)
            ),
        )

    log_latency_statistics(
        "First text",
        [
            (timing.first_text - timing.started) * 1000
            for timing in timings
            if timing.first_text is not None
        ],
    )
    log_latency_statistics(
        "Request latency", [(timing.finished - timing.started) * 1000 for timing in timings]
    )
    logger.info(
        "%d requests in %.2f s: %.2f requests/s",
        len(timings),
        elapsed_seconds,
        len(timings) / elapsed_seconds,
    )
    # Keep requested lengths inside context limits when comparing engines.
    requested_tokens = sum(timing.requested_output_tokens for timing in timings)
    logger.info(
        "Requested output budget: %d tokens (%.1f requested tokens/s)",
        requested_tokens,
        requested_tokens / elapsed_seconds,
    )
    return [asdict(timing) for timing in timings]


def read_qwen_trace(file_path, tokenizer, num_requests=None, shared_prefix=False):
    """Read trace records as synthetic prompts of the recorded lengths.

    With shared_prefix, every prompt is a prefix of one long synthetic text.
    """
    with open(file_path) as trace_file:
        records = [json.loads(line) for line in islice(trace_file, num_requests)]
    if not records:
        return []
    shared_token_ids = None
    if shared_prefix:
        longest_prompt = generate_random_prompt(
            tokenizer, max(record["input_length"] for record in records)
        )
        shared_token_ids = tokenizer.encode(longest_prompt, add_special_tokens=False)
    # Only arrival times and lengths come from the trace. Shared synthetic
    # prefixes create artificial cache locality.
    return [
        ScheduledRequest(
            record["timestamp"],
            (
                tokenizer.decode(shared_token_ids[: record["input_length"]])
                if shared_token_ids is not None
                else generate_random_prompt(tokenizer, record["input_length"])
            ),
            record["output_length"],
            record["input_length"],
        )
        for record in records
    ]


def scale_arrival_times(requests, scale):
    """Multiply arrival times relative to the first request. Values below one are faster."""
    first_arrival = min(request.timestamp for request in requests)
    return sorted(
        [
            ScheduledRequest(
                (request.timestamp - first_arrival) * scale,
                request.message,
                request.output_length,
                request.input_length,
            )
            for request in requests
        ],
        key=lambda request: request.timestamp,
    )


async def get_model_name(client) -> str:
    """Return the ID of the first model listed by the server."""
    async for model in client.models.list():
        return model.id
    raise ValueError("No models available")
