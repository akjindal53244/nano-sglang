"""Replay arrival times and lengths from a Qwen usage trace against a server on port 1919."""

from __future__ import annotations

import asyncio
import random
from pathlib import Path

from client import (  # benchmark/online/client.py
    get_model_name,
    read_qwen_trace,
    replay_requests,
    report_request_timings,
    scale_arrival_times,
)
from nanosgl.utils import init_logger
from openai import AsyncOpenAI
from transformers import AutoTokenizer

logger = init_logger(__name__)

TRACE_URL = "https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/refs/heads/main/qwen_traceA_blksz_16.jsonl"


def download_qwen_trace(url: str) -> str:
    """Download the trace beside this script on first use and return its path."""
    trace_path = Path(__file__).parent / "qwen_traceA_blksz_16.jsonl"
    if not trace_path.exists():
        import urllib.request

        logger.info(f"Downloading trace from {url} to {trace_path}...")
        urllib.request.urlretrieve(url, trace_path)
        logger.info("Download completed.")
    return str(trace_path)


async def main():
    """Replay the first 1000 trace requests at several time scales, fastest arrivals first."""
    random.seed(42)
    num_requests = 1000
    time_scales = [0.4, 0.5, 0.6, 0.7, 0.8, 1.6]
    async with AsyncOpenAI(base_url="http://127.0.0.1:1919/v1", api_key="dummy") as client:
        model_name = await get_model_name(client)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        requests = read_qwen_trace(
            download_qwen_trace(TRACE_URL), tokenizer, num_requests=num_requests, shared_prefix=True
        )
        logger.info(f"Start benchmarking with {num_requests} requests using model {model_name}...")
        for scale in time_scales:
            scaled_requests = scale_arrival_times(requests, scale)
            timings = await replay_requests(client, scaled_requests, model_name)
            report_request_timings(timings)
        logger.info("Benchmarking completed.")


if __name__ == "__main__":
    asyncio.run(main())
