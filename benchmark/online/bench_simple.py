"""Time a concurrent synthetic chat batch against a server on port 1919."""

import asyncio
import random

from client import (  # benchmark/online/client.py
    benchmark_batch,
    benchmark_request,
    generate_random_prompt,
    get_model_name,
    report_request_timings,
)
from openai import AsyncOpenAI
from transformers import AutoTokenizer


async def main():
    """Send 64 random prompts at once and report time to first text and request latency."""
    random.seed(42)
    batch_size, max_input_tokens, max_output_tokens = 64, 8192, 1024
    async with AsyncOpenAI(base_url="http://127.0.0.1:1919/v1", api_key="dummy") as client:
        model_name = await get_model_name(client)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        await benchmark_request(client, "hello", 2, model_name)  # Connection check and warmup.
        prompts = [
            generate_random_prompt(tokenizer, random.randint(1, max_input_tokens))
            for _ in range(batch_size)
        ]
        output_budgets = [random.randint(16, max_output_tokens) for _ in prompts]
        timings = await benchmark_batch(client, prompts, output_budgets, model_name)
        report_request_timings(timings)


if __name__ == "__main__":
    asyncio.run(main())
