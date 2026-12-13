"""Measure offline throughput for the synthetic workload defined below.

Adapted from https://github.com/GeeeekExplorer/nano-vllm/blob/main/bench.py
"""

import random
import time

from nanosgl.core import SamplingParams
from nanosgl.llm import LLM


def main():
    """Generate for 256 random prompts of random lengths, and print output tokens per second."""
    random.seed(0)
    num_requests, max_input_tokens, max_output_tokens = 256, 1024, 1024
    prompts = [
        [random.randint(0, 10000) for _ in range(random.randint(100, max_input_tokens))]
        for _ in range(num_requests)
    ]
    sampling_params = [
        SamplingParams(
            temperature=0.6, ignore_eos=True, max_tokens=random.randint(100, max_output_tokens)
        )
        for _ in prompts
    ]
    with LLM(
        "Qwen/Qwen3-30B-A3B",
        max_seq_len_override=4096,
        max_extend_tokens=16384,
        page_size=256,
    ) as llm:
        llm.generate([[1, 2, 3]], SamplingParams(max_tokens=2))  # Exclude JIT from timing.
        start_time = time.perf_counter()
        results = llm.generate(prompts, sampling_params)
        elapsed_seconds = time.perf_counter() - start_time
    output_tokens = sum(len(result["token_ids"]) for result in results)
    print(
        f"Output: {output_tokens} tokens, {elapsed_seconds:.2f} s, "
        f"{output_tokens / elapsed_seconds:.2f} tokens/s"
    )


if __name__ == "__main__":
    main()
