"""Offline throughput on English/Chinese prompts from the first WildChat shard."""

import shutil
import time
import urllib.request
from itertools import islice
from pathlib import Path

import pyarrow.parquet as parquet
from nanosgl.core import SamplingParams
from nanosgl.llm import LLM

SHARD_FILENAME = "train-00000-of-00086.parquet"
SHARD_URL = (
    "https://huggingface.co/datasets/allenai/WildChat-4.8M/resolve/main/data/" + SHARD_FILENAME
)


def iter_wildchat_prompts(tokenizer):
    """Yield chat-template token IDs for usable first user turns, downloading the shard once."""
    shard_path = Path(__file__).parent / SHARD_FILENAME
    if not shard_path.exists():
        print(f"Downloading {SHARD_URL}")
        with (
            urllib.request.urlopen(SHARD_URL, timeout=300) as response,
            shard_path.open("wb") as output,
        ):
            shutil.copyfileobj(response, output)
    shard = parquet.ParquetFile(shard_path)
    for batch in shard.iter_batches(batch_size=256, columns=["conversation"]):
        for conversation in batch.to_pydict()["conversation"]:
            first_user_turn = next(
                (turn for turn in conversation or [] if turn.get("role") == "user"), None
            )
            if not first_user_turn or first_user_turn.get("language") not in {"English", "Chinese"}:
                continue
            text = (first_user_turn.get("content") or "").strip()
            if not text or first_user_turn.get("redacted") or first_user_turn.get("toxic"):
                continue
            yield tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
            )


def print_length_statistics(label, token_counts):
    """Print the minimum, p50/p90/p99, and maximum of a list of token counts."""
    counts = sorted(token_counts)
    percentiles = [
        counts[min(int(len(counts) * quantile), len(counts) - 1)] for quantile in (0.5, 0.9, 0.99)
    ]
    print(f"{label}: min={counts[0]}, p50/p90/p99={percentiles}, max={counts[-1]}")


def main():
    """Generate for 256 WildChat prompts and print token counts and throughput."""
    num_requests, max_output_tokens = 256, 4096
    with LLM("Qwen/Qwen3-30B-A3B") as llm:
        prompts = list(islice(iter_wildchat_prompts(llm.tokenizer), num_requests))
        if not prompts:
            raise ValueError("No matching prompts in the shard")
        sampling_params = SamplingParams(temperature=0.6, max_tokens=max_output_tokens)
        warmup_reply = llm.generate(prompts[:1], sampling_params)[0]
        print("Warmup:", warmup_reply["text"][:200])
        start_time = time.perf_counter()
        results = llm.generate(prompts, sampling_params)
        elapsed_seconds = time.perf_counter() - start_time
    output_lengths = [len(result["token_ids"]) for result in results]
    print_length_statistics("Input tokens", [len(prompt) for prompt in prompts])
    print_length_statistics("Output tokens", output_lengths)
    output_tokens = sum(output_lengths)
    print(
        f"{len(results)} requests, {output_tokens} output tokens, {elapsed_seconds:.2f} s, "
        f"{output_tokens / elapsed_seconds:.2f} tokens/s"
    )


if __name__ == "__main__":
    main()
