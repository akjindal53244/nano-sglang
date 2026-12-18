# Benchmarks

Run these scripts from the repository root in the same `.venv` as nanosgl.
The [installation steps](../README.md#run-it) include the benchmark dependencies.
Check the outputs before comparing speed. The [test guide](../tests/README.md)
covers scheduler checks and [Qwen3.8 parity](../README.md#qwen38-27b-parity).

## Qwen3.8-27B vs Transformers

Use one idle GPU that fits the BF16 checkpoint and the batch. The default run
submits 1, 8 and 32 copies of the 60-token KV-cache prompt. Even 32 copies
fit the default 2,048-token prefill budget. Run the longer text, image and
video prompts at batch size 1 first. Their inputs alone reach 15,162 tokens
per request, so a large batch can run out of memory.

```bash
# Measure decode speed over 32 steps after the first token.
python benchmark/offline/bench_qwen.py

# Time all six chats through EOS or a 1,024-token cap.
python benchmark/offline/bench_qwen.py \
  --examples france kv-cache alice mallard border-collie candy \
  --batch-sizes 1 --max-new-tokens 1024 --repeats 3

# Check the same prompts through EOS. The exact gate rejects truncated replies.
python tests/run_parity.py --examples kv-cache --batch-sizes 1 8 32
```

[The benchmark](offline/bench_qwen.py) loads the same pinned checkpoint in
two separate processes, one at a time. Transformers uses
`AutoModelForMultimodalLM.from_pretrained(..., device_map="auto")` and
`generate(do_sample=False)`. nanosgl uses `LLM(checkpoint).chat` with its
default engine settings and greedy sampling. Both receive the same
[chat turns](../tests/replay/inputs.py) with `xhigh` thinking. Each timed
call includes chat preparation, media processing, generation, detokenization
and CUDA synchronization. Both engines warm up on the full token budget for
each batch shape. A temporary hook checks whether nanosgl split the batch or
clipped the budget. Loading, warm-up and this check are outside the timer.

| Column | How to read it |
| --- | --- |
| One token ms | Median latency to finish a one-token batch. This estimates time to first token for an offline batch. |
| Elapsed s | Median time to finish the longer batch. |
| Total tok/s | Generated tokens across all requests divided by median elapsed time. |
| vs HF | nanosgl total tok/s divided by Transformers total tok/s. A ratio above 1 means higher throughput. |
| Decode tok/s | Tokens after the first per request divided by the median of paired time differences. Each pair runs one token, then up to the requested budget. |
| Same IDs | Number of replies whose delivered token IDs match Transformers exactly. |

For example, if all eight requests generate 33 tokens each, total throughput
uses 264 tokens. The decode estimate uses 256, since the prefill of each
request produced its first token.

Token counts include reasoning and a stopping EOS, excluding any trailing
padding. ID comparisons omit EOS because `LLM.chat` removes it. A mismatch
returns exit code 1 after saving the report. Check the replies before comparing
speeds, since shorter answers can finish sooner. The timing script collects
no model scores. Use the separate parity command above for log probabilities
and KL divergence.

Each run saves raw times, token IDs, mismatched row indices, decode latency
per step and environment details in
`.parity/benchmarks/<UTC timestamp>/results.json`. A dash or `null` means
the batch stopped immediately or the time difference was too small to measure.
Repeating a prompt isolates batch size. Mixed prompts, continuous arrivals
and streaming latency are separate workloads.

## Other offline workloads

The workloads below use Qwen3-30B-A3B so you can measure prefix reuse.
Record the model’s smoke test and environment before measuring throughput.

```bash
python tests/smoke.py --model Qwen/Qwen3-30B-A3B --report /tmp/nanosgl-moe.json
```

```bash
python benchmark/offline/bench.py
python benchmark/offline/bench_wildchat.py
```

`bench.py` generates synthetic token IDs. `bench_wildchat.py` downloads the
first WildChat-4.8M Parquet shard and selects English/Chinese prompts. Review the
constants in each script to choose request counts and lengths. Throughput counts
returned output IDs and excludes a stopping EOS. Warmup is outside
the timed region. The WildChat run can reuse its warmup prompt’s prefix.

## Online workloads

In the first terminal, start a server on port 1919. The Qwen trace client
uses synthetic shared prefixes, so this example disables prefix reuse.

```bash
python -m nanosgl --model Qwen/Qwen3-30B-A3B --cache naive
```

In a second terminal, activate the same environment. Run the synthetic batch
or the longer trace replay after the server is ready.

```bash
source .venv/bin/activate
python benchmark/online/bench_simple.py
python benchmark/online/bench_qwen.py
```

Both clients use [client.py](online/client.py). Start with `benchmark_request`
to see where timing begins and how the first text is detected. The synthetic
benchmark uses `benchmark_batch` to send all requests at once. `bench_qwen.py`
downloads Qwen's anonymous usage trace and calls `replay_requests` to reproduce
the arrival times and requested lengths.
It creates synthetic text, so chat-template overhead and tokenization can change
actual input lengths. To study radix caching, restart the server with
`--cache radix` and set `shared_prefix=False` in [bench_qwen.py](online/bench_qwen.py)
to avoid artificial cache hits.

The client clock starts **before** awaiting response headers. Results report
time to first nonempty text, full request latency, requests/s, and requested
output-budget tokens/s. SSE events are text/control chunks, not a reliable count
of generated tokens. Budget throughput assumes requests complete their budgets;
context clipping or an error invalidates that assumption. These scripts do not
establish parity or reproduce any published benchmark chart.

## Custom kernel measurement

```bash
python benchmark/kernel/store.py
```

The script checks the Triton KV store against PyTorch indexing, then times both
inside CUDA graphs, as decode runs them. Kernel timings omit model scheduling,
HTTP overhead, and startup/JIT compilation.
