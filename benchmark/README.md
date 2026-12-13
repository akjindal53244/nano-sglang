# Benchmarks

Run these scripts from the repository root in the same `.venv` as nanosgl.
The [installation steps](../README.md#run-it) include the benchmark dependencies.
Check the outputs before comparing speed. The [test guide](../tests/README.md)
covers scheduler checks and [Qwen3.8 parity](../README.md#qwen38-27b-parity).
The workloads below use Qwen3-30B-A3B so you can measure prefix reuse.
Record the model’s smoke test and environment before measuring throughput.

```bash
python tests/smoke.py --model Qwen/Qwen3-30B-A3B --report /tmp/nanosgl-moe.json
```

## Offline workloads

```bash
python benchmark/offline/bench.py
python benchmark/offline/bench_wildchat.py
```

The first generates synthetic token IDs. The second downloads the
first WildChat-4.8M Parquet shard and selects English/Chinese prompts. Review the
constants in each script to choose request counts and lengths. Throughput counts
returned output IDs; EOS that terminates generation is excluded. Warmup is outside
the timed region; the WildChat run can reuse its warmup prompt's prefix.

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
