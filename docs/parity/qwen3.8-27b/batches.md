# Qwen3.8-27B offline batches

One RTX PRO 6000 Blackwell, the [official BF16 weights](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0), PyTorch 2.14.1 with CUDA 13.2,
Transformers 5.19.0 and FLA 0.6.1. The [inputs](../inputs/) use `xhigh` thinking.
Both engines receive the same conversations in the same order. Transformers uses
the checkpoint processor and its standard `generate` call. nanosgl uses
`LLM(checkpoint)` with the default 2,048-token prefill budget. Both generate
freely and stop on EOS or the output limit.

## Speed

**Each pair is Transformers / nanosgl.** The [timing data](batch-speed.json)
includes times for every repetition, output IDs, settings and environment.
The timed region includes preparing the chats, decoding media, generating
and decoding the replies, and waiting for the GPU. Loading, warm-up and score
collection are outside the timer.

The first run repeats a 60-token KV-cache question and measures 33 generated
tokens per request. Each number uses three timed pairs after a full warm-up.
The one-token call estimates time to first token for the offline batch.
Subtracting it from the 33-token call estimates the cost of 32 decode steps.
The benchmark takes the median of those paired differences.

| Batch | One token (ms) | 33 tokens (s) | Total tok/s | Decode ms/step | Decode tok/s | Decode tok/s per request |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 53.2 / 50.6 | 1.440 / 1.444 | 22.9 / 22.9 | 43.33 / 43.54 | 23.1 / 23.0 | 23.08 / 22.97 |
| 8 | 98.4 / 94.2 | 1.633 / 1.616 | 161.6 / 163.4 | 47.96 / 47.55 | 166.8 / 168.2 | 20.85 / 21.03 |
| 32 | 338.5 / 326.6 | 2.162 / 1.962 | 488.3 / 538.2 | 57.01 / 51.12 | 561.3 / 626.0 | 17.54 / 19.56 |

```bash
python benchmark/offline/bench_qwen.py
```

The second run uses a pair of each input and measures the **full greedy replies**
through EOS. It is one timed pair per input, so small differences can be noise.
Both engines produced the same 1,194 tokens across 12 replies. The six batches
took 46.75 s in Transformers and 46.94 s in nanosgl, or
25.54 and 25.44 end-to-end tokens/s.

| Input | Tokens across both rows | One token (ms) | Through EOS (s) | Total tok/s | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| france | 44 | 60.7 / 56.7 | 1.023 / 1.062 | 43.00 / 41.42 | 43.64 / 41.76 |
| kv-cache | 112 | 58.9 / 54.9 | 2.581 / 2.614 | 43.39 / 42.84 | 43.61 / 42.98 |
| alice | 406 | 5962.8 / 5869.2 | 15.817 / 15.729 | 25.67 / 25.81 | 41.00 / 40.97 |
| mallard | 134 | 361.3 / 348.7 | 3.400 / 3.427 | 39.42 / 39.10 | 43.45 / 42.88 |
| border-collie | 260 | 4569.9 / 4543.2 | 10.692 / 10.896 | 24.32 / 23.86 | 42.14 / 40.61 |
| candy | 238 | 7550.5 / 7519.8 | 13.237 / 13.213 | 17.98 / 18.01 | 41.50 / 41.45 |

```bash
python benchmark/offline/bench_qwen.py --examples france kv-cache alice mallard border-collie candy \
  --batch-sizes 2 --max-new-tokens 8192 --repeats 1
```

## Exactness

A pass requires matching prompt IDs, every reasoning and answer token, stop,
length and final answer. At every scored position we check the target log
probability, ordered top five and all 248,320 log probabilities before sampling.
The mean and maximum full-vocabulary KL divergence were zero for every row.
See the [individual comparisons](batch-scores.json). The first three groups
and the batches of 8 and 32 ran with shared matrix operations throughout.

| Inputs | Replies passed | Scored | Exact log probs | Exact top five | Exact full rows | Max KL |
|---|---:|---:|---:|---:|---:|---:|
| Six greedy pairs | 12/12 | 75,230 | 75,230 | 75,230 | 75,230 | 0 |
| Six inputs × two rows × five seeds | 60/60 | 7,530 | 7,530 | 7,530 | 7,530 | 0 |
| France and KV caching together | 2/2 | 226 | 226 | 226 | 226 | 0 |
| KV caching, batch 1 | 1/1 | 115 | 115 | 115 | 115 | 0 |
| KV caching, batch 8 | 8/8 | 920 | 920 | 920 | 920 | 0 |
| KV caching, batch 32 | 32/32 | 3,680 | 3,680 | 3,680 | 3,680 | 0 |

Greedy runs score every real prompt target after the first token, including
visual placeholders, and every generated token through EOS. Temperature 1
runs score generated tokens only. The two requests in each sampled batch
finished at different lengths in all 30 batches. Padding after EOS contributes
no scores or generated tokens. All 50 sampled fixed answers matched their
expected values. The one-sentence KV explanation has no fixed answer.

| Input | Prompt tokens per row | Greedy tokens per row | Sampled tokens across 10 replies | Mean reasoning tokens in both engines |
|---|---:|---:|---:|---:|
| france | 79 | 22 | 873 | 83.3 |
| kv-cache | 60 | 56 | 844 | 47.9 |
| alice | 15162 | 203 | 2278 | 223.8 |
| mallard | 856 | 67 | 687 | 64.7 |
| border-collie | 8955 | 130 | 1148 | 108.8 |
| candy | 11912 | 119 | 1700 | 165.0 |

```bash
examples="france kv-cache alice mallard border-collie candy"
python tests/batch_parity.py --examples $examples --batch-sizes 2
python tests/batch_parity.py --examples $examples --batch-sizes 2 --temperature 1
python tests/batch_parity.py --mixed
python tests/batch_parity.py --examples kv-cache --batch-sizes 1 8 32
```

Open each printed `report.html`. Every run keeps a timestamped JSON summary
and per-request traces. The sampled check ran before the CPU video optimization.
The three media inputs produced identical token IDs, grids and patch tensors
before and after that change, and matched the Transformers processor. The
greedy runs and timings include the optimization.

## Why batch shape matters

Transformers generated 33 tokens for France alone and 22 for each copy in
a pair. nanosgl reproduced both. BF16 reductions and the order of random
draws can depend on batch shape. Compare like-sized groups with the same
padding. Read [the two-row example](../../learning-guide.md#why-can-a-neighbor-change-my-answer)
for details on masks, shared matrix operations and private state.

These measurements cover the offline API on one GPU. The engines share
preprocessing, vision, position construction, FLA, PyTorch SDPA, sampling
primitives and scoring. Continuous arrivals over HTTP, mixed long prompts,
multi-GPU execution and experimental FlashInfer decode have different
execution paths. See the [single-request and SGLang results](../README.md).
