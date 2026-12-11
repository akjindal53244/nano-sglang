# Parity reports

Each directory holds one model's reports from [tests/parity.py](../../tests/parity.py):

- `sglang.json`: the reference. SGLang's prompt IDs, its 32 greedy tokens, a
  log-probability for every position, its five likeliest tokens at the last 288
  positions of each sequence, and one free run that may end at a stop token.
- `nanosgl.json`: this engine on the same IDs, on one rank with eager decode.
- `nanosgl-graphs.json`: 128-token prefill chunks, every decode batch padded into a
  captured CUDA graph, and CPU/GPU overlap.
- `nanosgl-tp2.json`, `nanosgl-pp2.json`: the `graphs` settings with two
  tensor-parallel ranks or two pipeline stages. The ranks share one GPU over
  loopback; runs on several GPUs are not covered. The 30B model and
  `tiny-moe-norm` run TP and PP with the default settings.
- `broken-*.json`: this engine with one deliberate fault. The limits must reject it.
  `decode-rope-shift` rotates every decoded token one position too far; only a
  dense model's limits can see that. `no-topk-renorm` stops routed experts from
  renormalizing their top-k weights.

The `tiny-*` directories hold random-weight checkpoints from
[make_tiny_checkpoints.py](../../tests/make_tiny_checkpoints.py), compared with
Hugging Face Transformers (`hf.json`). They cover code that no small trained
checkpoint reaches: routed experts with and without top-k renormalization, the
Mistral decoder, and YaRN in float16.

`python tests/parity.py run` records the reports and rewrites the table below.
`pytest` checks that every healthy run passes, that every fault is caught, and that
this table and the README's match the reports. The README explains the columns.

<!-- parity:start -->
| Report | Prompt IDs equal | Log-prob error: median / max / decode max | Same top token | Top-5 log-prob difference: mean / max | KL: mean / max | Greedy identical | Stops agree | Result |
|---|---|---|---|---|---|---|---|---|
| `qwen3-0.6b/nanosgl.json` | 7/7 | 0.022 / 0.447 / 0.086 | 98.8% (largest flip 0.125) | 0.037 / 0.549 | 4.5e-04 / 1.5e-02 | 6/7 | 7/7 (4 at a stop token) | PASS |
| `qwen3-0.6b/nanosgl-graphs.json` | 7/7 | 0.022 / 0.447 / 0.142 | 97.9% (largest flip 0.250) | 0.040 / 1.033 | 5.2e-04 / 1.5e-02 | 6/7 | 7/7 (4 at a stop token) | PASS |
| `qwen3-0.6b/nanosgl-tp2.json` | 7/7 | 0.023 / 0.460 / 0.128 | 98.6% (largest flip 0.250) | 0.035 / 0.378 | 4.6e-04 / 1.9e-02 | 5/7 | 7/7 (4 at a stop token) | PASS |
| `qwen3-0.6b/nanosgl-pp2.json` | 7/7 | 0.022 / 0.447 / 0.142 | 97.9% (largest flip 0.250) | 0.040 / 1.033 | 5.2e-04 / 1.5e-02 | 6/7 | 7/7 (4 at a stop token) | PASS |
| `qwen3-0.6b/broken-decode-rope-shift.json` | 7/7 | 0.023 / 0.447 / 0.287 | 98.4% (largest flip 0.250) | 0.046 / 1.117 | 6.8e-04 / 2.9e-02 | 5/7 | 7/7 (4 at a stop token) | FAIL, as intended (decode_max) |
| `qwen2.5-0.5b/nanosgl.json` | 3/3 | 0.017 / 0.340 / 0.125 | 98.9% (largest flip 0.250) | 0.039 / 0.372 | 4.4e-04 / 5.2e-03 | 2/3 | 3/3 (1 at a stop token) | PASS |
| `llama-3.2-1b/nanosgl.json` | 3/3 | 0.021 / 0.303 / 0.098 | 96.0% (largest flip 0.250) | 0.029 / 0.290 | 2.8e-04 / 3.6e-03 | 2/3 | 3/3 (1 at a stop token) | PASS |
| `qwen3-30b-a3b/nanosgl.json` | 7/7 | 0.039 / 3.207 / 0.192 | 99.5% (largest flip 0.375) | 0.059 / 3.207 | 1.3e-03 / 1.0e-01 | 7/7 | 7/7 (2 at a stop token) | PASS |
| `qwen3-30b-a3b/nanosgl-tp2.json` | 7/7 | 0.039 / 2.384 / 0.161 | 99.6% (largest flip 0.375) | 0.069 / 2.334 | 1.8e-03 / 1.6e-01 | 5/7 | 7/7 (2 at a stop token) | PASS |
| `qwen3-30b-a3b/nanosgl-pp2.json` | 7/7 | 0.039 / 3.207 / 0.192 | 99.5% (largest flip 0.375) | 0.059 / 3.207 | 1.3e-03 / 1.0e-01 | 7/7 | 7/7 (2 at a stop token) | PASS |
| `qwen3-30b-a3b/broken-no-topk-renorm.json` | 7/7 | 0.658 / 11.820 / 11.820 | 85.9% (largest flip 21.875) | 1.846 / 20.666 | 3.2e-01 / 8.3e+00 | 0/7 | 7/7 (2 at a stop token) | FAIL, as intended (median, max, decode_max, flip_max, kl_mean, kl_max) |
| `tiny-moe/nanosgl.json` | 7/7 | 0.002 / 0.031 / 0.031 | 95.7% (largest flip 0.031) | 0.002 / 0.031 | 2.4e-09 / 4.5e-08 | 5/7 | 7/7 (0 at a stop token) | PASS |
| `tiny-moe-norm/nanosgl.json` | 7/7 | 0.002 / 0.094 / 0.047 | 97.9% (largest flip 0.070) | 0.003 / 0.086 | 4.7e-09 / 2.0e-07 | 3/7 | 7/7 (0 at a stop token) | PASS |
| `tiny-moe-norm/nanosgl-tp2.json` | 7/7 | 0.002 / 0.093 / 0.047 | 96.1% (largest flip 0.078) | 0.003 / 0.094 | 5.7e-09 / 2.3e-07 | 1/7 | 7/7 (0 at a stop token) | PASS |
| `tiny-moe-norm/nanosgl-pp2.json` | 7/7 | 0.002 / 0.094 / 0.047 | 97.9% (largest flip 0.070) | 0.003 / 0.086 | 4.7e-09 / 2.0e-07 | 3/7 | 7/7 (0 at a stop token) | PASS |
| `tiny-mistral/nanosgl.json` | 7/7 | 0.002 / 0.016 / 0.016 | 96.8% (largest flip 0.016) | 0.002 / 0.016 | 2.2e-09 / 1.4e-08 | 4/7 | 7/7 (0 at a stop token) | PASS |
| `tiny-yarn/nanosgl.json` | 7/7 | 0.017 / 0.168 / 0.139 | 98.9% (largest flip 0.086) | 0.020 / 0.202 | 8.3e-05 / 1.6e-03 | 6/7 | 7/7 (0 at a stop token) | PASS |

Limits, dense: `median` ≤ 0.06, `max` ≤ 0.75, `decode_max` ≤ 0.2, `flip_max` ≤ 0.5, `kl_mean` ≤ 0.001, `kl_max` ≤ 0.05, `prompt_id_mismatches` ≤ 0, `stop_mismatches` ≤ 0

Limits, moe: `median` ≤ 0.06, `max` ≤ 5.0, `decode_max` ≤ 0.6, `flip_max` ≤ 1.0, `kl_mean` ≤ 0.005, `kl_max` ≤ 0.5, `prompt_id_mismatches` ≤ 0, `stop_mismatches` ≤ 0
<!-- parity:end -->

A report also records its checkpoint revision, dtype, GPU, package versions, and
options. See the [validation workflow](../learning-guide.md#validation-workflow) for
how the limits were chosen and what they cannot see.
