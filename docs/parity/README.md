# Parity reports

Start with the [Qwen3.8-27B results](../../README.md#qwen38-27b-parity) and
[the text, pictures, videos and chat messages](inputs/) the scripts read.
From the repository root, recompute the summary tables with Python 3.10+
and no model download. The command reads the [saved reports](qwen3.8-27b/).
It prints the measured failures too.

```bash
python tests/parity.py summary
```

With the [root environment](../../README.md#run-it) active, check the reports
and README on CPU, or select a GPU experiment below. The CPU tests verify
the recorded outcomes, including the failed FA2 comparison.

```bash
python -m pytest -q tests/test_parity.py tests/test_multimodal_parity.py \
    -k 'published_qwen_summary or published_qwen_replays or published_visual_replays'
```

| Fresh run | What it measures |
|---|---|
| [Default BF16](#default-bf16-reference) | Whole-prompt Transformers versus Nano's default scheduler |
| [Tiny or 27B text](#qwen38-text-decoder) | Standard prompts, eager and paged decode, optional deliberate faults |
| [Long text](#why-v0-defaults-to-eager-sdpa) | 512 cached steps on each of two retrieval prompts |
| [Transformers only](#isolating-step-377-in-transformers) | Change one setting at a time at the largest 8K discrepancy |
| [FP32 check](#checking-the-decoder-in-fp32) | Compare Nano's cached decode with a full causal Transformers pass |
| [Images and video](#image-and-video-replays) | Tokenization, pixels, positions and scores for seven visual chats |
| [SGLang](#independent-sglang-decode-check) | Text continuation scores in a separate Docker container |

## Default BF16 reference

Start with [defaults.py](../../tests/defaults.py). It loads
`Qwen3_5ForConditionalGeneration.from_pretrained(model, revision=revision)`
and lets Transformers 5.19.0 select the dtype, attention implementation and
cache. It chose BF16 and SDPA. The model reads the whole prompt in one
forward pass. The only output restriction, `logits_to_keep=1`, projects
the last row for next-token scoring. Each following call consumes one
token with the model's returned cache. The HF run finishes before the
script imports Nano.

Nano runs with `LLM(path)`, including automatic KV sizing, overlap, eager
SDPA and a 2,048-token prefill budget. The [report](qwen3.8-27b/defaults.json)
uses the published IDs for seven standard and two long prompts. Each model
scores the same continuation, even when it would choose another token.
This tests raw scores before any sampling policy. Default stochastic
generation and visual preprocessing are outside this test. The SGLang
column uses the [configured replay](#independent-sglang-decode-check).

```bash
out=$(mktemp -d)
python tests/defaults.py --out "$out/defaults.json"
python tests/defaults.py --nano-max-extend-tokens 8192 --out "$out/nano-8192.json"
```

**Change only Nano's prefill budget.** With 2,048 tokens, three of the
512 cached steps on the 8K prompt exceeded 0.20 nats. With 8,192, all
nine prompts fit in a single prefill apiece. [Nano and HF](qwen3.8-27b/nano-8192.json)
then agreed to six decimals on all 1,241 cached scores. CI checks that the
HF scores are identical across both files. The CLI equivalent is
`--max-prefill-length 8192` and the Python option is `max_extend_tokens=8192`.
Larger batches require more working memory. Longer prompts and concurrent
requests can still change how the scheduler splits the work.

The remaining experiments change a setting to isolate its effect. The old
2,048-token HF long replay and the visual comparisons are **matched-schedule
controls**. Their exact matches do not count toward default BF16 parity.

## Image and video replays

On one RTX PRO 6000 Blackwell, Nano and Transformers 5.19.0 ran the same
BF16 Qwen3.8-27B checkpoint and eager SDPA. [The visual reports](qwen3.8-27b/multimodal/)
record pixel and grid fingerprints, rotary coordinates, offsets, token IDs,
target log-probabilities, top-five predictions, greedy tokens and stops.
The positions are stored as SHA-256 digests. The [controlled cases](inputs/media/cases.json)
include identical IDs with different pixels, two aspect ratios in one turn,
a four-frame video and a mixed turn. The [natural cases](inputs/media/natural.json)
use the original JPEG and a 35.875-second rover MP4. HF uses its PyAV loader
and the same 8,192-patch budget as Nano.

| Inputs | HF prefill | Nano prefill | Scored targets | Median / max / decode max error (nats) | Greedy and stops | Dense limits |
|---|---|---|---:|---|---|---|
| Five controlled | Whole | Whole | 665 | 0.000 / 0.000 / 0.000 | 5/5 | Pass |
| Five controlled | 17 | 17 | 665 | 0.000 / 0.000 / 0.000 | 5/5 | Pass |
| Five controlled | Whole | 17 | 665 | 0.124 / 13.844 / 0.127 | 5/5 | **Fail** |
| Photo and video | 2,048 | 2,048 | 2,937 | 0.000 / 0.000 / 0.000 | 2/2 | Pass |

For each input the engines score every prompt target plus 16 forced tokens.
The last prompt row predicts the first generated token. The next 15 rows
exercise cached decode, even if the model would normally stop earlier. Nano
also generates freely with the prompts batched together. HF runs them
individually. Greedy agreement here covers the output through EOS or the
16-token budget. Answer quality needs a separate evaluation.

**Why compare at the same chunk size?** Changing the shape of a BF16
operation can change the answer before the first chunk boundary. Splitting
HF itself into 17-token chunks produces the same 13.844-nat maximum as
the failed row. Nano matches the split HF scores exactly. The limits stay
unchanged. The [CPU test](../../tests/test_qwen_model.py) independently
checks every logit across irregular splits using FP32.

Two changes mattered during debugging. Building the vision RoPE frequencies
on CUDA changed two FP32 entries relative to HF's CPU initialization.
The difference reached the first attention layer and grew through the
vision tower. Separately, one wide gate/up projection changed BF16 rounding
in the first decoder MLP for a 17-token chunk. V0 builds the vision tower
on CPU and preserves HF's two projection shapes.

Recheck the reports from the repo root. The last command intentionally
returns a failure for the cross-schedule comparison.

```bash
python -m pytest -q tests/test_multimodal_parity.py
d=docs/parity/qwen3.8-27b/multimodal
python tests/parity.py compare "$d/hf.json" "$d/nanosgl.json"
python tests/parity.py compare "$d/hf-17.json" "$d/nanosgl-17.json"
python tests/parity.py compare "$d/hf-natural.json" "$d/nanosgl-natural.json"
python tests/parity.py compare "$d/hf.json" "$d/hf-17.json" "$d/nanosgl-17.json"
```

For a fresh 27B run, [multimodal.py](../../tests/multimodal.py) loads one
engine at a time. Each `nano` command also compares its output with HF.
The first pair uses five controlled chats. The second uses the mallard
photo and rover MP4, with matching 2,048-token chunks.

```bash
out=$(mktemp -d)
python tests/multimodal.py hf --out "$out/hf.json"
python tests/multimodal.py nano --reference "$out/hf.json" --out "$out/nano.json"
python tests/multimodal.py hf --natural --chunk 2048 --out "$out/hf-natural.json"
python tests/multimodal.py nano --natural --chunk 2048 \
    --reference "$out/hf-natural.json" --out "$out/nano-natural.json"
```

## Qwen3.8 text decoder

What happens if we split a prompt halfway through? To test the answer, give
both engines the same next token at every step. Otherwise a single near-tie
can send them down different paths, and the next score answers a different
question. The [five-token walkthrough](../learning-guide.md#follow-five-tokens-through-qwen38)
explains what must survive each split.

We ran [Qwen3.8-27B](qwen3.8-27b/) at revision
`37561816e66b5b9153b1b64c10968c18c1e6f4a0` and a [four-layer fixture](tiny-qwen3-5/)
on one RTX PRO 6000 Blackwell (SM120, 96 GB). Transformers 5.19.0 used
`Qwen3_5ForConditionalGeneration` with SDPA and a live cache. Both engines
used PyTorch 2.9.1+cu128, BF16 weights, FP32 recurrent matrices and
`fla-core` 0.5.1. Nano used PyTorch convolution and SDPA for prompt attention.
Eager runs also used SDPA for decode. The combined runs used FlashInfer
0.7.2.post1 FA2 for paged decode. The shared operations make
this a test of how the pieces fit together. [Independent arithmetic and state
tests](../../tests/test_gdn.py) check the delta rule separately.

The version 4 files record raw checkpoint log-probabilities to six decimals.
For free generation both engines mask the five vision control tokens and
unassigned vocabulary rows. We score the full vocabulary before masking.
Each standard case scores
every prompt target and 32 forced tokens, including one deliberately unlikely
final target in the first case. The first generated token comes from prefill,
so 31 scores per case exercise cached decode. A separate stop check replays
up to 64 reference tokens. All rows below agree on prompt IDs and stop outcomes
for all seven cases. The 27B run covers 3,225 scores. Greedy counts exact
32-token matches in free generation.

| Model | Reference | Run | Median / max / decode max error (nats) | Greedy | Dense limits |
|---|---|---|---|---|---|
| Tiny | HF | Nano eager | 0.000 / 0.000 / 0.000 | 5/7 | Pass |
| Tiny | HF | Nano combined, 17 | 0.002 / 0.018 / 0.012 | 2/7 | Pass |
| 27B | HF | Nano eager | 0.000 / 0.000 / 0.000 | 6/7 | Pass |
| 27B | HF | Nano combined, 2,048 | 0.000 / 0.267 / 0.116 | 6/7 | Pass |
| 27B | Nano eager | Nano combined, 2,048 | 0.000 / 0.267 / 0.116 | 7/7 | Pass |
| 27B | HF, 512 | Nano combined, 512 | 0.000 / 0.116 / 0.116 | 6/7 | Pass |
| 27B | HF | Nano combined, 512 | 0.004 / 5.017 / 0.116 | 6/7 | **Fail** |
| 27B | HF | HF, 512 | 0.000 / 5.017 / 0.033 | 7/7 | **Fail** |

HF and Nano eager process each scored prompt in one call unless a chunk size
is shown. Combined runs use the indicated prefill budget, decode graphs for
batch sizes 4 and 8, and overlap. The [dense limits](../../tests/parity.py)
are 0.06 / 0.75 / 0.20 nats, a largest top-token flip of 0.5 and mean / max
KL lower bounds of 0.001 / 0.05. The median omits positions where both
engines give the target over 95% probability. The maximum includes them.

**Why keep the two failures?** On the 2,743-token retrieval prompt, the
largest change is at score index 161, before the first 512-token boundary.
Transformers alone reproduces it when the prefill shape changes. With the same
512-token schedule, Nano and HF agree on all 2,743 prefill scores for this
prompt, including the first generated token. This isolates a sensitivity to
execution shape. It leaves the source of the rounding difference open. The
original limit still applies. These runs establish neither invariance across
chunk sizes nor long-context parity.

Recheck the published 27B reports on CPU. The last command deliberately
compares different prefill schedules and should exit with status 1.

```bash
reports=docs/parity/qwen3.8-27b
python tests/parity.py compare "$reports/hf.json" "$reports/nanosgl.json" "$reports/nanosgl-combined.json"
python tests/parity.py compare "$reports/hf-long.json" "$reports/nanosgl-long.json"
python tests/parity.py compare "$reports/hf-512.json" "$reports/nanosgl-512.json"
python tests/parity.py compare "$reports/hf.json" "$reports/hf-512.json" "$reports/nanosgl-512.json"
```

On GPU, choose a locally generated four-layer fixture or the pinned 27B
checkpoint. Each run creates a new directory under `.parity/`, prints its
path and compares both Nano configurations against a fresh HF reference.
Use the explicit model name. A bare `run` refreshes the earlier models.

```bash
python tests/parity.py run tiny-qwen3-5 --faults
python tests/parity.py run qwen3.8-27b
```

The tiny controls each change one operation. They catch a SiLU full-attention
gate, a missing Gemma offset, rotating every coordinate and erased convolution
history. We also ran the tiny model with two ranks on the same GPU. With the
same 2,774-token prefill budget, PP=2 repeated the single-rank scores and greedy
tokens exactly. TP=2 passed with a maximum error of 0.016 nats against HF.

To study another chunk size, use `dump --engine hf --hf-prefill-length N`
and the same `max_extend_tokens` in the Nano dump. Compare manifests before
interpreting scores. The SGLang comparison below covers forced continuations.
We have no 27B vLLM or physical multi-GPU results.

### Why V0 defaults to eager SDPA

Thirty-one decode steps can miss a problem that takes hundreds of steps to
appear. The longer check asks for a fact near the beginning of each of two
prompts, exactly 4,096 and 8,192 tokens long. Both engines process 2,048 tokens
per chunk. The final prompt row predicts the first target, then **512 cached
steps** predict the rest. One sequence encounters a stop token along the way.
The scoring pass continues through it so both histories stay the same.

| 27B against cached HF | Prefill max | Decode max | Greedy | Dense limits |
|---|---|---|---|---|
| SDPA with overlap | 0.000 | 0.000 | 0/2 | Pass |
| FA2 with graphs and overlap | 0.000 | 2.063 | 0/2 | **Fail** |

With SDPA, all 13,312 forced scores and both stop checks agreed exactly.
The free run batches the two prompts together in Nano, while HF generates
one at a time. The first different choices occurred at tokens 280 and 378
(counting from one). Adding `"max_running_req":1` to Nano's eager options
below restored both greedy replies and retained all 13,312 matching scores.
HF still used the diagnostic 2,048-token schedule for this control.

For 8K, cached step 377 predicts continuation token 378. HF gave that token
a log probability of −0.895 and Nano FA2 gave it −2.958. The absolute gap fell
to 0.398 at the next step. Only three of 512 cached steps exceeded 0.20 nats
on this prompt, and two on the 4K prompt. A single large miss still fails the
gate. Paged decode remains opt-in.

**Does graph replay explain it?** With one request and no padding, eager
FA2 and a one-row CUDA graph agreed on all 1,026 continuation scores. Both
scored the space at −12.188276. Padding the batch to four changed it to
−2.958270. With that padding, passing `disable_split_kv=True` to the
tensor-core planner gave −14.250428. Using CUDA cores instead of tensor
cores with normal planning gave −15.062646. [FlashInfer #5107](https://github.com/flashinfer-ai/flashinfer/issues/5107)
describes how rounding partial results can affect split attention. Our
results also depend on batch shape, which changes the projection GEMMs too.
Disabling the split alone did not recover the HF score.

Reproduce the comparison in a fresh output directory. The last comparison
returns a failing status for the experimental path.

```bash
model=Qwen/Qwen3.8-27B
out=$(mktemp -d)
python tests/parity.py dump --engine hf --model "$model" --long --hf-prefill-length 2048 \
    --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --out "$out/hf.json"
python tests/parity.py dump --engine nanosgl --model "$model" --reference "$out/hf.json" \
    --options '{"max_extend_tokens":2048,"overlap":true}' --out "$out/sdpa.json"
python tests/parity.py compare "$out/hf.json" "$out/sdpa.json"
python tests/parity.py dump --engine nanosgl --model "$model" --reference "$out/hf.json" \
    --options '{"max_extend_tokens":2048,"overlap":true,"cuda_graph_bs":[4,8]}' --out "$out/graphs.json"
python tests/parity.py compare "$out/hf.json" "$out/graphs.json"
```

### Isolating step 377 in Transformers

The 8K replay reaches `31 has code 5321.` before the disputed prediction.
Token 220 is a single space. Token 5561 is `" Item"`, including a leading
space. The 2,048-token HF control picks 220 and then 5561, producing two spaces.
Whole-prompt HF picks 5561 directly.
Comparing text after normalizing whitespace would hide the difference.

[This standalone experiment](../../tests/hf_decode.py) loads the pinned BF16
model in Transformers 5.19.0. Each run starts with an empty cache, reads the
same 8,192 prompt IDs, then feeds back the same 377 continuation IDs one at
a time. Only the prefill chunk size or the PyTorch SDPA kernel changes.

```bash
python tests/hf_decode.py
```

| Prefill chunk | Decode attention in Transformers | Log probability of token 220 | Top ID |
|---:|---|---:|---:|
| 2,048 | Automatic kernel selection | -0.895382 | 220 |
| 8,192 | Automatic kernel selection | -2.416034 | 5561 |
| 2,048 | Math kernel at step 377, layer 15 only | -8.069941 | 5561 |
| 2,048 | Math kernel at step 377 only | -2.277681 | 5561 |
| 2,048 | Math kernel from step 1 | -16.437651 | 5561 |

**How a small rounding change becomes a large score change.** The layer 15
run copies the cache just before step 377. All previous tokens, K/V and
recurrent matrices are identical. On the same queries, keys and values at
this layer, we also computed attention in FP64 and rounded once to BF16.
Of 6,144 output elements, 374 differed from that reference under automatic
SDPA and one differed under math SDPA. Changing only this attention output
flipped the final prediction after the remaining 48 layers. Even replacing
just head 11 moved the space to −4.886489. Accumulated cache drift is
unnecessary to produce the flip.

[PyTorch documents](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html)
how fused kernels and math SDPA round differently. For example, the
[FlashAttention kernel](https://github.com/Dao-AILab/flash-attention/blob/979702c87a8713a8e0a5e9fee122b90d2ef13be5/csrc/flash_attn/src/flash_fwd_kernel.h#L916-L927)
casts attention weights before multiplying by V. Math SDPA keeps FP32
intermediates. Switching throughout decode moved the score by **15.542269
nats** inside Transformers. Nano with the same math kernel reproduced all
469 scores tested through step 468 to six decimals. This establishes a
numerical mechanism for the spike. It does not identify a Transformers defect
or assign every difference between packages to a single operation.

### Checking the decoder in FP32

Use BF16 for normal inference. To investigate a discrepancy, ask whether
two independent ways of computing the same scores converge at higher
precision. [This check](../../tests/precision.py) uses the original BF16
checkpoint and the same 4K and 8K token histories.

* Transformers computes the whole sequence at once with causal math SDPA
  and its PyTorch chunkwise delta rule. It has no decode cache.
* Nano processes 2,048-token chunks, then 512 cached steps per prompt,
  using eager SDPA and the explicit [delta rule](../../python/nanosgl/gdn.py).
  The decoder uses FP32 activations, convolution history, KV and logits.
  Each block's weights expand to FP32 only while it runs. This fits the
  96 GB card but makes generation slower. The vision encoder stays BF16.

The [saved scores](qwen3.8-27b/fp32.json) cover all 1,024 cached steps,
including all five BF16 misses. The largest absolute difference between
the six-decimal scores was **0.001037 nats**. Here are the same five
positions from the [SGLang comparison](#independent-sglang-decode-check).

| Prompt tokens | Cached step | HF FP32 | Nano FP32 |
|---:|---:|---:|---:|
| 4,096 | 204 | -0.134892 | -0.134928 |
| 4,096 | 512 | -38.566563 | -38.566200 |
| 8,192 | 377 | -11.780136 | -11.779584 |
| 8,192 | 378 | -0.373670 | -0.373615 |
| 8,192 | 468 | -1.242208 | -1.241171 |

At step 377 the higher-precision calculations agree closely with each
other and sit between the HF and SGLang BF16 scores. Repeating HF with the sequential
delta rule and math attention computed in query tiles also put the space
at −11.780075. The reference measures fixed-history text scores. It makes
no claim about free generation or FP32 SGLang.

```bash
python tests/precision.py --out "$(mktemp -d)/fp32.json"
python -m nanosgl --model Qwen/Qwen3.8-27B --shell --no-thinking --fp32-decoder
```

For the Python API use `LLM("Qwen/Qwen3.8-27B", fp32_decoder=True)`. Leave
CUDA graphs disabled in this mode.

### Independent SGLang decode check

[SGLang 0.5.23](qwen3.8-27b/sglang-decode.json) read the exact same prompt IDs
and forced continuations on the same RTX PRO 6000. The [adapter](../../tests/sglang_decode.py)
records the raw target log probability **before** forcing that token. Entry zero
comes from prefill. Entries one onward measure cached decode. We checked the
continuation scores only. This experiment does not measure free generation,
all prompt rows, or visual parity with SGLang.

The [primary comparison](../../README.md#qwen38-27b-parity) uses whole
prompts in HF and the default Nano scheduler. The table lists every cached
step where **any pair** differed by more than 0.20 nats. Each entry is the
raw log probability of the same target given identical preceding IDs.

| Prompt tokens | Cached step | Target ID | HF default | Nano default | SGLang |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 204 | 248046 | -0.102104 | -0.113943 | -0.329459 |
| 4,096 | 512 | 125 | -38.625000 | -38.718750 | -38.437500 |
| 8,192 | 377 | 220 | -2.416034 | -0.895382 | -17.000164 |
| 8,192 | 378 | 5561 | -0.897548 | -0.641231 | -0.869996 |
| 8,192 | 468 | 23 | -0.959949 | -0.413663 | -1.751838 |

On 4K, step 204 is the first stop token. Step 512 deliberately scores an
unlikely token after that stop. On 8K, all three misses precede any stop.
Step 377 predicts continuation token 378. Nano FA2 scored it at −2.958270,
also outside the limit. The two SGLang runs agreed on all 1,026 long
continuation scores to six decimals.

**Check the scorer.** The adapter repeats the 8K run, forces only the first
377 tokens, then leaves the next logits untouched. SGLang's own
`token_ids_logprob=[220]` returned −17.000164 for the space and greedy
decoding chose 5561. This rules out the forcing hook and a one-token shift
as explanations for the large gap.

SGLang used FlashInfer 0.7.2
for attention, Triton GDN and FP32 state under PyTorch 2.14.1+cu130. It used
2,048-token chunks, eager execution and one request at a time.

**Change just decode attention.** In a separate diagnostic copy of SGLang,
we gathered the same KV pages in sequence order and replaced the FlashInfer
decode call with PyTorch SDPA. Prefill, GDN, the model and input IDs stayed
fixed. These runs are separate from the stock SGLang report above.

| Decode attention in SGLang | Step 377 log probability of the space |
|---|---:|
| FlashInfer, unmodified | −17.000164 |
| Automatic SDPA at step 377 only | −15.812618 |
| Automatic SDPA throughout decode | −9.063590 |
| Math SDPA throughout decode | −12.125751 |
| FP64 math SDPA, rounding its output back to BF16 | −11.813794 |

Related upstream reports cover [batch-dependent Qwen3.8 scores](https://github.com/sgl-project/sglang/issues/43956)
and [split prefill on an FP8 hybrid model](https://github.com/sgl-project/sglang/issues/46259).
These experiments use different workloads. The [GDN gate precision report](https://github.com/sgl-project/sglang/issues/38975)
compares with an FP32 gate. Both [Transformers 5.19.0](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L607)
and [SGLang's packed decode kernel](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/kernels/ops/attention/fla/fused_recurrent.py#L248-L260)
round that gate to the activation dtype. The attention experiments above
produce large changes without changing the gate implementation.

To repeat, run the standard 27B command first to cache the [pinned checkpoint](../qwen3.8-27b-plan.md#pinned-checkpoint-audit).
Mount the Hub cache read-only so snapshot symlinks resolve. Docker needs GPU
access and may download the image. The container runs offline. The final
command compares the new SGLang scores with the published Nano and HF runs.

```bash
hub=$(python -c 'from huggingface_hub.constants import HF_HUB_CACHE; print(HF_HUB_CACHE)')
revision=37561816e66b5b9153b1b64c10968c18c1e6f4a0
out=$(mktemp -d)
docker run --rm --gpus all --network none --shm-size=4g \
  -v "$PWD:/src:ro" -v "$hub:/hub:ro" -v "$out:/out" \
  -e HF_HUB_OFFLINE=1 -e SGLANG_ENABLE_JIT_DEEPGEMM=0 -e OMP_NUM_THREADS=4 \
  --entrypoint python3 lmsysorg/sglang:v0.5.23 \
  /src/tests/sglang_decode.py "/hub/models--Qwen--Qwen3.8-27B/snapshots/$revision" /out/sglang-decode.json
python tests/parity.py summary --sglang "$out/sglang-decode.json"
```

## Earlier SGLang and Transformers reports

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
