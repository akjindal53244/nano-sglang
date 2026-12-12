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

[defaults.py](../../tests/defaults.py) loads the conditional model with
only the checkpoint and revision. Transformers 5.19.0 selects BF16, SDPA
and its cache, and processes a whole prompt at once. It finishes before
Nano loads. Nano uses `LLM(path)` with automatic KV sizing, 32 slots,
overlap, eager SDPA and a 2,048-token prefill budget.

1. **Score identical histories.** Both engines evaluate the frozen targets in
   [standard](qwen3.8-27b/hf.json) and [long](qwen3.8-27b/hf-long.json)
   prompts, one request at a time. The files supply IDs. We recompute both
   sides' scores, including the original step-377 regression, with each
   engine's defaults. The final prompt row predicts the first generated
   token. Every subsequent prediction consumes the previous target through
   the cache. A forced replay continues through EOS to cover every position.
2. **Generate independently.** Transformers uses `generate(do_sample=False)`.
   Nano uses temperature zero. Both obey EOS, with caps of 64 tokens on
   standard prompts and 513 on long prompts. Nano submits the prompts
   alone and in groups of seven and two. Compare each output sequence,
   length excluding EOS, and stop reason with the single-request HF result.

All 16,537 target errors enter the median and maxima. Each top-five row
records ordered IDs and log-probabilities. The mean covers tokens present
in both lists. The [KL lower bound](../../tests/parity.py) groups the
unobserved vocabulary mass. Exact agreement on those rows does not
establish equality of the entire vocabulary. The default check compares
the live measurements before rounding. No empirical tolerance is applied.

```bash
python tests/parity.py summary --defaults
python tests/defaults.py --out /tmp/defaults.json
python tests/parity.py summary --defaults /tmp/defaults.json
```

### Batch composition

The first [chat](inputs/text/chats.json) asks `What is 2+2? Answer briefly.`
Nano originally returned 28 tokens alone and 30 in a batch. The first
different generated ID was token 21. Both runs ended at EOS with the
same final answer, `4`. The wording in the model's thinking section changed.

Why would another question affect this one? When we put several requests
in a larger matrix, the GPU can add the same numbers in a different order.
Rounding after each addition can then give a slightly different result.
When two words have similar scores, that small change can decide which one
the model picks. The model then uses that word to choose the next one.

We held the weights, input IDs and checkpoint fixed and varied only Nano.

- In prefill the four chats packed 62, 60, 59 and 62 rows into one
  243-row matrix. Recomputing layer 0's GDN `in_proj_a` on the first
  request alone changed 773 of its 2,976 BF16 values. Independent
  projections, including the vocabulary head, restored the initial logits.
- At the first seven-request decode step, the first remaining difference
  was one feature entering layer 5's MLP. Splitting convolution and the
  delta rule made no difference. Applying the residual RMSNorm with one
  row per request restored all logits through token 21.
- [Nano's eager BF16 path](../../python/nanosgl/model.py) now preserves
  those operation shapes. More kernel launches and weight reads are the
  tradeoff. The scheduler still batches requests and the recurrent state
  update remains batched. Paged FA2 is a separate experiment.

[Reproduce the difference](../../tests/batch.py) by changing just the
reduction shapes inside Nano. The script runs the first 21 predictions
with the old packed operations, then separates the projections, then
separates residual normalization too. It counts changed vocabulary logits
against the same request run alone, stopping at the first different token.
The packed run changed 243,321 logits at prefill. Separating projections
alone brought that to zero but still changed 242,027 logits on the first
cached step. With both fixes every logit agreed through prediction 21.

**Cost on this GPU.** The GPU now repeats some work for each request.
We timed a separate batch of four short chats with 24 tokens each.
Finishing all four took 1.34 seconds before the fix and 3.99 seconds after.
This test measures the time to finish the group. It says nothing about
the speed of a single request.
These are medians of three timed batches after one warm-up per mode,
alternating the order and excluding model loading and logit recording.

The GPU smoke test compared every vocabulary logit for four prompts
run alone and together. All 64 predictions (8, 16, 16 and 24 per prompt)
matched exactly. Fixed lengths let the test exercise a shrinking batch.
The free generation test above separately verifies EOS.

```bash
python tests/batch.py
python -m pytest -q tests/test_qwen_model.py -k bf16_reductions
python tests/smoke.py --model Qwen/Qwen3.8-27B
```

### Why the 2,048-token budget works

The budget limits how many prompt tokens the scheduler processes **per
batch**. An 8,192-token prompt can run in four calls and keep its full
history. A smaller budget gives the scheduler more chances to serve other
requests between chunks.

On the original 8K failure we compared the same Nano model with one
8,192-token prefill and four 2,048-token prefills. We traced every decoder
block and the inputs and outputs of the first full-attention layer.

1. The first 2,048 tokens agreed through all 64 blocks. On the next chunk,
   the first three Gated DeltaNet blocks and the projected Q, K and V at
   layer 3 still agreed. The first difference appeared in **attention's
   output at token 2,049**. The largest absolute change there across the
   chunk was 0.015625.
2. The old Boolean mask allowed the right tokens. It also made PyTorch
   choose memory-efficient attention instead of FlashAttention on this GPU.
   The BF16 rounding differed. The downstream layers amplified the change.
   The largest cached error reached 1.520652 nats.
3. [Nano now passes a lower-right causal bias](../../python/nanosgl/attention.py)
   and keeps BF16 KV heads grouped. This expresses the same attention rows
   and lets the resumed chunk use FlashAttention. The four chunks then
   agreed with the whole prefill through every block.

Short tails need care too. [PyTorch 2.9's FlashAttention planner](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/transformers/cuda/flash_attn/flash_api.cpp#L289-L346)
can split KV across workers when the query has too few 64-row blocks to
occupy the GPU. Combining partial results changes BF16 rounding. Using the
new bias unconditionally broke the 17-token visual replay. Nano uses it
for chunks large enough to rule out a split and keeps the explicit
mask otherwise. The [CUDA regression test](../../tests/test_engine.py) checks
both a 2,048-token continuation and a 17-token tail.

With a short final chunk, Nano pads projections to the original budget,
but only the actual tokens update KV and GDN state. To see why both
pieces matter, take the 2,109-token rover prompt. With only 61 queries
at the end, padding queries alone changed the peak gap from 2.759689 to
2.575047 nats. Preserving projection shapes too brought it to zero.
Very small budgets can still change the first chunk's reductions.

```bash
python -m pytest -q tests/test_engine.py -k resumed_bf16_sdpa
python tests/defaults.py --nano-max-extend-tokens 8192 --out /tmp/nano-8192.json
```

## Replay results

<!-- modes:start -->
| BF16, Nano vs whole-prompt HF | Scores | Peak gap | Cached peak | Greedy | Stops | Different fields |
|---|---:|---:|---:|---:|---:|---|
| Standard text, 2K | 3,225 | 0.000000 | 0.000000 | 7/7 | 7/7 | None |
| 4K and 8K text | 13,312 | 0.000000 | 0.000000 | 2/2 | 2/2 | None |
| Controlled images and video | 665 | 0.000000 | 0.000000 | 5/5 | 5/5 | None |
| Photo and rover video | 2,937 | 0.000000 | 0.000000 | 2/2 | 2/2 | None |
| Visual stress, 17 | 665 | 13.843557 | 0.177466 | 5/5 | 5/5 | logprobs, top_ids, top_logprobs |
| Standard text, FA2, 512 | 3,225 | 5.017098 | 0.116313 | 6/7 | 7/7 | logprobs, top_ids, top_logprobs, greedy |
| Standard text, FA2, 2K | 3,225 | 0.116313 | 0.116313 | 6/7 | 7/7 | logprobs, top_ids, top_logprobs, greedy |
| 4K and 8K text, FA2 | 13,312 | 0.705819 | 0.705819 | 0/2 | 2/2 | logprobs, top_ids, top_logprobs, greedy |
<!-- modes:end -->

The gaps are maximum absolute target log-probability differences in
nats. Each replay scores one request at a time. Each greedy column checks
batched Nano outputs against individual HF outputs. Text replays compare
fixed-length continuations and separately test stopping on HF's token
history. Visual generation respects EOS. `None` means every checked field
agrees at the precision of the saved reports, six decimals for scores.
Use [defaults.py](../../tests/defaults.py) for unrounded text comparisons
and free generation with EOS enabled.

```bash
python tests/parity.py summary
```

## Image and video replays

The [five controlled cases](inputs/media/cases.json) include identical
IDs with different pixels, different aspect ratios, a four-frame video
and a mixed turn. The [natural cases](inputs/media/natural.json) use a
mallard JPEG and a 35.875-second rover MP4. Both processors use the same
input media and 8,192-patch budget. We compare pixel, grid and M-RoPE
digests before scoring. HF generates 16 tokens for scoring, then truncates
the recorded reply at the first EOS. Nano runs separate EOS-enabled requests
alone and batched. Both select text tokens by excluding the five vision
control IDs and unassigned vocabulary rows. Scores use the full vocabulary.

Keep the HF prefill whole. The rover input has 2,109 tokens and crosses
Nano's 2,048-token boundary. The final stress command deliberately uses a
17-token budget only in Nano. It writes the report and returns status 1 on
any difference, even if all five free replies match.

```bash
out=$(mktemp -d)
python tests/multimodal.py hf --out "$out/hf.json"
python tests/multimodal.py nano --reference "$out/hf.json" --out "$out/nano.json"
python tests/multimodal.py hf --natural --out "$out/hf-natural.json"
python tests/multimodal.py nano --natural --chunk 2048 \
    --reference "$out/hf-natural.json" --out "$out/nano-natural.json"
python tests/multimodal.py nano --chunk 17 --reference "$out/hf.json" --out "$out/nano-17.json"
```

[CPU tests](../../tests/test_multimodal_parity.py) verify the saved
reports and the identity of each input. The 17-token HF report is a
diagnostic only. It shows how much the reference itself changes with
the prefill shape.

```bash
python -m pytest -q tests/test_multimodal_parity.py
d=docs/parity/qwen3.8-27b/multimodal
python tests/parity.py compare "$d/hf.json" "$d/nanosgl.json"
python tests/parity.py compare "$d/hf-natural.json" "$d/nanosgl-natural.json"
python tests/parity.py compare "$d/hf.json" "$d/nanosgl-17.json"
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

**Reproduce the text rows.** Keep Transformers' prefill whole. The eager
run uses a 2,048-token budget. The other two runs also capture decode graphs
for batches of four and eight, switching to experimental FA2 decode. The
last comparison reports differing fields and returns status 1.

```bash
out=$(mktemp -d)
model=Qwen/Qwen3.8-27B
python tests/parity.py dump --engine hf --model "$model" \
    --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --out "$out/hf.json"
python tests/parity.py dump --engine nanosgl --model "$model" --reference "$out/hf.json" \
    --options '{"max_extend_tokens":2048,"overlap":true}' --out "$out/nano.json"
python tests/parity.py compare "$out/hf.json" "$out/nano.json"
for n in 2048 512; do
    python tests/parity.py dump --engine nanosgl --model "$model" --reference "$out/hf.json" \
        --options "{\"max_extend_tokens\":$n,\"overlap\":true,\"cuda_graph_bs\":[4,8]}" \
        --out "$out/graphs-$n.json"
done
python tests/parity.py compare "$out/hf.json" "$out/graphs-2048.json" "$out/graphs-512.json"
```

The 512-token experiment changes scores on the 2,743-token retrieval
prompt before the first chunk ends. The largest prefill change occurs at
score index 161. A separate HF run with 512-token chunks also changes
this score. It helps isolate the effect of matrix shape and never replaces
the reference.

For the four-layer fixture, inject one mistake at a time. The checks catch
a SiLU full-attention gate, a missing Gemma offset, rotating every
coordinate and erased convolution history. This synthetic fixture and
the [earlier models](#earlier-sglang-and-transformers-reports) retain
their historical error limits. There are no 27B vLLM or physical multi-GPU
results.

```bash
python tests/parity.py run tiny-qwen3-5 --faults
```

### Why V0 defaults to eager SDPA

Thirty-one decode steps can miss a problem that takes hundreds of steps to
appear. The longer check asks for a fact near the beginning of each of two
prompts, exactly 4,096 and 8,192 tokens long. Transformers reads each prompt
in one call. Nano processes 2,048 tokens per chunk. The final prompt row
predicts the first target, then **512 cached steps** predict the rest.

With SDPA, all 13,312 forced scores matched to six decimals. Both free
replies reached the length limit with identical tokens, even with Nano
batching the two prompts and HF running them separately.

**Which continuations are scored?** This test generates new targets with
[whole-prompt HF](qwen3.8-27b/hf-long-whole.json). The default BF16,
FP32 and forced SGLang tests keep the [original continuations](qwen3.8-27b/hf-long.json)
so the 8K regression still tests the space at step 377. The first different
target IDs between these two sets occur at tokens 155 and 378, counting from
one. The prompt IDs are identical. Each comparison uses the same target
history on both sides.

The FA2 run matched every prefill score. On 8K at cached step 425,
HF gave token 5561 a log probability of −0.726462 and Nano FA2 gave it
−0.020643. This was the largest cached gap on that replay. The free replies first differed at tokens 155 and 426.
Paged decode remains opt-in.

Reproduce the comparison in a fresh output directory. The last comparison
returns a failing status for the experimental path.

```bash
model=Qwen/Qwen3.8-27B
out=$(mktemp -d)
python tests/parity.py dump --engine hf --model "$model" --long \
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
including the positions selected for the forced SGLang diagnostic. The largest
absolute difference between the six-decimal scores was **0.001037 nats**.


<!-- precision:start -->
| FP32 Nano vs full-sequence HF | Cached steps | Max decode gap (nats) |
|---|---:|---:|
| 4,096 tokens | 512 | 0.000363 |
| 8,192 tokens | 512 | 0.001037 |
<!-- precision:end -->

Here are five positions investigated before the [attention fix](#why-the-2048-token-budget-works).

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

[The stock run](qwen3.8-27b/sglang-default.json) uses SGLang 0.5.23
with `sglang.Engine(model_path=...)` and no engine overrides. The
[adapter](../../tests/sglang_default.py) verifies the checkpoint and
passes the same token IDs. The first request asks for greedy generation
and native log-probabilities over 32 or 513 new tokens, ignoring EOS for
fixed coverage. The second respects EOS and records the finish reason
and output length. See the [comparison](../../README.md#stock-sglang-0523).

The first mismatch ends the score comparison for that sequence. A later
matching token can have a different history. We also exclude two deliberately
unlikely final targets. This leaves 201 of 217 standard, 511 of 512 4K and
512 of 512 8K cached steps. On the 8K prompt, the largest decode gap is at
step 425. SGLang scores ID 5561 at −0.006101. Nano and HF both give
−0.726462. This measures an engine difference without assigning fault.

To repeat, first download the checkpoint with the [default run](#default-bf16-reference).
Mount the full Hub cache read-only so snapshot symlinks resolve. Use an
NVIDIA-enabled Docker installation and the SGLang image to keep its PyTorch
2.14.1+cu130 separate from the repository's single virtual environment.

```bash
hub=$(python -c 'from huggingface_hub.constants import HF_HUB_CACHE; print(HF_HUB_CACHE)')
revision=37561816e66b5b9153b1b64c10968c18c1e6f4a0
out=$(mktemp -d)
docker run --rm --gpus all --network none --shm-size=8g \
  -v "$PWD:/src:ro" -v "$hub:/hub:ro" -v "$out:/out" \
  -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=4 -e PYTHONPATH=/src/tests \
  --entrypoint python3 lmsysorg/sglang:v0.5.23 \
  /src/tests/sglang_default.py "/hub/models--Qwen--Qwen3.8-27B/snapshots/$revision" /out/sglang-default.json
python tests/parity.py summary --sglang "$out/sglang-default.json"
```

#### Forced SGLang diagnostic

The following experiment uses different inputs after the first changed
prediction. It isolates the space at cached step 377 by fixing the original
continuation. The [configured adapter](../../tests/sglang_decode.py) forces
one token after recording the raw score. Its [report](qwen3.8-27b/sglang-decode.json)
is excluded from the stock table. These are three selected scores in nats.

| Prompt tokens | Cached step | Target ID | HF default | Nano default | SGLang |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 204 | 248046 | -0.102104 | -0.102104 | -0.329459 |
| 8,192 | 377 | 220 | -2.416034 | -2.416034 | -17.000164 |
| 8,192 | 468 | 23 | -0.959949 | -0.959949 | -1.751838 |

On 4K, step 204 is the first stop token. Both 8K misses precede any stop.
Repeating the configured, forced SGLang run reproduced all 1,026 long
continuation scores to six decimals. The stock run follows its own predictions.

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
fixed. These runs are separate from both SGLang reports above.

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

To repeat the diagnostic, use the same shell variables defined in the
stock SGLang command. This invocation explicitly selects the diagnostic
script. Keep its output separate.

```bash
docker run --rm --gpus all --network none --shm-size=8g \
  -v "$PWD:/src:ro" -v "$hub:/hub:ro" -v "$out:/out" \
  -e HF_HUB_OFFLINE=1 -e SGLANG_ENABLE_JIT_DEEPGEMM=0 -e OMP_NUM_THREADS=4 \
  --entrypoint python3 lmsysorg/sglang:v0.5.23 \
  /src/tests/sglang_decode.py "/hub/models--Qwen--Qwen3.8-27B/snapshots/$revision" /out/sglang-decode.json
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
