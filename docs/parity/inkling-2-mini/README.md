# Inkling-2-Mini parity

[Interactive report](../inkling.html) · [Six inputs](../inputs/README.md) · [Run the suite](../../../tests/README.md#inkling-checkpoint-comparison) · [Architecture guide](../../inkling-2-mini.html)

**nanosgl matched Transformers 5.27.1 exactly. SGLang produced different
distributions.** All 108 independent generations ended with EOS. Each
engine saw the same messages, including three system instructions.
The still-image model received the same eight frames for the dog question.
All prompt lengths and image placeholder positions agreed.

## What matched

| Compared with nanosgl | Same final text | Same IDs including reasoning | Same length | Same stop | Exact target log-probs | Exact ordered top five |
|---|---:|---:|---:|---:|---:|---:|
| [Transformers greedy](greedy.json) | 6/6 | 6/6 | 6/6 | 6/6 | 30,622/30,622 | 30,622/30,622 |
| [Transformers sampled](sampling.json) | 30/30 | 30/30 | 30/30 | 30/30 | 8,387/8,387 | 8,387/8,387 |
| [SGLang greedy](sglang-greedy-comparison.json) | 5/6 | 1/6 | 1/6 | 6/6 | 164/30,622 | 0/30,622 |
| [SGLang sampled](sglang-sampling-comparison.json) | 23/30 | 0/30 | 0/30 | 30/30 | 775/8,387 | 0/8,387 |

The first four columns use free generation. The last two require the
same token history. Greedy includes the prompt from its second token,
the full reply and EOS. Sampling covers only the reply, including EOS.
When the reply diverged, SGLang separately scored the Transformers sequence
in a prefill request. This happened for five greedy and all 30 sampled
replies. In the report, **Compare shared prefix** shows the original
predictions up to the first different choice.

The open-ended KV cache explanations differed in wording. On the five
fixed questions all three engines gave the same answers when ignoring
capitalization. The report compares case exactly. The candy response
`turtle` differs from the expected `Turtle`. Across both temperatures
Transformers and nanosgl each matched 28/30 expected strings and SGLang
matched 26/30.

## How much the distributions differ

Every one of the 7,804,062,522 logits matched between Transformers and
nanosgl. Their full KL was zero at every position. A second SGLang pass
measured KL over all 200,058 vocabulary entries for each reply token.
This pass supplied the Transformers continuation in growing prefixes and
requested up to 96 rows at a time. It includes EOS. Its results describe
the distribution on that fixed history, independently of which token
SGLang chose in free generation.

| nanosgl or Transformers → SGLang | Reply predictions | Mean full KL (nats) | Max full KL (nats) |
|---|---:|---:|---:|
| Greedy | 1,226 | 0.007043 | 0.326608 |
| Temperature 1 | 8,387 | 0.006936 | 0.331126 |

For prompt rows SGLang supplies the target and top five scores. Their
KL lower bound uses only the observed probabilities. The report keeps
that bound separate from the additional full-vocabulary measurement.
Select **Largest KL in view** in the token explorer to inspect a reply
position. The [score definitions](../../../tests/replay/README.md#inkling-scores)
explain which predictions each call returns.

## A disagreement before generation

The France prompt starts with IDs `200002, 200004`. At the first prompt
position, the target log-probability for the second ID was −17.58108
in Transformers and nanosgl and −17.45359 in SGLang. This is a text-only
prompt before the first random draw. A separate SGLang request for all
200,058 entries confirmed a full KL of 0.017195 nats on that row. One
output distribution cannot be identical to both reference distributions.

The [checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/hf_quant_config.json)
uses NVFP4 experts in layers 0–19 and MXFP8 in 20–23. Transformers
[expands the weights](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/conversion_mapping.py)
and uses BF16 expert operations, which nanosgl shares. The [SGLang SM120 path](https://github.com/sgl-project/sglang/blob/ffc106df9d1c59cc5e950f26fb728d363344e635/python/sglang/srt/models/inkling_common/inkling2_moe.py)
also quantizes the activations. Its [vocabulary projection](https://github.com/sgl-project/sglang/blob/ffc106df9d1c59cc5e950f26fb728d363344e635/python/sglang/srt/models/inkling2.py)
retains FP32 output. These are differences in arithmetic. They do not
isolate the contribution of each kernel to the final error.

## Why the Alice prompt score moves

The largest target log-probability difference occurred at score 2,436.
The prompt already contained the next token, `through` (ID 1476). We
scored that same ID three ways with stock Transformers. Each run kept
the first 2,437 IDs identical.

| Input to Transformers | Log probability of `through` |
|---|---:|
| Original 4,096-token block | −22.08832 |
| Same block with the remaining tokens in reverse order | −0.09414 |
| Stop immediately before `through` | −0.04863 |

nanosgl matched the original block. SGLang reported −0.05856. The large
change within Transformers shows why a score collected inside a prompt
can differ from a prediction made by stopping at that position.

Attention stayed identical on the shared prefix. So did the inputs to
the first layer's experts, the eight experts selected per token and their
mixing weights. But each expert processes a group of rows in one matrix
multiplication. Reversing the later tokens changed the group sizes for
120 of 128 experts. The first rounding differences appeared in the
grouped gate and up projection.

We reran the first expert layer, replacing one input at a time for the
later rows. Changing only their expert IDs changed 10,497 output values
across 749 earlier rows. Replacing only the hidden states or only the
mixing weights changed zero earlier rows. The causal mask still blocks
attention to future tokens. The effect here comes from grouping work
within a prefill. This experiment isolates one source of sensitivity
and leaves the original generation results unchanged.

After collecting the two greedy traces, return to the
[Inkling environment](../../../README.md#install-inkling-support) and
keep `NANOSGL_INKLING_PATH` set. To reproduce the three scores and the
one-input-at-a-time test, run from the repository root.

```bash
python -m tests.replay.diagnose_prompt --model thinkingmachines/Inkling-2-Mini
```

## Image preprocessing

All three grids matched. In a separate CPU check, we compared the BF16
RGB values immediately before the vision projection. The [SGLang vision
encoder](https://github.com/sgl-project/sglang/blob/ffc106df9d1c59cc5e950f26fb728d363344e635/python/sglang/srt/models/inkling2_vision.py)
undoes CLIP normalization on inputs already rounded to BF16. Repeating the
conversion with and without that intermediate rounding reproduced the
differences and then eliminated them. The largest absolute change was
0.00390625. This explains the differing pixel values only.

| Input | Patches | Different RGB values | Total RGB values |
|---|---:|---:|---:|
| Mallard | 520 | 677,231 | 2,496,000 |
| Border collie | 8 × 576 | 6,501,933 | 22,118,400 |
| Candy | 7,676 | 12,206,199 | 36,844,800 |

## Five independent samples per conversation

All runs used `xhigh`. Sampling used temperature 1, top-p 0.95, top-k 20,
min-p 0, presence penalty 0 and repetition penalty 1. Seeds were 42, 123,
456, 789 and 1024. The table counts tokens inside thinking messages,
excluding delimiters. A single long reply can move a five-run mean
substantially. For candy the Transformers counts were 2,347, 846, 261,
195 and 383, and nanosgl matched each count.

| Mean reasoning tokens | Transformers | nanosgl | SGLang |
|---|---:|---:|---:|
| France | 51.4 | 51.4 | 54.6 |
| KV cache | 200.4 | 200.4 | 169.6 |
| Alice | 402.0 | 402.0 | 337.6 |
| Mallard | 50.4 | 50.4 | 52.6 |
| Border collie | 81.2 | 81.2 | 83.8 |
| Candy | 806.4 | 806.4 | 546.4 |

The samplers can disagree even with identical scores. A CPU control applied
both filters to the 1,226 saved greedy reply distributions. The candidate
counts differed at 37 positions. At Alice reply token 111, the top 20 held
0.945835 of the original probability. Transformers applies top-k first
and recomputes probabilities before top-p, keeping 11. SGLang's
[joint filter](https://github.com/sgl-project/sglang/blob/ffc106df9d1c59cc5e950f26fb728d363344e635/python/sglang/srt/layers/sampler.py)
keeps all 20 in this example. This control tests filter semantics only.

## Reproduce the measurements

Use the [checkpoint and environment commands](../../../tests/README.md#inkling-checkpoint-comparison)
for Transformers and nanosgl, followed by the [SGLang commands](../../../tests/README.md#compare-inkling-with-sglang).
The machine had an RTX PRO 6000 Blackwell and CUDA 13.2. The first
unchunked Transformers run on Alice ran out of memory. For that 16,378-token
prompt Transformers used its built-in 4,096-token prefill chunks and
nanosgl used the same chunk size. SGLang chose 8,192. The other five
Transformers and nanosgl inputs fit in one prefill.

The four unchanged conversations reuse saved runs whose requests, token
IDs and raw score files were checked. Some predate environment recording.
The two replacement inputs, Alice and the border collie, were run after
the Qwen merge. All SGLang results were collected on the merged suite.

To rebuild the standalone HTML from the published evidence without loading
a model, run from the repository root.

```bash
python tests/build_parity_report.py --model inkling-2-mini --from-published
```
