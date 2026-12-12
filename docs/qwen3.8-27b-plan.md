# Qwen3.8-27B in Nano-SGLang V0

V0 serves text, images and video on one RTX PRO 6000 Blackwell (96 GB).
Follow [five text tokens](learning-guide.md#follow-five-tokens-through-qwen38)
or [one image](learning-guide.md#how-an-image-becomes-six-tokens) through the engine.
The [original text-only proposal](https://github.com/akjindal53244/nano-sglang/blob/c85d37f6372f9064418c531979fe9a3004fadd6a/docs/qwen3.8-27b-plan.md)
is archived in Git.

## What survives between tokens

The checkpoint uses `Qwen3_5ForConditionalGeneration`. Each of 16 groups has
three Gated DeltaNet layers and one full-attention layer. All 64 layers have
a 5,120-wide residual stream and a dense 17,408-wide SwiGLU. Decoder and
query/key RMSNorm use `1 + weight` in FP32. The recurrent branch uses the
plain scale and a SiLU gate.

- **48 recurrent layers** keep a private FP32 matrix per value head and three
  BF16 inputs for the four-tap causal convolution. Each of 16 query/key heads
  serves three value heads of width 128. [The delta rule](../python/nanosgl/gdn.py)
  runs as a readable loop on CPU and uses Flash Linear Attention on GPU.
- **16 full-attention layers** store 64 KiB of KV per token in total. Each
  has 24 query heads and four KV heads of width 256. Interleaved M-RoPE
  rotates 64 coordinates using 11 temporal, 11 height and 10 width pairs.
  The query projection also supplies a sigmoid gate for each head's output.
  [The decoder](../python/nanosgl/model.py) loads and runs separate
  Q, K and V projections and separate MLP gate and up projections to preserve
  the reference BF16 operation shapes.
- **Images and video** use the Transformers processor and vision encoder.
  Each 2 × 2 patch group becomes one decoder token. Nano inserts features
  across prefill chunks and carries the rotary position offset into decode.
  Automatic KV sizing measures a full 8,192-patch encoder pass and budgets
  for features retained by active requests.

V0 uses eager PyTorch SDPA and a private cache per request. Reusing KV alone
would lose the recurrent matrices, convolution history and visual context.

## Pinned checkpoint audit

Use [Qwen/Qwen3.8-27B at 37561816](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0)
for the tokenizer, processor, config and all 18 weight shards together.

| Tensor family | Tensors | BF16 payload bytes | V0 |
|---|---:|---:|---|
| `model.language_model.*` | 850 | 51,249,200,128 | Load |
| `lm_head.weight` | 1 | 2,542,796,800 | Load separately |
| `model.visual.*` | 333 | 921,460,192 | Load |
| `mtp.*` | 15 | 849,398,784 | Skip the draft head |
| Loaded | 1,184 | 54,713,457,120 | Before runtime casts |
| Checkpoint | 1,199 | 55,562,855,904 | All shards |

To reproduce the metadata audit, run `sha256sum model.safetensors.index.json`
in the snapshot. Expect `77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df`.
Match each index key to its shard header exactly once, check `dtype` is `BF16`
and sum `data_offsets[1] - data_offsets[0]` by family. Every shard contains
text tensors. This checks metadata only.

## Verification and next steps

Run `python -m pytest -q` from the repo root. The [parity reports](parity/README.md)
show how to replay the [published inputs](parity/inputs/) against Transformers
5.19.0. Score the same tokens with each engine’s own prefill schedule
first. Use matched chunks only to isolate rounding effects. The seven
standard text cases pass the decode limit in eager mode.
The seven visual cases match the reference scores at the tested schedules.
Changing chunk size alone can move BF16 scores beyond those limits.

Against [default Transformers](parity/README.md#default-bf16-reference),
Nano matches all 1,024 cached scores on the 4K and 8K prompts to six
decimals. [Preserving the causal attention kernel](parity/README.md#why-the-2048-token-budget-works)
lets Nano keep its 2,048-token budget while HF reads whole prompts.
Paged FA2 decode exceeded the error limit and remains opt-in.
[SGLang's forced decode](parity/README.md#independent-sglang-decode-check)
had its largest 8K error at cached step 377. [Changing one attention
layer](parity/README.md#isolating-step-377-in-transformers) reproduced the
prediction change with a fixed history. Use the [FP32 decoder
check](parity/README.md#checking-the-decoder-in-fp32) to measure how much
of the difference remains at higher precision.
