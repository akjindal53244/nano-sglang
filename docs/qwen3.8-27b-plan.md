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

Run `python tests/parity.py summary --defaults` for the saved BF16 comparison
or `python tests/defaults.py --out /tmp/defaults.json` for a fresh GPU run.
The [parity guide](parity/README.md) links the [inputs](parity/inputs/),
explains how to reproduce each experiment and distinguishes these checks.

- [Default Nano and Transformers](parity/README.md#default-bf16-reference)
  compare raw log-probabilities on identical histories, then generate with
  EOS enabled. Nano preserves the [causal kernel](parity/README.md#why-the-2048-token-budget-works)
  and [per-request reduction shapes](parity/README.md#batch-composition).
- [Stock SGLang](parity/README.md#independent-sglang-decode-check) generates
  independently. Its largest 8K decode gap occurs at cached step 425. The
  step-377 experiment uses a different target and a configured adapter.
- The [visual runs](parity/README.md#image-and-video-replays) use whole-prompt
  Transformers. The 17-token stress run and [paged FA2](parity/README.md#why-v0-defaults-to-eager-sdpa)
  show why each execution mode needs its own measurements.
- The [FP32 experiment](parity/README.md#checking-the-decoder-in-fp32)
  compares two ways to evaluate the decoder at higher precision.
