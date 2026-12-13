# Qwen3.8-27B in nanosgl V0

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
  [Full attention](../python/nanosgl/model.py) keeps Q, K and V projections
  separate to preserve the reference BF16 matrix shapes. GDN loads the
  checkpoint’s combined QKV projection. The MLP keeps gate and up separate.
- **Images and video** use the Transformers processor and vision encoder.
  Each 2 × 2 patch group becomes one decoder token. nanosgl inserts features
  across prefill chunks and carries the rotary position offset into decode.
  The checkpoint processor chooses the resolution. A small encoder pass
  estimates memory per visual token for KV sizing and request admission.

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

Every stored tensor is BF16. Normalization and the recurrent state use
FP32 during inference. Those calculations do not add precision to the
checkpoint weights.

To reproduce the metadata audit, run `sha256sum model.safetensors.index.json`
in the snapshot. Expect `77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df`.
Match each index key to its shard header exactly once, check `dtype` is `BF16`
and sum `data_offsets[1] - data_offsets[0]` by family. Every shard contains
text tensors. This checks metadata only.

## Verification and next steps

Run `python tests/parity.py` for six greedy conversations with `xhigh`
thinking. Three include a system message. The [input definitions](../tests/replay/inputs.py)
cover short chats, a long financial report, two photographs and a video.
The [parity guide](parity/README.md) explains the measurements, independent
sampling runs and how to reproduce them.

The default single-request check covers the BF16 decoder and the checkpoint
processor. Paged FA2, batching and multi-GPU execution each need their own
measurements. See [follow-up work](../TODO.md) before changing the defaults.
