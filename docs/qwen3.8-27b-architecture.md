# How Qwen3.8-27B runs in Nano-SGLang

Start with one question. **What must survive for the next token?** Full attention
keeps every previous key and value. Gated DeltaNet (GDN) keeps a small window of
inputs and a matrix it updates in place. An image needs a third kind of memory,
but only until its last prompt chunk has run. This guide follows all three.

Read [config](../python/nanosgl/config.py) → [chat](../python/nanosgl/llm.py) →
[media](../python/nanosgl/media.py) → [decoder](../python/nanosgl/model.py) →
[GDN](../python/nanosgl/gdn.py) → [attention](../python/nanosgl/attention.py) →
[request state](../python/nanosgl/core.py) → [scheduler](../python/nanosgl/scheduler.py) →
[engine](../python/nanosgl/engine.py).
The [interactive walkthrough](qwen3.8-27b.html) follows one patch of the Candy photo.

Shapes below use one GPU. `B` counts requests, `T` counts **new** token rows packed
across them, and `H = 5,120` is the residual width. Prefilling prompts of five and
three tokens gives `B = 2, T = 8`. Decoding one new token each gives `B = T = 2`.

## 1. Read the checkpoint

[`ModelConfig.from_hf`](../python/nanosgl/config.py#L63) reads the outer
`Qwen3_5ForConditionalGeneration` architecture and the nested `text_config`.
That class name explains why the code tests `is_qwen3_5` for a Qwen3.8 checkpoint.

| Checkpoint key | Engine field and value | Where it matters |
|---|---|---|
| `num_hidden_layers`, `layer_types` | `num_layers = 64`, 16 repeats of GDN, GDN, GDN, full | `DecoderLayer` selects one token mixer per layer |
| `hidden_size`, `intermediate_size` | 5,120 and 17,408 | Residual stream and dense SwiGLU |
| `num_attention_heads`, `num_key_value_heads`, `head_dim` | `num_qo_heads = 24`, `num_kv_heads = 4`, width 256 | Six queries share a KV head |
| `rope_parameters` | `rope_theta = 10,000,000`, `partial_rotary_factor = 0.25`, interleaved sections [11, 11, 10] | `rotary_dim = 64` |
| `linear_num_key_heads`, `linear_num_value_heads` | 16 and 48 | Three value heads share a query and key |
| `linear_key_head_dim`, `linear_value_head_dim`, `linear_conv_kernel_dim` | 128, 128, 4 | State matrix and filter window |
| `rms_norm_eps`, `max_position_embeddings` | 0.000001 and `max_position = 262,144` | Normalization and context bound |
| `vocab_size`, `tie_word_embeddings` | 248,320 and false | Embedding and output weights are separate |
| Outer `vision_config` | 27 blocks, width 1,152 | Transformers vision encoder |

[`load_weights`](../python/nanosgl/model.py#L824) checks shard membership, shapes
and parameter coverage. [`_map_key_to_stage`](../python/nanosgl/model.py#L741)
maps `model.language_model.layers.*` to local decoder layers, loads `model.visual.*`
on stage zero and skips the `mtp.*` draft head. The checkpoint stores BF16 weights.
Some calculations and the recurrent matrices use FP32.

## 2. From chat messages to input IDs

[`LLM.chat`](../python/nanosgl/llm.py#L28) hands messages to
[`PromptEncoder`](../python/nanosgl/media.py#L261). Its `resolve_chat_options`
enables thinking with medium effort by default. The checkpoint template alone
defaults to xhigh. The end of a rendered image chat looks like this before expansion.

```text
<|im_start|>user
<|vision_start|><|image_pad|><|vision_end|>Which animal?<|im_end|>
<|im_start|>assistant
<think>
```

[`_encode_media`](../python/nanosgl/media.py#L357) uses the Transformers processor.
It resizes to multiples of 32 pixels, normalizes RGB, and packs two frames and
a 16 × 16 square into each row. A still image supplies the same frame twice.
Video uses consecutive frame pairs and inserts timestamps as text.

| Candy input | Shape | Reason |
|---|---|---|
| Patch grid, time × height × width | `[1, 188, 252]` | One temporal group |
| `pixel_values` | `[47,376, 1,536]` | 188 × 252 rows, each with 3 × 2 × 16 × 16 values |
| Expanded `<\|image_pad\|>` | 11,844 IDs | Four neighboring patches per decoder token |
| Full chat | 11,912 IDs | Includes 68 text and control IDs |

## 3. Keep KV offsets and rotary coordinates distinct

The processor supplies IDs, patches and grids. `PromptEncoder` calls Transformers'
`Qwen3_5Model.get_rope_index` with its own config and `get_vision_position_ids`
method. This reuses the position calculation without loading a second decoder.

The result is `MediaPrompt.rotary_positions`, shaped `[3, prompt_length]`.
Text advances all axes together. Candy starts at 46, so merged patch row 15,
column 112 gets `[46, 61, 158]`. Text resumes one beyond the largest coordinate.
`rope_delta = max_coordinate + 1 − prompt_length` is −11,718 here. The first
decode input occupies KV offset **11,912** but uses rotary position **194**.

[`RotaryEmbedding.rotate`](../python/nanosgl/model.py#L122) pairs dimension `j`
with `j + 32` for `0 ≤ j < 32`. Each angle is the selected coordinate times
`10,000,000^(−2j/64)`. The pairs take time, height, width, time, height, width,
and so on, ending in time, height. That gives 11, 11 and 10 pairs. The other
192 dimensions pass through unchanged. For text all three coordinates coincide.

## 4. Replace the placeholders

[`DecoderForCausalLM.forward`](../python/nanosgl/model.py#L669) embeds the tokens
into `[T, 5,120]`. [`_insert_visual_features`](../python/nanosgl/model.py#L632)
runs the [Transformers vision tower](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L951)
the first time a chunk needs features of that modality.

1. Conv3d maps each patch to 1,152 features. Interpolation resizes a learned
   48 × 48 position grid to the patch grid.
2. The 27 vision blocks use 16 heads of width 72 and two-dimensional RoPE.
   Cumulative sequence lengths separate the attention regions for each image
   or temporal slice.
3. The processor puts each 2 × 2 group in four consecutive rows. After LayerNorm,
   a view changes `[47,376, 1,152]` into `[11,844, 4,608]`. Two linear layers
   with GELU project each group to 5,120 features.
4. Count the placeholders before the chunk to find its first feature. Copy the
   matching features over only the chunk's placeholder rows. Keep the rest for
   subsequent chunks and release the features after prefill.

## 5. Follow a decoder layer

[`DecoderLayer`](../python/nanosgl/model.py#L527) maps `[T, H]` to `[T, H]`.
Every layer has two residual additions. Written without the implementation's
separate residual buffer, they are

```text
after_attention = x + token_mixer(input_norm(x))
output          = after_attention + mlp(post_attention_norm(after_attention))
```

[`add_and_normalize`](../python/nanosgl/model.py#L208) rounds the residual sum to
the model dtype. `GemmaRMSNorm` computes `x × rsqrt(mean(x²) + ε) × (1 + weight)`
in FP32 before casting back. Decoder, query, key and final norms all use this offset.
GDN has a separate output norm.

The global `layer_id` selects the checkpoint weights. Each mixer has its own
compact `cache_id`. On one stage layers 0, 1, 2 use GDN indices 0, 1, 2. Layer 3
uses KV index 0. Layer 4 uses GDN index 3.

### Gated DeltaNet • 48 layers

[`GatedDeltaNet.forward`](../python/nanosgl/gdn.py#L114) projects the same input
four ways. The two scalar gates control memory. The feature gate controls output.

| Projection | Shape | Use |
|---|---|---|
| `in_proj_qkv` | `[T, 10,240]` | Q 2,048, K 2,048, V 6,144, in that order |
| `in_proj_a` | `[T, 48]` | `log_decay = −exp(A_log) × softplus(a + dt_bias)` in FP32 |
| `in_proj_b` | `[T, 48]` | `beta = sigmoid(b)` rounded to BF16 |
| `in_proj_z` | `[T, 6,144]` | One SiLU gate per output feature |

[`run_conv_and_delta_rule`](../python/nanosgl/gdn.py#L230) prepends three raw
QKV rows to a slice of length `L`. Each of the 10,240 channels has its own
width-four convolution. The window `[B, 10,240, L + 3]` produces `L` rows after
convolution and SiLU. Save the final three **pre-convolution** rows for next time.

Reshape Q and K into 16 heads of width 128, and V into 48 heads of width 128.
Value head `h` uses Q and K head `h // 3`. Normalize Q and K to unit length,
then divide Q by √128. For each value head, the FP32 matrix `S[128, 128]`
predicts a value from a key. Write only a fraction of its prediction error.

```text
S          = exp(log_decay) × S
error      = beta × (v − kᵀ S)
S          = S + outer(k, error)
output     = qᵀ S
```

[`apply_delta_rule`](../python/nanosgl/gdn.py#L163) spells out this loop on CPU.
On CUDA, FLA groups prefill work into chunks for parallel computation and uses
the recurrent update for one-token decode. Both return the state for the next call.
Normalize the output over each head's 128 features, round, apply the plain learned
scale and `silu(z)`, then project 6,144 features back to 5,120.

### Gated full attention • 16 layers

[`RotaryAttention`](../python/nanosgl/model.py#L411) reshapes `q_proj` from
`[T, 12,288]` to `[T, 24, 2, 256]`. Each head stores its query beside its gate.
K and V each have shape `[T, 4, 256]`. Normalize Q and K, apply partial RoPE,
then write K and V to the assigned slots.

[`SDPABackend`](../python/nanosgl/attention.py#L27) gathers the prefix for resumed
prefill. With three cached rows and two new rows, a lower-right causal mask lets
the first query see keys 0–3 and the second see 0–4. On decode,
[`FlashInferBackend`](../python/nanosgl/attention.py#L161) reads the pages directly.
Multiply the attention result by `sigmoid(gate)` per feature and project
`[T, 6,144]` back to `[T, 5,120]`.

### Dense MLP, logits and the next token

[`GatedFeedForward`](../python/nanosgl/model.py#L380) computes
`down_proj(silu(gate_proj(x)) × up_proj(x))`. The two inner tensors are
`[T, 17,408]`. After the last decoder norm, [`ParallelLMHead`](../python/nanosgl/model.py#L360)
projects one row per request to `[B, 248,320]` logits.

[`get_excluded_token_ids`](../python/nanosgl/scheduler.py#L25) masks rows without a
tokenizer entry and the five vision control IDs 248053–248057 before sampling.
[`SamplingParams`](../python/nanosgl/core.py#L19) defaults to greedy selection.
The checkpoint's thinking recipe uses temperature 1, top-k 20 and top-p 0.95.
[`sample`](../python/nanosgl/engine.py#L96) chooses the next ID. Either 248046
(`<|im_end|>`) or 248044 (`<|endoftext|>`) ends normal generation.

## 6. Across batches and devices

[`Scheduler._build_prefill_batch`](../python/nanosgl/scheduler.py#L220) shares
2,048 new rows across requests. Candy takes five chunks of 2,048 and one of
1,672. Discard intermediate samples. The same request keeps its page table,
GDN row, rotary coordinates and visual features. A resumed visual prompt ends
the prefill batch so its retained features can be freed before another vision pass.
Prefill has priority, so long prompts can pause existing decode streams.

[`prepare_batch`](../python/nanosgl/engine.py#L125) maps logical offsets to
physical KV slots. Decode gathers and updates GDN state by `table_row`. Graph
padding uses a spare row. Fresh prefills ignore any old state in a reused row.
A KV prefix alone cannot reconstruct GDN state, so hybrid prefix reuse is disabled.

| Persistent storage | Size at one rank |
|---|---|
| KV per token | 2 × 16 layers × 4 heads × 256 × 2 bytes = 64 KiB |
| GDN per request | 48 × (48 × 128² × 4 + 10,240 × 3 × 2) bytes = 146.8125 MiB |
| [State pool](../python/nanosgl/gdn.py#L41) | 32 live rows plus one spare ≈ 4.73 GiB |

[`Engine`](../python/nanosgl/engine.py#L348) allocates state before sizing KV.
[`_measure_vision_memory`](../python/nanosgl/engine.py#L507) estimates tower scratch
and feature storage. [`_compute_kv_page_count`](../python/nanosgl/engine.py#L572)
accounts for this space and the measured prefill peak.

Tensor parallelism divides work by width. Pipeline parallelism divides the stack
by depth. Each stage numbers its two caches locally.

| Component | Each tensor-parallel rank in serving mode |
|---|---|
| Vision | Runs the replicated tower on the first pipeline stage |
| Embedding and head | Owns vocabulary rows, sums lookup outputs and gathers vocabulary logits |
| GDN | Slices Q, K and V separately, keeping each key head with its three value heads |
| Full attention | Keeps query and gate together, splitting KV heads or replicating them above four ranks |
| MLP and mixer outputs | [Splits output columns](../python/nanosgl/model.py#L287) on the way up, [sums partial products](../python/nanosgl/model.py#L306) on the way down |
| Caches | Stores only local heads for local layers |

## 7. Why reference mode looks different

Changing matrix sizes can change how a GPU rounds BF16 results. `--reference`
runs projections per request, pads selected inputs and TP operations to the
original shape, and uses eager SDPA in both phases. These extra operations help
reproduce Transformers on the measured machine. Normal serving batches projections,
shards compute and uses paged decode. See the [parity guide](parity/README.md)
for the measured scope of each comparison.

Try these checks from the repository root with the project environment active.

```bash
# Shapes, input expansion, rotary offsets and chunked visual insertion
python -m pytest -q -rs tests/unit/test_qwen_config.py tests/unit/test_media.py tests/unit/test_qwen_model.py
# Compare the recurrence with an FP64 loop, then exercise aborts and row reuse
python -m pytest -q tests/unit/test_gdn.py -k 'layer_matches_fp64_loop or decay_and_beta'
python -m pytest -q tests/unit/test_traffic.py
```
