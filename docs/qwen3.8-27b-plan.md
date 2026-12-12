# Qwen3.8-27B on Nano-SGLang

Implementation and parity plan · 11 December 2026

## What V0 implements

Start with the [five-token walkthrough](learning-guide.md#follow-five-tokens-through-qwen38)
and the [measured comparisons](parity/README.md#qwen38-text-decoder). The
remaining sections preserve the original design and future experiments.
Where they differ, these are the choices in the running engine.

- V0 now includes text, images and video. See [the exact inputs](parity/inputs/),
  [the six-token image walkthrough](learning-guide.md#how-an-image-becomes-six-tokens)
  and [the visual replays](parity/README.md#image-and-video-replays).
  Transformers handles patching, frame selection, vision encoding, merging
  and coordinate construction. Nano inserts the resulting features across
  chunks, rotates each head and keeps the per-request offset through decode.
- Keep the existing model families. Load the BF16 text and vision towers and give each
  request its own FP32 recurrent matrices and BF16 convolution history. Use
  the naive cache until exact-prefix snapshots are available.
- Read the delta rule as a short CPU loop. Reuse PyTorch depthwise convolution
  and FLA on GPU. The only new Triton kernel copies live rows while skipping
  graph padding.
- Follow the tested Transformers casts for beta and gated normalization.
  Keep Q, K and V weights packed and multiply separately. Use the same
  approach for the MLP gate and up projections.
  Use PyTorch SDPA for both phases by default. Paged FA2 decode and graphs
  are opt-in experiments.
- The seven-case checks pass on one RTX PRO 6000. On the longer 4K and 8K
  prompts, FA2 exceeded the decode error limit. With 512-token prefill chunks,
  matching the reference schedule also matters. The reports include the
  failed comparisons. Near-native context lengths, independent
  SGLang and vLLM runs, multi-GPU validation and MTP remain open.

## Original design

The following proposal predates the decision to include visual inputs in V0.
Its text-only scope, vision weight exclusions and memory totals describe
that earlier design. The implementation above supersedes those choices.

Reviewed against [Nano-SGLang main at a59d2ea](https://github.com/akjindal53244/nano-sglang/tree/a59d2ea4ba46c5f2d0252afd1215ef471c0d6286) after PRs #1 and #2. Target hardware is one RTX PRO 6000 Blackwell, SM120, with 96 GB of nominal VRAM.

**First release goal.** Serve the BF16 text decoder of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) through `LLM.generate`, the shell and the HTTP endpoint. Prove the same next-token distributions and state transitions within documented tolerances for eager execution, chunked prefill, batched decode, CUDA graphs and scheduling overlap. Keep the reference calculations small enough to read and run in tests. Treat full-model parity as **unverified** until the reports below exist.

**The main design decision** is to keep two kinds of memory. A full-attention layer can read any older token's keys and values. A Gated DeltaNet (GDN) layer compresses the past into a convolution history and a recurrent matrix. After processing tokens `[0, p)`, all three must describe exactly that same prefix. A pointer to earlier KV pages cannot rewind a recurrent matrix. This rule determines admission, chunk boundaries, graph padding, cancellation and prefix reuse.

| Start here | Design | Verification |
|---|---|---|
| [Delivery order](#1-delivery-order) | [Loading](#4-model-construction-and-strict-loading) | [Validation ladder](#8-validation-ladder) |
| [Review findings](#2-what-the-review-established) | [Numerical contract](#5-numerical-contract) | [Parity protocol](#9-parity-protocol-and-release-decision) |
| [Environment and inputs](#3-reproducible-environment-and-input-contract) | [Execution and capacity](#6-execution-ownership-and-capacity) · [Prefix reuse](#7-hybrid-prefix-reuse-after-cold-parity) | [Reports and cutover](#10-reports-cutover-and-definition-of-done) |

## 1. Delivery order

Each row can be reviewed and reverted separately. Make unsupported combinations fail early. Leave the previous engine runnable while adding the new path.

| Step | Deliverable | Evidence required before advancing |
|---|---|---|
| 0 | Freeze the baseline, checkpoint and reference environments. Add a fixed-token comparison protocol. | Current CPU tests and old report checks pass. Reference adapters score known targets, including an intentionally unlikely token. Capture the raw baseline before replacing dependencies. |
| 1 | Read the nested config, tokenize chats, validate the index and build the tiny fixture. | Offline config, chat, EOS, shape and corruption tests pass. Existing models still load during migration. |
| 2 | Implement explicit text math, one rank, serial scheduling, `naive` cache, graphs off. | Tiny layer and end-to-end parity, chunk continuation, reset and mixed-request isolation. Run a short real-checkpoint sanity check before optimizing. |
| 3 | Add the optimized prefill and decode paths one at a time. Enable graphs, then overlap. | Independent kernel tests, real-model forced scores and free runs, padding/abort stress, and measured memory headroom on SM120. This is the single-GPU release gate. |
| 4 | Verify tensor parallelism (TP) and pipeline parallelism (PP) separately. | Shard reconstruction and tiny two-rank runs pass. State which tests used one GPU shared by both ranks. |
| 5 | Add bounded, exact-prefix recurrent snapshots as an opt-in radix mode. | Demonstrated cache hits, agreement with cold execution, isolation, eviction and resource accounting. |
| 6 | Make the Qwen-only cutover in a separate reviewable change. Benchmark optional optimizations individually. | Replacement evidence, docs, example commands, CI and packaging work from a fresh checkout. |

The model accepts images and video, but this first release accepts **text only**. Reject unsupported media payloads and reserved media placeholders before scheduling. A later multimodal milestone needs the processor, visual encoder and merger, placeholder expansion, grid-aware positions, position deltas during decode, and media-aware cache keys. Test it against the full conditional model with images, videos, mixed batches and text continuations before claiming multimodal support. MTP, speculation, quantization, extended context beyond 262,144 and training are outside the first release.

## 2. What the review established

### Current code and obsolete tasks

| Area | Current behavior and change to make |
|---|---|
| Package | Use `python/nanosgl`, `python -m nanosgl` and parity engine `nanosgl`. [model.py](../python/nanosgl/model.py) owns layers, RoPE, packing and loading. [engine.py](../python/nanosgl/engine.py) owns `GraphRunner`. [server.py](../python/nanosgl/server.py) owns chat tokenization, scheduler messaging, HTTP and shell. Add `gdn.py` without recreating the old file hierarchy. |
| Already fixed | Preserve page-aligned table width, the effective sequence limit passed to graph capture, `rows.record_stream`, the startup stream wait, the top-k clamp, shell graph size zero, prompt validation, disconnect handling, and [Dockerfile](../Dockerfile) copying `LICENSE`. There is no `--dummy-weight` or `--dtype auto` to repair. Generate test weights in the fixture builder. |
| Loader | Preserve the per-projection shape checks, duplicate detection and complete coverage checks from PR #2. `ModelConfig.from_hf` already unwraps `text_config`. `load_weights` currently strips the wrong prefix for this checkpoint. |
| Attention | The eager FlashInfer prefill and decode wrappers already request FA2. The FlashInfer workspace still uses `empty`, and graph capture still sets a private backend field. `HybridBackend` here selects different kernels for prefill and decode. It does not select the layer type. |
| Parity | [tests/parity.py](../tests/parity.py) already uses `return_dict=False`. It implements HF, SGLang and Nano adapters. Only Nano accepts `--reference`, `--options` and `--fault`. There is no vLLM adapter. Its existing `run` assumes an HF reference denotes a local tiny checkpoint. The proposed four-engine command sequence cannot run unchanged. |

### Checkpoint and tokenizer audit

Use the [exact snapshot](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) `37561816e66b5b9153b1b64c10968c18c1e6f4a0` as the first reproducible target. Revalidate any replacement revision. I checked the [config](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json), [generation settings](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/generation_config.json), [chat template](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/chat_template.jinja) and all 18 cached safetensors headers against the [index](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/model.safetensors.index.json). This was a metadata audit. It did not verify every weight byte or run the 27B model.

| Tensor family | Entries | Payload bytes | Text engine |
|---|---:|---:|---|
| `model.language_model.*` | 850 | 51,249,200,128 | Load |
| `lm_head.weight` | 1 | 2,542,796,800 | Load separately |
| `model.visual.*` | 333 | 921,460,192 | Skip |
| `mtp.*` | 15 | 849,398,784 | Skip |
| Total | 1,199 | 55,562,855,904 | 851 tensors, 53,791,996,928 bytes, 50.098 GiB |

All 1,199 tensor headers say BF16, including `A_log`, `dt_bias` and GDN norm weights. **Every shard contains text weights.** Filter by key before fetching the tensor. Skipping the first or last file would discard required weights. Index SHA-256 is `77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df`.

| Property | Contract for this snapshot |
|---|---|
| Model | Outer `Qwen3_5ForConditionalGeneration` / `qwen3_5`, inner `qwen3_5_text`. The marketing name differs from the Transformers class. |
| Decoder | 64 pre-norm blocks, 16 repetitions of three linear layers and one full layer. Hidden width 5,120, dense SwiGLU width 17,408, epsilon `1e-6`. Untied embeddings and head. |
| Full attention | 24 query heads, 4 KV heads, width 256 each. Six queries per KV head. Bias-free, per-head Q/K norms, gated output. |
| Positions | Default RoPE, theta 10,000,000, rotary fraction 0.25, 64 rotated coordinates. Interleaved M-RoPE sections `[11,11,10]` count frequency pairs. Native maximum 262,144 positions. |
| GDN | 48 layers. 16 query/key heads, 48 value heads, both widths 128. Depthwise causal convolution width 4. FP32 recurrent state. |
| Vocabulary | 248,320 embedding and output rows. Transformers 5.19.0 reports 248,044 base tokens and 248,077 tokens including additions. IDs 248077–248319 are 243 padded rows. |
| Stop and control IDs | Text BOS and EOS 248044. Generation adds 248046 to EOS. Pad 248044. Thinking markers 248068 and 248069 are ordinary generation controls, never implicit stops. |

### Small probes performed for this review

- Under Transformers 5.19.0, the current config reader raises `AttributeError` for `text_config.rope_theta`. The EOS helper already merges three sources, but it raises on the absent root `eos_token_id`. The loaded root dtype is `None` and the text dtype is BF16.
- A four-layer random CPU Transformers model in FP32, with the geometry in section 8, produced finite logits. A full 42-token forward and cached forwards of lengths `5,17,19,1` differed by at most `1.55e-6` in absolute logits. HF retained a convolution buffer `[1,640,4]` and recurrent state `[1,12,32,32]`. This validates a proposed **reference fixture** only.
- The `gdn_step` example in section 5 ran for 17 FP32 steps on CPU with one head, `Dk=32`, `Dv=64` and nonzero initial state. Against Transformers 5.19.0's PyTorch recurrence with the same gates, the maximum absolute final-state error was below `1.5e-8`. The maximum error after applying the same FP32 gated norm to the reference outputs was below `4.8e-7`. This check excludes projections, convolution and accelerated kernels.
- On SM120 with PyTorch 2.9.1+cu128 and FlashInfer 0.7.2.post1, small BF16 probes of partial NeoX RoPE at `(head_dim, rotary_dim) = (256,64)` and `(64,16)` matched a PyTorch calculation using FP32 tables and left the tails bitwise unchanged, including at position 262143. FA2 with 24/4 heads, five KV tokens and queries of length three or one gave finite output. Maximum absolute differences from FP32 attention were about 0.0084 and 0.0064.
- Two-dimensional Gemma norm matched the BF16 cast of an FP32 calculation at widths 256 and 5,120 in the sample. Fused add-and-norm differed by up to 0.015625 from explicitly rounding the residual sum to BF16 before normalization. Preserve an unfused reference. These small observations are **not acceptance thresholds**.

## 3. Reproducible environment and input contract

### Resolve dependencies before changing the default environment

1. Save the baseline commit, current [constraints](../constraints.txt), GPU/driver versions, CPU suite result (257 tests on the reviewed tree), [parity tables](parity/README.md) and a current Qwen3-0.6B smoke report. Run Nano and HF in separate processes from the same root `.venv`. Keep external engine comparisons independent by exchanging saved reports. A reference importing Nano's GDN kernels would defeat the independent check.
2. Start the new Nano dependency trial with Python 3.12, the current PyTorch/CUDA/Triton/FlashInfer pins, Transformers 5.19.0 and [fla-core 0.5.1](https://pypi.org/project/fla-core/0.5.1/). These are **candidates**, not a tested joint lock. [Transformers 5.19.0](https://pypi.org/project/transformers/5.19.0/) requires `huggingface-hub>=1.31.0,<3.0` and `tokenizers>=0.23.1,<0.24.0`. The current Hub pin is 0.36.2. Resolve all transitive constraints, run `uv pip check`, verify imports with no GPU, then compile and exercise the actual kernels. Avoid a blind version bump based on `transformers_version` in a config file.
3. Update [pyproject.toml](../pyproject.toml), [constraints.txt](../constraints.txt), the Docker build and [CI](../.github/workflows/ci.yml) together after the trial. Make FLA imports lazy so CPU tests, help and config parsing work without CUDA. Check Transformers v5 config, tokenizer and weight naming on retained fixtures. Pin any accelerated Hub kernels by revision and record the selected callables and fallbacks. Keep the first reference run offline with known implementations.
4. Resolve one snapshot directory per run. Load config, generation settings, tokenizer, chat template, index and weights **from that same directory** across all ranks. [utils.py](../python/nanosgl/utils.py) currently downloads only `*.safetensors` for weights. Extend snapshot resolution to include the JSON, Jinja and tokenizer assets. Preflight the exact index, shards and file hashes. Record hardware, driver, package versions, model revision, options, seeds, code commit and working-tree hash in reports. Load the engines one at a time.

### Config and API changes

- In [config.py](../python/nanosgl/config.py), retain the outer architecture, validate the inner model type and build a frozen shape description. Read `text_config.rope_parameters`, including `partial_rotary_factor`. If a top-level copy inside the text config is present, require consistency. Preserve the legacy RoPE reader during transition. Reject unsupported rope types, windowed attention, bias, MoE and inconsistent dimensions for this architecture. A missing architecture must not silently select Llama.
- Treat the explicit `layer_types` list as authoritative. Check length, legal names and consistency with any supplied interval. Only synthesize the pattern for fixtures that supply an interval without a list. Count each layer type by stage from the actual list. Require an even, positive rotary width no greater than the head width, correct M-RoPE pair count, exact head ratios and a positive convolution width. Check backend shape support separately from config validity.
- Start with BF16 weights and FP32 SSM. Reject another weight dtype on this path until separately verified. Use a per-model default resolver shared by Python and CLI, including `--cache` which currently hardcodes `radix`. Resolve omitted values to `naive`, `fi`, `max_running_req=32`, `max_extend_tokens=2048` and `page_size=1` for this model. Limit the first runs to one or four rows. Preserve an explicit `cuda_graph_bs=[]`. Reject explicit radix or unverified backends until their gates pass. Initially require one rank and serial, eager execution. Enable the other modes as the corresponding tests pass.
- Add `--ssm-dtype` only when the implementation honors it. FP32 is the baseline. BF16 storage is a separate experiment with explicit casts at state boundaries, a separate memory estimate and its own reported accuracy. Keep the existing `--max-running-requests` and `--max-prefill-length` spellings.
- Read EOS via `getattr(source, "eos_token_id", None)` on both configs and the optional generation config. Normalize scalars/lists, deduplicate and range-check. Test both EOS IDs in isolation, EOS equal to pad, `ignore_eos`, length termination and no EOS text leakage. Construct attention masks from lengths, never from token equality to pad.
- Preserve all 248,320 checkpoint rows for projection and reference log-softmax. Distinguish the tokenizer's valid IDs from model padding and any extra TP padding. Reject unassigned IDs in external prompts and mask unassigned rows for user-facing sampling. Compare **raw** scores before policy masks and include a separate identical-mask comparison for generation. If a reference already masks rows, report the domain and normalize all compared rows identically or mark those scores incomparable. Do not shrink the checkpoint or use `tokenizer.vocab_size` as an EOS limit.

### Tokenization and thinking

Update `server.tokenize`, the chat request model, frontend, shell, [smoke test](../tests/smoke.py), [WildChat benchmark](../benchmark/offline/bench_wildchat.py) and tokenizer mocks. Keep `tokenize=True, add_generation_prompt=True, return_dict=False` for chats. In the v5.19 probe the default result was a `BatchEncoding`. Raw string prompts stay raw, and [LLM.generate](../python/nanosgl/llm.py) continues to accept pretokenized chats.

Expose `enable_thinking`, `reasoning_effort` (low, medium, xhigh) and a documented history policy. Pass only supplied options. The template rejects explicit `reasoning_effort=None`. Reject incompatible combinations such as effort plus disabled thinking, and chat-only options on raw prompts. Keep the template default for chats. Provide a shell switch for thinking off, and set it explicitly for bounded smoke probes. Do not inject a second assistant prefix or strip reasoning silently. Preserve prior assistant `reasoning_content` separately from visible text when supported. Test the template's `preserve_thinking` behavior and keep streaming and whole replies consistent across split markers.

A reproducible fixture is one user message with content `What is 2+2?` and the flags above. These are observations on the pinned snapshot with Transformers 5.19.0. Freeze exact ID arrays as well as lengths in tests. The default ID list serialized with `json.dumps(ids, separators=(",", ":")).encode()` has SHA-256 `0f432a0458254032320c9a9d07b93129ada0e907181577f614d9ba8e5890afa3`.

| Options | Prompt tokens | Last control IDs |
|---|---:|---|
| Omitted or explicit `xhigh` | 59 | `248068, 198` |
| `medium` | 17 | `248068, 198` |
| `low` | 47 | `248068, 198` |
| `enable_thinking=False` | 19 | `248068, 271, 248069, 271` |

Also cover system turns, multiple user and assistant turns, Unicode, empty inputs and invalid options. Test against the pinned tokenizer independently of Nano's helper. Count context after rendering.

## 4. Model construction and strict loading

Keep [model.py](../python/nanosgl/model.py) as the composition point, [attention.py](../python/nanosgl/attention.py) for paged full attention and a single new `gdn.py` for recurrent state, the GDN block and kernel adapters. Reuse the dense MLP, embeddings, row-parallel outputs and LM head. Avoid an import cycle between `model.py` and `gdn.py` by passing the existing projection helpers at construction or using a local import as the current MoE path does.

**Three indices per layer.** Select the kind by the global layer number. Use the stage's local module number for parameter names. Independently assign a compact local KV or recurrent index by counting preceding layers of that kind on the stage. For example, global layer 3 is full layer 0 on one rank, layer 4 is linear layer 3, and layer 63 is full layer 15. Build one RoPE table per stage containing full attention. Pass batch metadata and the recurrent pool explicitly to the model. Persistent mutable state belongs to the engine and must never appear in the checkpoint parameter list.

**Load in this order.**

1. Walk the index in deterministic shard order. Validate key-to-file membership against the headers and reject missing, duplicate, malformed or unexpected keys. Allow a single unindexed file for a tiny fixture. Skip only recognized visual and MTP namespaces for this model. Normalize `model.language_model.X` to `model.X` before `_stage_key`, keep `lm_head.weight` intact, then apply `_packed_target`. Validate global layer numbers before filtering out another stage.
2. Derive expected shapes from config and the destination layout. Validate full shapes **before** taking any TP slice, including replicated KV heads. Preserve each distinct source's identity when loading a packed destination. Some mappings, such as `in_proj_qkv`, fill three separate slices. Track required slices as well as total elements. Reject both an unknown tensor and a missing slice even if some other tensor has the right total size.
3. Populate the table below. Copy directly into the target device allocation a tensor or slice at a time. Upcast `A_log` once on load into an explicitly FP32 parameter. Keep other disk dtypes unless a measured need dictates otherwise. Do not create a full GPU state dict or a second copy of the text tower. Check all expected parameters on each rank and the union of rank ownership.

| Source, omitting layer prefixes | Shape at TP=1 | Destination and split |
|---|---|---|
| `embed_tokens.weight`, `lm_head.weight` | Each `[248320,5120]` | Separate vocabulary shards on first and last stages. |
| `input_layernorm`, `post_attention_layernorm`, final `norm` | Each `[5120]` | Replicated zero-centered scales. |
| MLP gate and up, down | Two `[17408,5120]`, one `[5120,17408]` | Slice gate and up separately by rows and pack them. Slice down by columns, then reduce partial outputs. |
| Full `q_proj`, `k_proj`, `v_proj` | `[12288,5120]`, twice `[1024,5120]` | Pack `[14336,5120]`. Split Q by complete `[head,2,256]` groups, preserving the gate beside its query. Split or replicate K and V by head. |
| Full `q_norm`, `k_norm`, `o_proj` | Twice `[256]`, `[5120,6144]` | Replicate the norms. Slice output columns by local query width. |
| GDN `in_proj_qkv`, `in_proj_z` | `[10240,5120]`, `[6144,5120]` | Split the first into rows `2048,2048,6144`. Shard Q, K, V and Z independently, then concatenate locally. Total packed rows 16,384 before TP. |
| GDN `in_proj_b`, `in_proj_a` | Each `[48,5120]` | Pack local B then A. The two outputs have different nonlinearities. |
| GDN `conv1d.weight` | `[10240,1,4]` | Verify the singleton group axis, squeeze it and shard the Q, K and V channel groups independently. |
| GDN `A_log`, `dt_bias`, `norm.weight`, `out_proj` | `[48]`, `[48]`, `[128]`, `[5120,6144]` | Split the first two by value head, replicate the plain scale, and row-parallelize the output projection. |

Begin with separate linear operations in the test oracle. Validate each packed GEMM against those outputs and test reconstructing sentinel-filled tensors on CPU. A global `chunk(tp)` on QKV or on the convolution channels gives the wrong rank layout even when every shape matches.

## 5. Numerical contract

Use the [pinned Transformers implementation](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py) for model semantics. Maintain a short independent PyTorch oracle for the recurrence and an explicit rounding policy for every optimized path. Disable TF32 when checking FP32 matrix math. Record the accumulation and cast points. A library function with the same name can choose another kernel or precision.

### Full layer

1. Apply the pre-attention RMS norm. For the two decoder norms, final norm and Q/K norms, compute `x32 * rsqrt(mean(x32²) + eps) * (1 + w32)` and cast once to the input dtype. Never pre-add one to the stored BF16 parameter. Start with explicit residual addition. Compare the running residual and normalized result before enabling [FlashInfer's fused Gemma norm](https://docs.flashinfer.ai/api/norm.html).
2. For `T` new tokens split the packed projection into local widths `2*Hq*D, Hkv*D, Hkv*D`. View the first slice as `[T,Hq,2,D]` and take Q and gate along axis 2. Normalize Q and K independently over each head. Use contiguous `[T*heads,D]` inputs to the 2-D Gemma kernel and retain its returned values. A reshape of a strided view may copy. Leave the gate and V untouched.
3. For text, the three M-RoPE axes use the same logical position. Interleaving selects equal frequencies. For `R=64` compute `inv[i] = theta ** (-2*i/R)` for `0 <= i < R/2` and angles `position * inv[i]`. Rotate pairs `(i, i+32)` in the first 64 coordinates and preserve coordinates 64–255. Use FP32 concatenated cos/sin tables, logical absolute positions and [NeoX partial RoPE](https://docs.flashinfer.ai/generated/flashinfer.rope.apply_rope_with_cos_sin_cache_inplace.html). Size the table to the configured context cap. Compare with HF at large offsets, allowing for HF's cos/sin casts.
4. Store rotated K and unrotated V in the compact full-layer KV pool, including the current token. Apply causal GQA with scale `1/sqrt(256)`, respecting cached prefix lengths. A query at offset `j` in a chunk can see through `old_len+j`. Disable a second rotary transformation in the attention backend. Multiply each output coordinate by `sigmoid(gate)`, flatten the heads and project 6,144 channels back to 5,120. The config's `output_gate_type="swish"` does not override this sigmoid.
5. Apply the residual, second pre-norm and `down(SiLU(gate_proj(x)) * up_proj(x))` with its residual. The linear layer below replaces only the attention branch. Preserve the current delayed residual contract. Send the branch output and the running residual separately across a PP boundary. Their next addition happens in the next layer's input norm or in the final norm.

### Gated DeltaNet layer

Keep the following recurrence in the tests. Each request and value head owns a matrix of shape `[Dk,Dv]`. Columns contain value features. All products below refer to one logical sequence, in token order.

- Project to QKV, Z, B and A. After packing, split QKVZ into 10,240 and 6,144 channels, and BA into 48 and 48. Only **raw QKV** goes through the causal convolution.
- For channel `c` compute `SiLU(sum(w[c,j] * raw[t-3+j,c] for j in 0..3))`. Use the previous three raw inputs, left-padded with zeros at a fresh start. Preserve the last three entries of `concat(old_history, raw_chunk)`, even for chunks of length one or two. Never cross a sequence boundary. HF's [cache implementation](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/cache_utils.py) can retain four entries. Compare just the trailing three. A parallel convolution kernel must finish reading old history before overwriting it. Use a separate update or an independent output buffer if multiple programs read the same history.
- Split convolved channels into Q, K and V. For value head `h` use Q and K head `h // 3`. A bit shift cannot implement this grouping. Use a test with distinct head sentinels. Map Z, B, A, `dt_bias` and `A_log` by value head.

```python
import torch
import torch.nn.functional as F


def gdn_step(q, k, v, z, a, b, A_log, dt_bias, weight, state, eps=1e-6):
    """One token and one value head, with all inputs in FP32 or all in FP64."""
    q = q * torch.rsqrt(q.square().sum() + 1e-6) / q.numel() ** 0.5
    k = k * torch.rsqrt(k.square().sum() + 1e-6)
    g = -A_log.exp() * F.softplus(a + dt_bias)
    beta = b.sigmoid()
    decayed = g.exp() * state  # [Dk, Dv]
    prediction = k @ decayed  # [Dv]
    correction = beta * (v - prediction)
    state = decayed + torch.outer(k, correction)
    o = q @ state  # read after updating
    y = o * torch.rsqrt(o.square().mean() + eps) * weight * F.silu(z)
    return y, state
```

Normalize and gate over each value head, then concatenate and apply `out_proj`. The GDN norm uses **plain** weight. Use FP32 for the mathematical oracle, including the gate and normalization. Explicitly record where the model implementation casts activations to BF16.

**Keep three comparisons separate.**

| Comparison | Purpose |
|---|---|
| FP32 recurrence versus a small FP64 loop | Establish the equation, state orientation, decay sign, scale and head mapping independently of any HF/FLA shared code. |
| Native HF and SGLang versus Nano | Measure deployed behavior. HF 5.19.0 calculates `b.sigmoid()` in the projection dtype and its fallback gated norm casts the normalized activation back before applying weight. [SGLang 0.5.23 gating](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/kernels/ops/attention/linear/fused_gdn_gating.py) and its [packed decode](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/kernels/ops/attention/fla/fused_recurrent.py) can also round beta before storing FP32. Inspect the actual dispatch. |
| Nano FP32 gates versus an explicitly rounded variant | Use FP32 `a + dt_bias`, exponent, softplus and sigmoid in both Nano paths. Measure the effect of beta rounding and gated norm casts separately. If the policy exceeds native tolerances, isolate the first differing layer and retain a reference-compatible diagnostic mode. Never change the reference silently. See [SGLang's precision report](https://github.com/sgl-project/sglang/issues/38975). |

### Kernel integration

Use unfused convolution and the recurrence above first on tiny inputs. For full-size eager runs, use a validated accelerated implementation. Keep the slow oracle in tests. The [SGLang SM120 cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx) motivates FA2 for full attention and Triton for GDN. SM120 support depends on the exact kernel, version and state dtype.

- **Prefill.** For [FLA 0.5.1](https://github.com/fla-org/flash-linear-attention/blob/v0.5.1/fla/ops/gated_delta_rule/chunk.py), present contiguous Q,K `[1,T,Hk,Dk]`, V `[1,T,Hv,Dv]` and natural-log `g` and post-sigmoid `beta` `[1,T,Hv]`. Pass fresh cumulative lengths `[0,n0,n0+n1,...]` over **new** tokens, int64 on device plus the matching CPU vector if used. Gather previous states into `[N,Hv,Dk,Dv]` and supply zeros for fresh rows. Set `state_v_first=False`, `output_final_state=True`, `use_qk_l2norm_in_kernel=True`, `use_gate_in_kernel=False` and `use_beta_sigmoid_in_kernel=False`. Use the default query scaling once. Verify that the installed kernel accepts ratio three, FP32 gates and FP32 final state. If needed expand both Q and K with `repeat_interleave` for a correctness baseline. Scatter using `index_copy_` into the owning pool. An advanced-indexed tensor followed by `copy_` can write a temporary.
- **Decode.** Compare [FLA's recurrent path](https://github.com/fla-org/flash-linear-attention/blob/v0.5.1/fla/ops/gated_delta_rule/fused_recurrent.py) with explicit gather/scatter against the oracle. Then add an indexed Triton update for one token per active row. Each program owns a disjoint value tile, reads the full key dimension for the prediction, updates in place and writes its output tile. Load and validate the slot before computing pointers. Padded rows write zero output and no state. Do the four-tap convolution update first. Test state transfers in both directions. Some SGLang kernels use `[Dv,Dk]`. A square matrix hides this error, so test a nonsymmetric initial matrix and a rectangular oracle case.
- **Metadata.** Use a fresh immutable lengths tensor per prefill batch. [FLA's index helpers](https://github.com/fla-org/flash-linear-attention/blob/v0.5.1/fla/ops/utils/index.py) can [cache by tensor identity](https://github.com/fla-org/flash-linear-attention/blob/v0.5.1/fla/utils/_decorators.py). Reusing and mutating lengths risks stale offsets. Test identical token counts with different boundaries. Perform layout conversions explicitly. A split of QKVZ can have the original row stride.
- **Later options.** Benchmark FlashInfer GDN only after testing its version-specific decay convention, layout, sentinel and state dtypes on both paths. A wrapper can expect `exp(g)` where FLA accepts `g`. Never assume slot zero is disposable. Keep the same recurrence contract across implementations.

## 6. Execution, ownership and capacity

### One slot per live request

In [core.py](../python/nanosgl/core.py) give `Batch` a small immutable description of the GDN work. Build it from the same real requests as the paged attention metadata, before any `advance_after_forward` call. Reuse one construction helper for scheduler batches and engine warm-up.

| Field | Meaning |
|---|---|
| `slots` | Device int32, one real `table_idx` per sequence. Use `-1` for padded decode rows. Keep `batch.rows` as the existing int64 index into `next_tokens` with its own valid dummy row. |
| `cu_seqlens` | Prefill-only cumulative new-token counts, ending at `T`. Preserve the CPU copy until its asynchronous transfer completes. |
| `old_lengths`, `has_initial_state` | Freeze the processed lengths at submission. A positive length requires a previous chunk of this request or a restored matching snapshot. |
| Optional restore/save descriptors | Snapshot ID, destination row, row generation, exact prefix length and ownership. Never infer an old batch's boundary from a later mutable `Request`. |

[engine.py](../python/nanosgl/engine.py) owns `RecurrentStatePool` with `conv[Llin,N,C,W-1]` in model dtype and `ssm[Llin,N,Hv,Dk,Dv]` in FP32. Dimensions are stage- and rank-local. Use `N=max_running_req` when the sentinel is fully masked. Use a separate pool for snapshots. In [kvcache.py](../python/nanosgl/kvcache.py), allocate `MHAKVCache` for the local **full** layers only. Keep the existing extra page and dummy table row for paged attention.

| Transition | Required behavior |
|---|---|
| New request | Reserve a row and whole KV pages up to `max_total_len-1` as today. Ignore any prior contents of that row on *every* linear layer. Clear once on the engine stream or explicitly use zero initial state in both kernels. Multiplying poisoned state by zero does not eliminate NaNs. |
| Chunk continuation | Consume exactly `[old_len, end)`. Read the previous states, write updated states and KV, and discard intermediate sampled tokens. A one-token prefill can be fresh, continued or restored. Dispatch from phase and metadata. |
| Decode | Feed the previous sampled token only. Update states once. The most recent sampled token has no state until the next forward consumes it. |
| Abort, EOS, length or failure | Retire the logical owner exactly once. Release its pages, handle, reservations and row. Reject stale completions by request identity. The next owner must initialize both states before reading. Drop any pending snapshot for a cancelled generation. |
| Padded row | Use safe dummy KV storage and no recurrent reads or writes. Guard `-1` **before** indexing. PyTorch would otherwise select the last live row. Set finite dummy outputs. |

For example, prefill a five-token prompt as `[0,3)` then `[3,5)`. The corresponding states represent 3 then 5 tokens. The first output is sampled from token 4. Only when that output is fed back at position 5 does the state advance to 6. An exact five-token snapshot alone cannot supply the missing next-token logits.

### Streams, capture and full attention

- [Scheduler.step](../python/nanosgl/scheduler.py) may launch the next forward before retiring the previous one. Schedule all recurrent reset, restore, update and snapshot copies **on the engine stream** in that order relative to the owning forward. `_admit` only assigns ownership. A scheduler-stream clear can overtake an in-flight decode. Preserve the startup wait, per-batch engine wait, batch lifetime, and `record_stream` for tensors used past the completion event. Protect any new asynchronous use similarly.
- Use `FlashInferBackend` for full layers. Keep the existing one-token FA2 view regardless of allocator page size, physical slot offsets, causal extension and the host staging event. Zero the workspace on first use. Prefer the public [graph-capable decode wrapper](https://docs.flashinfer.ai/api/attention.html) with `use_cuda_graph=True`, `backend="fa2"` and the three version-matched `paged_kv_*_buffer` arguments. Probe the pinned signature before replacing the older graph wrapper. Avoid relying on private `_backend` mutation. Check 24/4 GQA in eager and captured decode, including tensor-core selection on each local rank.
- In `GraphRunner` capture fixed addresses for input IDs, positions, output locations, plan buffers, logits and an int32 slot vector. Warm up the real kernels before capture. Use an isolated safe KV destination for dummy writes and all `-1` slots during capture. Avoid aliased concurrent stores to live KV. For every replay overwrite **all** padded entries, including the tail of a smaller batch after a larger one. Ensure the captured model reads those static addresses. No Python reads of CUDA values, dynamic-sized filtering or CPU decisions inside the graph. Keep prefill eager.

### Memory worksheet

All sizes below exclude allocator and runtime overhead. Use binary units. The following is for one rank with all layers.

| Allocation | Calculation | Size |
|---|---|---:|
| KV per token | `2 × 16 × 4 × 256 × 2` bytes | 64 KiB |
| KV for 65,536 / 262,144 tokens | `tokens × 64 KiB` | 4 / 16 GiB |
| Recurrent matrices per slot | `48 × 48 × 128 × 128 × 4` bytes | 144 MiB |
| Convolution history per slot | `48 × 10240 × 3 × 2` bytes | 2.8125 MiB |
| FP32 state plus history | 16 / 32 / 33 / 256 slots | 2.294 / 4.588 / 4.731 / 36.703 GiB |
| Alternative BF16 state plus history | `72 + 2.8125` MiB per slot | 74.8125 MiB |
| FP32 RoPE table at native cap | `262144 × 64 × 4` bytes | 64 MiB |

The proposed 4.59 GiB covers 32 slots, not 33. With a dedicated dummy recurrent slot budget the extra 146.8125 MiB explicitly. The model's maximum sequence length is a per-request cap. A larger aggregate KV pool does not extend it.

1. Allocate weights, page table, RoPE, backend workspaces, live state and any fixed snapshot budget **before** measuring free memory for KV. Include query indices and graph plans at the largest allowed batch. Cap table width at the configured sequence limit rounded up to whole allocator pages. Preserve `page_table_width`. If a kernel needs two alignments, use their least common multiple.
2. `_measure_prefill_memory` bypasses the scheduler. Give warm-up requests distinct real recurrent slots, valid metadata and a temporary KV allocation with disjoint writes. Cover one long sequence, ragged chunks, many short sequences, continuation state gather/scatter, sampling, concurrent metadata and the largest padded decode. Release temporary buffers and reset state. Measure graph allocations and peak scratch, including non-PyTorch usage. Keep a reserve for capture and confirm headroom afterward.
3. For one GPU let `F0` be initial free bytes and `F1` free bytes after permanent allocations. A conservative available budget is `F1 - (1-ratio)*F0 - peak_transient - extra_reserve`. Count each cost once. Divide by `page_size * bytes_per_token`, round down, subtract a dummy page, and reject an unsafe override. Check the resulting effective context and number of usable pages. Report the breakdown. Never promise a fixed 490k-token capacity from nominal VRAM.
4. For multiple ranks, account for the ranks sharing each GPU, sum their local per-page costs and reserve their simultaneous peaks. Agree on a common safe logical page count by reduction. A conservative maximum local layer count and maximum peak per rank are acceptable. Avoid dividing by zero on a stage with no full layers. Verify post-capture free bytes and a worst-case step before advertising the limit.

### Parallelism

Keep TP and PP mutually exclusive as in [distributed.py](../python/nanosgl/distributed.py) and `Config`. TP requires whole local Q heads, GDN key and value heads, divisible MLP width and supported KV splitting or replication. With TP=8 the real model has three Q heads and one replicated KV head per rank. Verify adjacent rank assignment and local FA2 support. Use the existing reductions, vocabulary gather, single sampling rank and broadcast.

For PP use `stage_layers` over global block numbers. Preserve the two separate tensors sent at the stage boundary. A four-layer fixture split over two stages puts **zero full layers** on stage 0. Skip local FA2 plans, physical KV storage and RoPE there, while retaining identical logical page ownership and collective order on all ranks. Handle zero linear layers symmetrically. Require deterministic row, eviction and restore decisions on every rank. Do not let per-rank event timing choose different prefixes.

## 7. Hybrid prefix reuse, after cold parity

Keep `naive` as the default until this entire section passes. The current `KVCacheManager.cache_req` inserts whole-page prefixes at prefill retirement and completion. Under overlap, by then the GPU may already have processed another token. **Never attach the current recurrent state to a rounded-down KV length.**

1. Add a bounded pool of immutable snapshots distinct from live rows. A snapshot contains every local linear layer's convolution tail and recurrent matrix, plus prefix length, generation and ownership. Budget it at startup. One full FP32 snapshot costs 146.8125 MiB, equivalent to 2,349 KV tokens. Keeping 1,024 snapshots at 256-token intervals would consume 146.8125 GiB. Start with a small explicit cap, such as four snapshots (587.25 MiB), and compare benefit with that memory spent on KV.
2. Initially take at most one prompt checkpoint. Choose stride `S` divisible by allocator page size and `p = floor((prompt_len - 1)/S) * S`. Skip zero, already restored boundaries and unavailable snapshot slots. End a prefill chunk **exactly** at `p`, even if that leaves unused budget. Stop filling the batch there to preserve the scheduler's partial-request reservation rule. For a 600-token prompt with stride 256, snapshot after token 511 and process 88 more tokens. An exact 512-token prompt needs at least one recomputed token, so its latest eligible boundary is 256.
3. Save immediately after the designated forward on the engine stream, before a lookahead update. Use the batch's frozen prefix length and row generation. Pin the underlying pages until publication or cancellation. Publish the completed KV handle and recurrent snapshot atomically. Use ordered stream dependencies and deterministic publication points across ranks. Avoid exposing a node with incomplete state.
4. Match the deepest *complete* snapshot at or before `prompt_len-1`. Fall back to an earlier one or zero. Pin it, install the matching KV pages and copy states into the private live row before processing the suffix. Never update a shared snapshot in place. Track pins through asynchronous copies. Disable automatic insertion of longer KV-only tails for the new path until there is a dedicated policy for them.
5. When `_split_edge` splits a compressed edge, the child retains its original endpoint snapshot. The new parent has no snapshot. For simultaneous inserts use one deterministic winner. Release the duplicate snapshot once and preserve the existing KV deduplication, row rewriting and lock rules. A live request that retains private KV must not be freed as if it shared tree pages. Evict only unpinned resources. Losing a snapshot makes that endpoint ineligible for future matches. Test snapshot and page exhaustion independently.
6. Extend integrity checks. At idle all live rows are free, no snapshot is in flight, `free pages + tree pages = page capacity` and `free snapshots + resident snapshots = snapshot capacity`. Check uniqueness, ownership and refcounts, not just sums. All pages and snapshots must be free **after a flush**. Verify duplicate prompts, forks inside compressed edges, eviction during restore, abort during save, and repeated allocation of the same row. Record real hit lengths, restored slot IDs and suffix work. Equal outputs on two cold misses do not demonstrate reuse.

## 8. Validation ladder

### A. Offline CPU tests and a tiny reference

Extend [test_model.py](../tests/test_model.py), [test_engine.py](../tests/test_engine.py), [test_scheduler.py](../tests/test_scheduler.py), [test_kvcache.py](../tests/test_kvcache.py) and [test_server.py](../tests/test_server.py). Add `tests/test_gdn.py` for the mathematical contract. Use small committed config and token fixtures with revision and hash metadata. Normal CI must need neither model downloads nor GPU imports from FLA.

- Parse the exact geometry above. Exercise missing outer fields, optional generation settings, layer counts, positions 0 and 262143, illegal positions, partial rotation tails, invalid gates, incompatible TP sizes and unsupported API options. Validate `1+w` near ±0.001 with BF16 inputs chosen so premature rounding changes outputs.
- Build synthetic safetensors with per-head and per-channel row markers, nonzero norm offsets, mixed packed projections, BF16 GDN scalars, a vision key and an MTP key. Test missing or duplicate sources, extra keys, wrong layer kinds, row-count cancellation, reversed B/A, wrong groups and index errors. Reconstruct TP=2 and TP=4 and PP=2 slices. Include an explicit replicated-KV case. Use a separate TP=4 fixture since six query heads cannot divide by four.
- Exercise the state machine with sentinel and poisoned slots, continuation after a one-token chunk, simultaneous new and resumed requests, graph padding rows, cancellation during prefill, late completions, early EOS with lookahead and request ID reuse. Verify ownership before and after each step. Test page sizes 1 and 16, including unaligned context caps.
- Extend [make_tiny_checkpoints.py](../tests/make_tiny_checkpoints.py) with `Qwen3_5Config` and `Qwen3_5ForConditionalGeneration`. Start from the pinned config, use seed 0, `[linear,linear,linear,full]`, hidden 256, intermediate 512, Q/KV 6/2, head width 64, rotary width 16 and sections **`[3,3,2]`**. Use 4/12 GDN heads of width 32, width-4 convolution, context 4096 and untied weights. Set the visual depth to 1, width 64, four heads, intermediate 128, output width 256 and 64 position embeddings. Do not instantiate a default large vision tower.
- For the CPU probe use vocabulary 512, BOS/EOS 1/2, vision start/end 501/502, image/video 503/504 and no MTP. Test IDs 20–61 inclusive. For the saved fixture supply a matching small tokenizer, valid control IDs, a chat template and generation config, or run an explicitly labelled ID-only fixture. Do not feed real 248k token IDs to the tiny model. Save BF16 and re-read headers, verify the emitted names, deliberately populate otherwise zero norm offsets, and retain an independent FP32 oracle constructed from the same rounded weights. Exercise actual visual skipping and synthetic MTP skipping separately.

### B. GPU kernels and integration

| Test | Inputs and required observations |
|---|---|
| Single-layer recurrence | Both tiny and 16/48 × 128 geometry. Compare full prefill of 200 tokens, chunks of lengths `37,63,1,99`, and 10-token prefill plus 190 decodes. Compare every output, raw history and final matrix. Check intermediate states by stopping at each boundary. Use fresh and nonzero initial states. |
| Ragged isolation | Lengths `[5,73,1]` then `[1,5,73]` with identical total length, permuted nonadjacent slots, mixed fresh and resumed rows. Compare to independent one-row runs. Include lengths 1, 2, 3, 4, 63, 64 and 65. Poison inactive slots and verify unchanged bytes. |
| Graph replay | Replay full size 4, then 1 padded to 4, then 3 and 4 with different slot permutations. Inspect real slot zero, last live slot and dummy buffers. Check captured and eager logits and states after every token. Repeat with overlap and early cancellation. |
| Tiny end to end | Serial eager first, then chunks of 17, graphs `[1,4]`, padding-only `[4]`, overlap alone and combined. Compare TP=2, PP=2, then BF16 state as a separate ablation. Include an all-linear PP stage. Check matching-rank decisions. Claim bitwise equality only for unrounded tensors when the exact math and reduction order are identical. |
| Real model | Start with one short prompt. Then use multi-request mixed lengths, repeated prompts, 512 and 2048 prefill budgets, graphs, overlap and the long probes below. Run each configuration in a fresh process. A long single chunk beyond the configured budget is a separately measured experiment. |

Run the CUDA tests as an explicit GPU suite. Report cold JIT time separately from steady-state time. Do not require a ten-second cold compile. Include first-difference diagnostics by layer, token, head, slot, dtype and chunk. Compare the post-convolution values, `g`, `beta`, normalized Q/K, state, output gate, residual and logits in that order on failure.

## 9. Parity protocol and release decision

### Make the comparison meaningful

The current v3 harness has a useful feature worth preserving. It intercepts Nano's sampler and records logits **before** returning a predetermined token. It also projects prefill hidden rows with an evaluation hook. Extend these mechanisms without adding test-only branches to the production forward.

**Use one manifest per experiment.** Give each case a stable ID and store model and tokenizer hashes, rendering options, input IDs `P`, fixed continuation IDs `C`, mask policy, score positions, stop fixtures, expected lengths and per-case budgets. Require all engines to consume the identical IDs. Separately record the tokens each engine would produce from the original chat. A forced-ID run alone cannot catch a tokenizer bug.

Use four distinct kinds of evidence.

| Track | Procedure | What it proves |
|---|---|---|
| Prompt scoring | Score `P[1:]` on the preceding prompt tokens, including chunk seams. Drop only the unscorable first token. | Alignment, causal masking, positions and prefill distributions. |
| Cached continuation | Take `C[0]` from the last prefill row. Feed `C[j-1]` to a real cached decode to score `C[j]`. Record the unmodified target log-probability before forcing the next input. | Correct continuation across kernels, state updates and graphs. |
| Full-prefix control | Score `P+C` in a separate causal prefill, or recompute short prefixes without cache. | A second method for scoring the same history. Label this as rescoring. It does not exercise decode. |
| Free generation and stops | Run independent greedy sequences, plus a separate fixed-history stop replay that includes both EOS values, ignored EOS and a length limit. | Distinguishes numerical branching at a near tie from termination policy. Compare free tokens only through the first divergence. |

For lengths `p` and `c` require exactly `p-1+c` scored targets, including `c-1` actual decode steps. For example, five prompt tokens and three continuation tokens give four prompt scores, one first-output score and two decode scores. Check target IDs and indices for every row. A forced output must be accompanied by its original score, which can be far below the top five. Test an unlikely token explicitly. Reject masked one-hot scores, truncated traces, missing observations, NaNs and infinities in raw scores. Record top five by probability independently of the requested target.

### Reference adapters

1. **SGLang.** Refresh the saved report in a version-pinned SGLang container. Start from the existing 0.5.23 adapter, with `attention_backend="flashinfer"`, Triton for both linear phases, `mamba_ssm_dtype="float32"`, radix, speculation, overlap and graphs disabled. Verify the [actual backend selection](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/layers/attention/linear/gdn_backend.py) from logs. Use the pinned prompt IDs, greedy sampling, no sampling filters, `ignore_eos=True` and raw input/output log-probs. For the real model let SGLang's emitted tokens define `C`. It then scores the canonical decode trajectory natively, without needing a new forcing API. Use separate free runs with EOS enabled.
2. **Transformers.** Use `Qwen3_5ForConditionalGeneration` explicitly and verify the loaded text keys. Avoid guessing how `AutoModelForCausalLM` maps the outer config. Use eval, inference mode, explicit BF16, documented attention implementation and a new cache per sequence. Feed the frozen `C` one token at a time. Also recompute short prefixes with `use_cache=False`. HF can author the tiny cases and separate adversarial histories. Inspect the [kernel selection paths](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/integrations/hub_kernels.py) and record actual cache dtypes. Installing FLA does not prove dispatch. An eager NaN report from another version warrants a finite-value probe. If a reference fails, save the failure, diagnose the first bad layer and rerun a labelled alternative. Never replace nonfinite values with zeros.
3. **Nano.** Run the same manifest under serial eager, chunked-only, graph-only, overlap-only and combined configurations. Score one sequence at a time for diagnosis, then add a batched forced run with per-UID cursors. Advance a cursor only for real outputs. The current single-request hook cannot score a ragged batch by looking only at `reqs[0]`. Under TP all ranks must participate in head gathers. Record final scores on the sampling rank. Under PP only the last stage has a head. Keep logit capture outside graph replay.
4. **vLLM.** Implement a new isolated adapter. Probe a pinned build for [trace replay](https://docs.vllm.ai/en/latest/configuration/engine_args/#--enable-trace-replay) and its [sampling constraints](https://github.com/vllm-project/vllm/blob/main/vllm/sampling_params.py). Try `enable_trace_replay=True`, `logprobs_mode="raw_logprobs"` and `trace_decode_token_ids=C` with `n=1`, `logprobs=5`, `ignore_eos=True` and `max_tokens=len(C)`. Request prompt log-probs in a separate run with prefix caching off. Verify the unlikely-token test and that the engine actually returns the forced history. If replay is unavailable, compare a second native vLLM trajectory by replaying it in HF and Nano. Publish it as a paired comparison. Mark four-way cached decode incomplete until all four score the same trajectory.

**Long-range coverage.** Keep the current chat and raw cases. Add exact lengths 4,096 and 8,192 with position-sensitive retrieval and a nonrepeating suffix. Include a separate 512–2,048-step forced continuation. A long prompt followed by only 31 decode steps is weak evidence about recurrent drift. Use a 16,384-token context and sufficient physical pages for these cases, or compute a larger limit from `max(p+c, p+stop_budget)` and batch reservations. An 8,192-token prompt cannot generate in an 8,192-token context. Run separate high-position and near-native-cap tests before claiming full-context support.

**Bound the scoring memory.** One FP32 `[8192,248320]` logit tensor costs 7.58 GiB before log-softmax. Tile the HF and Nano vocabulary projection over small groups of token rows, compute FP32 log-softmax, gather targets and selected top rows, then release the tile. For HF use the final normalized text states and the actual output head, checking tiled scores against a short ordinary forward. Use last-row-only logits for cached steps. Avoid retaining logits for the whole decode. Preserve scores at chunk seams and early, middle and late windows in addition to the current final 288 rows.

### Acceptance rules

- **Hard failures.** Any missing/duplicate weight, wrong tokenization, target or score count, clipped budget, invalid raw value, wrong fixed-history stop decision, illegal state access, mutated inactive row, lost page or snapshot, failed reference control or silent fallback invalidates the run. Compare integer IDs, untouched memory and resource accounting exactly.
- **Arithmetic.** For modest deterministic FP32 fixtures start with `atol=1e-5, rtol=1e-5` against the independent loop. Include adversarial small norms, saturated gates, nonzero initial states and rectangular state tests. For BF16 record maximum and RMS output error, state relative L2 error with an absolute floor near zero, and the worst sequence and position. The proposed blanket `0.01` output and `0.001` state maxima are diagnostics until measured across kernels and lengths.
- **Real-model distribution.** Start with the existing dense limits as provisional alarms. They are median absolute target log-probability error 0.06 over uncertain positions, overall maximum 0.75, decode maximum 0.20, maximum top-token flip gap 0.5, and mean/maximum top-five KL lower bounds 0.001/0.05. A lower bound cannot certify full-distribution KL. Compute exact KL on selected full rows where possible. Record median, p95, p99 and maximum by prompt, phase and length window. Inspect the first divergence and its margin. Measure free greedy agreement separately.
- **Freeze before release.** Separate calibration and held-out prompts. Establish native reference-to-reference spread on identical histories, repeatability and the effect of precision choices first. Predeclare a versioned limit file for the target and a tighter envelope for Nano eager versus optimized. Keep the dense alarms until a documented cause justifies changing one. Record clean and faulty distributions. A candidate that exceeds a gate remains blocked pending diagnosis and a new held-out run. Missing comparison coverage is reported as incomplete. Do not tune acceptance from the candidate being evaluated.
- **Prefix smoke.** First run repeated cold `naive` requests to test reset. For `radix` assert nonzero snapshot reuse and reduced prefill work. Compare cold and restored logits on forced identical continuations, with worst per-row mean absolute shift below the current 0.25 ceiling and within the tighter calibrated envelope. Include repeated hits, duplicate prompts and a diverging suffix. Compare acquired state directly, since a small mean logit shift can hide a wrong slot.

### Deliberate faults

Use test-side injections in isolated processes. Confirm the fault executed, the matched clean run passed, and the specific expected metric failed. A crash, changed input or malformed report is not a successful detection. For graphs, install the mutation before capture or mutate a replay input.

| Perturbation | Evidence the test must examine |
|---|---|
| Full output sigmoid replaced by SiLU | Gate vector and post-attention residual, then forced scores. |
| Omit the Gemma offset or round it early | Nonzero-scale norm probe and first divergent layer. |
| Rotate all 256 coordinates or shift decode positions | Bitwise tail check plus high-position Q/K and decode scores. |
| Round beta through BF16 | Compare one gate with a nonrepresentable FP32 sigmoid and long-run matrix drift against the FP32 policy. Record as a precision ablation if native references do the same. |
| Clear convolution history at a seam | First three post-seam convolution outputs and continuation scores. |
| Transpose state, use an adjacent slot, or attach a later state to earlier KV | Asymmetric state, cross-request isolation and restored-prefix tests must detect each independently. |

## 10. Reports, cutover and definition of done

### Extend the existing commands

Keep `dump`, `compare`, `run` and `table`. Add explicit model source (`hub` or `tiny`), manifest, reference adapter, options, variants, planned faults and limits to each entry of `MODELS`. Change validation and [test_parity.py](../tests/test_parity.py) together. Use a new report version with the manifest hash, per-track coverage, score domain, kernel versions and options, exact counts and unrounded precision for gates. Retain a v3 reader for the archived reports. Never interpret an old native continuation as a new fixed-history run. Check in compact, reproducible numerical evidence, excluding model weights.

The following commands cover both V0 and the proposed prefix-cache milestone.
V0 stages hybrid runs under `.parity` and leaves the published tables untouched.
The `radix` comparison requires a future implementation of recurrent snapshots.

```bash
source .venv/bin/activate
python -m pytest -q
ruff check .
ruff format --check .

# Stage new Qwen reports, then regenerate the earlier models' tables.
python tests/parity.py run tiny-qwen3-5
python tests/parity.py run qwen3.8-27b
python tests/parity.py table

# Point MODEL at the pinned local snapshot. Run cold mode before radix.
python tests/smoke.py --model "$MODEL" --cache naive --report /tmp/qwen38-cold.json
# After the prefix-cache milestone
# python tests/smoke.py --model "$MODEL" --cache radix --compare /tmp/qwen38-cold.json
python -m nanosgl --model "$MODEL" --attn sdpa --cache naive --shell \
    --max-prefill-length 2048 --max-seq-len-override 16384 \
    --cuda-graph-max-bs 0 --disable-overlap
```

- Store results under `docs/parity/tiny-qwen3-5/` and `docs/parity/qwen3.8-27b/`. Include the manifest, native and forced reports, `nanosgl.json`, isolated variants, combined graphs/overlap, distinct precision ablations and `broken-*.json`. Label any unavailable adapter and block the corresponding claim. Compare Nano to HF, SGLang and vLLM, optimized to eager, and external references to each other where IDs and scoring semantics agree.
- Stage all outputs before replacing a valid evidence set. Generate both [README](../README.md) and [parity README](parity/README.md) from checked reports. The current table code only promotes SGLang-backed rows, and tests assert exact folder names, file sets and some model-specific PP equalities. Update these checks for the new schema and ensure a second `table` run gives no diff.
- Give `tests/smoke.py` a cache selector, configurable lengths and explicit thinking flags. Update its package inventory and the parity runner's version recording when dependencies change. Compare aligned distributions on reused prefixes. Keep exact token comparisons for repeatable identical paths. For a path that changes rounding, report the first changed token and compare on a forced common history instead of comparing unrelated suffixes.

### Cutover checklist

- [ ] A fresh Python environment and Docker build run the documented commands. Offline CPU CI covers config, loader, scheduler, API and report validation. GPU evidence names the exact checkpoint, hardware, runtime, kernel routes and tested context lengths.
- [ ] The tiny and real text models pass held-out numerical gates. The report distinguishes complete four-way decode from pairwise coverage. Every negative control has an observed detector. No claimed mode lacks evidence.
- [ ] Mixed-length HTTP streaming and whole responses, the shell and offline API agree on tokenization, stop semantics and thinking options. Cancellation before the first token, during decode and while restoring a prefix leaves no pending row or leaked state.
- [ ] Update the [learning guide](learning-guide.md), [TODO](../TODO.md), examples, benchmarks and CLI help. Teach the five-token state trace from section 6 before presenting optimized kernels. Retain the merged docstring convention and avoid a hard line-count target.
- [ ] After replacement coverage lands, retire the old architecture registry entries, `moe.py`, `sgl-kernel`, obsolete tokenizer and checkpoint branches, unused RoPE variants and unneeded TRT-LLM paths together with their dependent flags and fixtures. Keep strict rejection for unsupported models. Archive old results at a named Git revision and repair any documentation that consumes their negative controls before removing live files. Keep the last working release recoverable.
- [ ] Measure time to first token, inter-token latency (p50/p95/p99), prompt and decode throughput, peak allocated/reserved memory, remaining free bytes and cache hit cost at fixed prompts, output lengths and concurrency 1/4/16/32. Separate cold compilation from warm runs. Compare 512/2048/8192-token chunks under concurrent decoding. Change one factor at a time. Promote fusion, alternate GDN, reduced state precision, MTP or quantization only with passing numerical evidence and a measured benefit for the target workload.

For a small exercise, use the fixture to compare one changed operation at a
time. The [V0 results](parity/README.md#qwen38-text-decoder) show how to
separate the effect of a changed operation from the effect of a changed
prefill shape.
