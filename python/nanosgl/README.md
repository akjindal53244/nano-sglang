# Inside nanosgl

For Qwen3.8, open the [interactive architecture guide](../../docs/qwen3.8-27b.html)
in a browser from your checkout. Follow the Candy request into the source at
each step, from visual embeddings to the last predicted token.

From the repository root, activate the [project environment](../../README.md#run-it).
Follow one text request through Qwen3.8 with CPU/GPU overlap disabled.

```bash
python -m nanosgl --help
python -m nanosgl --model Qwen/Qwen3.8-27B --shell --disable-overlap --enable-thinking false
```

Enter `What is 2+2?`, then `/exit`. Follow `Scheduler.step` to
`Engine.forward_batch` and `DecoderForCausalLM.forward`. The
[worked example](../../docs/learning-guide.md#keep-logical-positions-token-slots-and-pages-separate)
maps two requests to five token rows. Switch to `--model Qwen/Qwen3-30B-A3B`
to trace a radix cache hit and the route from one token to eight experts.

| File | What it owns |
|---|---|
| [`__main__.py`](__main__.py) | CLI entry point |
| [llm.py](llm.py) | Offline submission, scheduler loop and token collection |
| [scheduler.py](scheduler.py) | Admission, prefill and decode batches, overlap |
| [engine.py](engine.py) | Weights, KV sizing, CUDA graphs, the forward pass and sampling on one GPU |
| [model.py](model.py) | The transformer, RoPE, tensor-parallel layers, checkpoint loading |
| [gdn.py](gdn.py) | How a recurrent matrix and convolution history summarize the prefix |
| [attention.py](attention.py) | SDPA gathers resumed prefixes. FlashInfer reads paged KV directly. |
| [kvcache.py](kvcache.py) | KV storage, page allocation, the radix prefix cache |
| [inkling.py](inkling.py) | [Inkling's repeated layers](../../docs/learning-guide.md#how-inkling-turns-24-layers-into-48-steps), image features, per-pass caches and generation |
| [inkling_moe.py](inkling_moe.py) | FP32 router scores, top-eight selection and mixing weights |
| [moe.py](moe.py) | Routed experts (Qwen3-MoE) |
| [media.py](media.py) | Chat templates, image patches, video frames and visual positions |
| [server.py](server.py) | HTTP and shell, streaming text, one scheduler process per rank |
| [core.py](core.py), [config.py](config.py), [distributed.py](distributed.py), [utils.py](utils.py) | Request and batch state, settings, ranks, helpers |

## Follow Inkling through the code

[Trace the mallard photo through the loop](../../docs/inkling-2-mini.html),
then run [the image example](../../README.md#inkling-2-mini).
`LLM` recognizes the checkpoint's `inkling2_loop` model type. It runs
one request at a time without the Qwen scheduler. Follow
[`Inkling.forward`](inkling.py) for the 48 decoder visits,
[`InklingMoE.route_tokens`](inkling_moe.py) for expert selection and
[`sample_with_torch`](engine.py) for the draw from a single logit row.
[Compare with Transformers and SGLang](../../tests/README.md#inkling-checkpoint-comparison)
to check one change against the same six conversations.

## What Qwen3.8 reuses

nanosgl loads the checkpoint into its own [decoder](model.py). Its inference
path never calls Transformers `generate` or the SGLang engine. Those calls
belong to the [parity runner](../../tests/replay/README.md).

| Step | Library code | Code to study in nanosgl |
|---|---|---|
| Load weights | Hugging Face Hub, Transformers config and safetensors | [model.py](model.py) maps parameter names, checks shapes and splits weights across ranks. |
| Encode a chat | Transformers tokenizer, chat template, processor and `get_rope_index`. Pillow and PyAV decode media. | [media.py](media.py) selects attachments, preserves frame timestamps and validates the expanded prompt. |
| Encode images and video | Transformers builds and runs the Qwen vision encoder and patch merger. | [model.py](model.py) inserts the merged features at the right placeholder rows across chunks. |
| Full attention | PyTorch SDPA for prefill and decode by default, with optional FlashInfer FA2 decode | [model.py](model.py) computes projections, norms, rotary embeddings and gates. [attention.py](attention.py) selects the KV rows and causal mask. |
| Gated DeltaNet | PyTorch depthwise convolution and Flash Linear Attention’s BF16 chunk and recurrent kernels | [gdn.py](gdn.py) computes decay and gates, owns state slots and shows the recurrence as a PyTorch loop for CPU and FP32. |
| Generate tokens | PyTorch argmax for greedy batches, PyTorch multinomial for Qwen reference sampling and FlashInfer for the experimental sampler | [engine.py](engine.py) applies token exclusions and sampling settings. [scheduler.py](scheduler.py) manages batches, cache ownership and stopping. |

The [KV write](kvcache.py) uses Triton. GDN gathers and scatters state with
PyTorch indexing. The [published parity runs](../../docs/parity/README.md)
use the default eager Qwen path. In offline generation,
[`Scheduler.plan_offline_batch`](scheduler.py) chooses whether all prompts can
share one matrix. See the [worked example](../../docs/learning-guide.md#why-can-a-neighbor-change-my-answer).
The experimental `--attn sdpa,fi` path batches GEMMs, uses sharded
compute and can replay CUDA graphs.

## Check a decoder change

The first command compares a tiny hybrid decoder with Transformers on CPU.
The second exercises the real 27B model with text, images and video on a GPU.
Transformers and nanosgl share preprocessing. The default comparison uses greedy generation.

```bash
python -m pytest -q tests/unit/test_qwen_model.py -k tiny_logits
python tests/parity.py
```

Read [the test guide](../../tests/README.md) for cache and graph checks,
or [the replay guide](../../tests/replay/README.md) to trace a score back to a token.
