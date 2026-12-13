# Follow-up work

- [ ] **Benchmark attention backends on RTX PRO 6000 Blackwell with larger models.**
  Use `fi` for the original decoders on SM120.
  Compare prefill and decode separately,
  including `fi,trtllm` (FA2 prefill, XQA decode), longer contexts, and larger
  batches. Investigate SM120-compatible cuDNN/FMHAv2 prefill before changing the
  default. Validate numerical accuracy, paged KV access, prefix reuse, chunked
  prefill, and CUDA graphs for each candidate.
  Re-run the Qwen3-0.6B timing comparison after the batched TRTLLM query-layout
  fix: the earlier batched timings did not validate token parity. See the
  [SGLang discussion](https://github.com/sgl-project/sglang/issues/24633#issuecomment-4579300993)
  for the distinction between unsupported TRT-LLM MLA prefill and alternatives.

- [ ] **Validate TP and PP on real multi-GPU hardware.** The Gloo CPU test
  checks two and four TP ranks with a tiny model. It cannot measure NCCL or GPU memory.

- [ ] **Re-verify older decoders after the rewrite.** Port the forced-token
  comparison, fault controls, TP, PP and graph runs from `a59d2ea`.

See the [Qwen3.8-27B checklist](docs/qwen3.8-27b-todo.md) for model-specific parity, memory and performance work.

## Learning materials and future models

- [ ] Build on the [learning guide](docs/learning-guide.md) with short chapters,
  worked calculations, review questions and exercises in debugging or extending
  the engine.
- [ ] Publish the chapters alongside the code with a chatbot that can cite the
  source and look up supporting material.
- [ ] Study Inkling-2-mini's mixture of experts, vision inputs and looped architecture.
