# Follow-up work

- [ ] **Benchmark attention backends on RTX PRO 6000 Blackwell with larger models.**
  Keep `fi` for Qwen3-MoE on SM120 and eager SDPA for Qwen3.8.
  Compare prefill and decode separately,
  including `fi,trtllm` (FA2 prefill, XQA decode), longer contexts, and larger
  batches. Investigate SM120-compatible cuDNN/FMHAv2 prefill before changing the
  default. Validate numerical accuracy, paged KV access, prefix reuse, chunked
  prefill, and CUDA graphs for each candidate.
  Establish a new Qwen3-30B-A3B baseline with [batched smoke tests](tests/README.md#scheduler-smoke-tests)
  first. Earlier small-model timings predate the TRT-LLM query layout fix and
  did not validate token parity. See the
  [SGLang discussion](https://github.com/sgl-project/sglang/issues/24633#issuecomment-4579300993)
  for the distinction between unsupported TRT-LLM MLA prefill and alternatives.

- [ ] **Validate TP and PP on real multi-GPU hardware.** The Gloo CPU test
  checks two and four TP ranks with a tiny model. It cannot measure NCCL or GPU memory.

- [ ] **Verify Qwen3-30B-A3B against other engines.** Port the forced-token
  comparison, fault controls, TP, PP and graph runs from `a59d2ea`.

See the [Qwen3.8-27B checklist](docs/qwen3.8-27b-todo.md) for model-specific parity, memory and performance work.

## Learning materials and future models

- [ ] Build on the [learning guide](docs/learning-guide.md) with short chapters,
  worked calculations, review questions and exercises in debugging or extending
  the engine.
- [ ] Publish the chapters alongside the code with a chatbot that can cite the
  source and look up supporting material.
- [ ] Extend [Inkling-2-Mini](README.md#inkling-2-mini) to continuous batching.
  Track each request's KV and convolution history separately for all 48
  visits. Check cancellation, slot reuse and sliding-window boundaries
  against the offline decoder before adding graphs or quantized kernels.
