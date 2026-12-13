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

- [ ] **Validate TP and PP on real multi-GPU hardware.** Both pass on one GPU with
  ranks sharing it over loopback TCP. Real interconnects and memory limits per GPU
  are untested.

- [ ] **Extend [Qwen3.8 validation](docs/parity/README.md).**
  Isolate the first operation behind the SGLang score difference at
  position 1,562 in the financial report. Verify SGLang's visual inputs
  before comparing image or video scores. Test longer videos.
  Measure paged FA2 and batched execution separately from the default
  single-request path. Compare raw scores on identical token histories
  before enabling kernel fusions. Measure the cost of gathering long KV
  prefixes during chunked prefill.

- [ ] **Measure vision latency and the cost of sharing prefixes.**
  Reuse requires a cache key that includes the visual inputs and rotary
  positions. Restore the matching recurrent state and convolution history
  whenever the decoder reuses KV pages.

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
