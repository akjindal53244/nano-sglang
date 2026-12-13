# Follow-up work

- [ ] **Benchmark attention backends on RTX PRO 6000 Blackwell with larger models.**
  Compare `sdpa,fi` serving and `--reference` on Qwen3.8. Use `fi` for the original decoders on SM120.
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
  checks two TP ranks with a tiny model. It cannot measure NCCL or GPU memory.

- [ ] **Re-verify older decoders after the rewrite.** Port the forced-token
  comparison, fault controls, TP, PP and graph runs from `a59d2ea`.

- [ ] **Extend [Qwen3.8 validation](docs/parity/README.md).**
  Isolate the first operation behind the SGLang score difference at
  position 1,562 and the larger distribution shift at 2,688 in the financial report. Verify SGLang's visual inputs
  before comparing image or video scores. Test longer videos.
  Measure paged FA2 and batched execution separately from single-request
  reference mode. Compare raw scores on identical token histories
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
- [ ] Study Inkling-2-mini's mixture of experts, vision inputs and looped architecture.
