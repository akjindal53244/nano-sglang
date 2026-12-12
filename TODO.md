# Follow-up work

- [ ] **Benchmark attention backends on RTX PRO 6000 Blackwell with larger models.**
  Keep `fi` for the original decoders on SM120 and eager SDPA for Qwen3.8.
  Compare prefill and decode separately,
  including `fi,trtllm` (FA2 prefill, XQA decode), longer contexts, and larger
  batches. Investigate SM120-compatible cuDNN/FMHAv2 prefill before changing the
  default. Validate numerical accuracy, paged KV access, prefix reuse, chunked
  prefill, and CUDA graphs for each candidate.
  Re-run the Qwen3-0.6B timing comparison after the batched TRTLLM query-layout
  fix: the earlier batched timings did not validate token parity. See the
  [SGLang discussion](https://github.com/sgl-project/sglang/issues/24633#issuecomment-4579300993)
  for the distinction between unsupported TRT-LLM MLA prefill and alternatives.

- [ ] **Validate TP and PP on real multi-GPU hardware.** Both pass on one GPU with
  ranks sharing it over loopback TCP. Real interconnects and memory limits per GPU
  are untested.

- [ ] **Extend [Qwen3.8 text validation](docs/parity/README.md#qwen38-text-decoder).**
  Investigate the remaining [paged FA2](docs/parity/README.md#why-v0-defaults-to-eager-sdpa)
  differences against whole-prompt HF. Keep the fixed histories for
  [diagnostics](docs/parity/README.md#forced-sglang-diagnostic) separate
  from [stock SGLang](docs/parity/README.md#independent-sglang-decode-check).
  Compare future kernels with
  the [FP32 replay](docs/parity/README.md#checking-the-decoder-in-fp32)
  and replay the same targets in vLLM. Check BF16 drift before
  enabling more kernel fusions.
  Measure long-prefix KV gathers during chunked prefill. Before sharing
  prefixes, include the visual inputs and rotary coordinates in the cache key
  and restore the matching recurrent state.

- [ ] **Extend [visual validation](docs/parity/README.md#image-and-video-replays).**
  Check long visual continuations and measure vision latency before sharing
  encoder outputs between turns.
