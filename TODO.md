# Follow-up work

- [ ] **Benchmark attention backends on RTX PRO 6000 Blackwell with larger models.**
  Keep `fi` as the working SM120 default. Compare prefill and decode separately,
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
  Isolate the long-decode discrepancy with paged FA2 and check the 4K and
  8K probes against other engines. Check shape-dependent BF16 drift before
  enabling more kernel fusions.
  Measure long-prefix KV gathers during chunked prefill. Before sharing
  prefixes, include the visual inputs and rotary coordinates in the cache key
  and restore the matching recurrent state.

- [ ] **Extend [visual validation](docs/parity/README.md#image-and-video-replays).**
  Check mixed batches at the patch budget and long visual continuations.
  Measure vision memory and latency before sharing encoder outputs between turns.
