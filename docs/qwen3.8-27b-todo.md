# Qwen3.8-27B follow-up work

Start with [Inside Qwen3.8-27B](qwen3.8-27b.html) and the [parity measurements](parity/README.md).
General engine work lives in the [project checklist](../TODO.md).

## Correctness

- [ ] Trace the largest prompt distribution differences on Alice to the first differing operation. Compare the same target IDs and histories, including the positions with the largest KL lower bounds.
- [ ] Verify SGLang’s image and video grids, processed pixels, timestamps, placeholder spans and rotary positions before treating media scores as comparable.
- [ ] Extend the suite to longer videos, mixed media and multi-turn requests. Test the same request alone and alongside a long prefill.
- [ ] Check TP and PP against the single-GPU run on separate physical devices, including KV replication at TP = 8.

## Serving

- [x] [Compare offline throughput and latency with Transformers](parity/qwen3.8-27b/batches.md) on all six examples, and check exact scores in matching batches.
- [ ] Measure streaming latency during continuous arrivals over HTTP, including retained visual features and the cost of gathering long KV prefixes.
- [ ] Check score drift and throughput together before fusing projections or changing the attention kernels.
- [ ] If adding prefix reuse, key on the visual inputs and rotary positions and restore the convolution history and recurrent matrices at the same boundary as the KV pages.
