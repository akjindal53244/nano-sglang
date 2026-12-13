# Saved Qwen3.8-27B reference runs

The [offline report](../report.html) reads the bundle in this folder.
The interactive report covers all six inputs, one request at a time in BF16.
The [offline batch results](batches.md) include score checks and timed calls
on the same examples. See the
[method, shared components and rerun commands](../README.md) before comparing
them with a new server.

| File | Contents |
|---|---|
| `batch-scores.json` | Per-request comparisons for the six pairs, five seeds, a mixed-length batch and the batch-size sweep. Reproduce them with [the batch commands](batches.md#exactness). |
| `batch-speed.json` | Raw timing pairs and delivered IDs from `benchmark/offline/bench_qwen.py` for the scale sweep and the six complete chats. |
| [greedy.md](greedy.md) · [JSON](greedy.json) | Six greedy generations against Transformers, including prompt targets and generated tokens through EOS |
| [sampling.md](sampling.md) · [JSON](sampling.json) | Five seeds per input, with free replies and full vocabulary comparisons |
| [reasoning.md](reasoning.md) | Reasoning lengths from free samples |
| [SGLang greedy JSON](sglang-greedy-comparison.json) · [sampling JSON](sglang-sampling-comparison.json) | Replies against both engines and comparable greedy text scores only |
| [Experimental greedy JSON](serving-greedy.json) | Batched projections and paged decode against Transformers, kept separate from the default |
| `evidence.js` | Compressed raw traces, token labels and summaries loaded by the report |

`python tests/parity.py --full-kl` writes the comparison files to the chosen output
directory. `python tests/build_parity_report.py --publish` updates the bundle
after the summaries are copied here. `--reuse` reads your local per-library
trace files, not this folder.
