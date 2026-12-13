# Saved Qwen3.8-27B reference runs

The [offline report](../report.html) reads the bundle in this folder.
These results cover single-request BF16 reference math. See the
[method, shared components and rerun commands](../README.md) before comparing
them with a new server.

| File | Contents |
|---|---|
| [greedy.md](greedy.md) · [JSON](greedy.json) | Six greedy generations against Transformers, including prompt targets and generated tokens through EOS |
| [sampling.md](sampling.md) · [JSON](sampling.json) | Five seeds per input, with a separate replay to compare scores on identical histories |
| [reasoning.md](reasoning.md) | Reasoning lengths from free samples |
| [SGLang greedy JSON](sglang-greedy-comparison.json) · [sampling JSON](sglang-sampling-comparison.json) | Replies against both engines and comparable greedy text scores only |
| `evidence.js` | Compressed raw traces, token labels and summaries loaded by the report |

`python tests/parity.py` writes the comparison files to the chosen output
directory. `python tests/build_parity_report.py --publish` updates the bundle
after the summaries are copied here. `--reuse` reads your local per-library
trace files, not this folder.
