# Testing nanosgl

Run commands from the repository root in the [shared environment](../README.md#run-it).
Use the `dev` extra for tests and the `sglang` extra for the third engine.
The Transformers video processor needs FFmpeg shared libraries.

| What you want to check | Where to start |
|---|---|
| A layer, scheduler change or media conversion | [Unit tests](unit/README.md) |
| Request batching, cache reuse or cancellation on a GPU | [Scheduler smoke tests](#scheduler-smoke-tests) |
| Matching a Transformers or SGLang generation | [Parity runs](#parity-runs) |
| The saved measurements without downloading weights | [Offline report](../docs/parity/README.md#interactive-report) |

## Unit tests

```bash
python -m pytest -q
CUDA_VISIBLE_DEVICES="" python -m pytest -q
```

The second command runs the CPU subset. Pytest skips GPU checks and any
checks that need an unavailable local processor. Neither command launches
the full 27B generation suite.

## Scheduler smoke tests

These commands compare output IDs on Qwen3-0.6B. Save the baseline first.
The second run turns off overlap and graphs and changes the page size.
The third exercises FlashInfer prefill and TRT-LLM decode on SM120.

```bash
python tests/smoke.py --report /tmp/nanosgl-reference.json
python tests/smoke.py --serial --no-graph --page-size 16 --compare /tmp/nanosgl-reference.json
python tests/smoke.py --attn fi,trtllm --compare /tmp/nanosgl-reference.json
```

[smoke.py](smoke.py) reports the logit change after prefix reuse. This check
allows BF16 rounding differences. The Qwen3.8 default uses private recurrent
state and eager SDPA. Its smoke test compares each prompt alone and in a
batch and checks cancellation and slot reuse. Run the optional paged decode
path separately.

```bash
python tests/smoke.py --model Qwen/Qwen3.8-27B
python tests/smoke.py --model Qwen/Qwen3.8-27B --attn sdpa,fi
```

## Parity runs

[parity.py](parity.py) runs one conversation at a time. Start with the
[six inputs](../docs/parity/inputs/README.md). The default pair is Transformers
and nanosgl. Each loads the same BF16 checkpoint and generates independently
with thinking enabled, `xhigh` effort and EOS stopping.

```bash
python tests/parity.py --help
python tests/parity.py example list
python tests/parity.py
python tests/parity.py --temperature 1
```

The default run is greedy. At temperature 1 the runner samples five times per input.
`--seeds 42` selects one draw. `--max-new-tokens 8192` is the default budget
for reasoning and the answer together. A short budget can end mid-thought.

### Run just the changed engine

Use a separate directory for a single example. First save the Transformers
reply, then generate a new nanosgl reply and compare it with that reference.

```bash
python tests/parity.py example candy --libraries transformers --output-dir .parity/candy-run
python tests/parity.py example candy --libraries nanosgl --reuse transformers --output-dir .parity/candy-run
```

A single greedy engine writes its own trace. A pair also writes a comparison.
Read `.parity/candy-run/candy/greedy.md` for the answers and `greedy.json` for
the metrics. The [replay guide](replay/README.md) explains each score.

### Resume or compare all three libraries

Use the [full run commands](../README.md#reproduce-the-full-table-and-html-report)
to start fresh. To resume interrupted runs, use `--reuse` without names.
It runs missing requests for the selected libraries.

```bash
python tests/parity.py --libraries transformers nanosgl sglang --reuse
python tests/parity.py --libraries transformers nanosgl sglang --temperature 1 --reuse
```

To run only nanosgl again, name the saved libraries. Their traces must exist.

```bash
python tests/parity.py --libraries nanosgl --reuse transformers sglang
python tests/parity.py --libraries nanosgl --reuse transformers sglang --temperature 1
python tests/build_parity_report.py
```

Open `.parity/qwen38/report.html`. The builder needs all six inputs in both
modes, all three libraries and the checkpoint tokenizer. For a different
directory, pass the same `--output-dir` to every command. See
[reuse rules](../docs/parity/README.md#inspect-or-reuse-results) before mixing runs.
