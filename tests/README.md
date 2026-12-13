# Testing nanosgl

Run commands from the repository root in the [shared environment](../README.md#run-it).
Use the `dev` extra for tests and the `sglang` extra for the third engine.
The Transformers video processor needs FFmpeg shared libraries.

| What you want to check | Where to start |
|---|---|
| A layer, scheduler change or media conversion | [Unit tests](unit/README.md) |
| Request batching, cache reuse or cancellation on a GPU | [Scheduler smoke tests](#scheduler-smoke-tests) |
| Matching a Transformers or SGLang generation | [Parity runs](#parity-runs) |
| Every row of a Qwen3.8 batch against Transformers | [Batch parity](#batch-parity) |
| The saved measurements without downloading weights | [Offline report](../docs/parity/README.md#interactive-report) |

## Unit tests

```bash
export NANOSGL_QWEN_PATH="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
python -m pytest -q -rs
CUDA_VISIBLE_DEVICES="" python -m pytest -q -rs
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
state and eager SDPA. Both smoke runs check cancellation and row reuse.
Reference mode compares each prompt alone and in a batch.

```bash
python tests/smoke.py --model Qwen/Qwen3.8-27B
python tests/smoke.py --model Qwen/Qwen3.8-27B --attn sdpa,fi
```

## Run the parity suite

[run_parity.py](run_parity.py) starts a fresh directory under `.parity/runs/`
with a UTC timestamp. Open the printed `report.html` while it runs. It refreshes
after each model and temperature. The same folder holds `results.json`, logs,
and individual traces. A complete three-library Qwen3.8 run adds an offline
token explorer in `Qwen3.8-27B/report.html`.

```bash
# All configured models, compatible examples and libraries at both temperatures
python tests/run_parity.py

# Qwen3.8 only. Compare all 248,320 scores per row against Transformers.
python tests/run_parity.py --models Qwen/Qwen3.8-27B --libraries transformers nanosgl

# Two checkpoints, two text prompts and a single library
python tests/run_parity.py --models Qwen/Qwen3.8-27B Qwen/Qwen3-0.6B \
  --examples france kv-cache --libraries transformers --temperatures 0

# Reuse the previous suite's Transformers runs on these same two prompts
python tests/run_parity.py --models Qwen/Qwen3.8-27B Qwen/Qwen3-0.6B \
  --examples france kv-cache --libraries transformers nanosgl --temperatures 0 \
  --reuse-from ".parity/runs/<timestamp>" --reuse transformers
```

Replace `<timestamp>` with the directory printed by the previous command.
`--temperatures 0 1` runs greedy generation and five independent seeds per
example. Use `--seeds 42` for one sample. The suite defaults to `--full-kl` for
fresh Transformers and nanosgl pairs. Allow 55 GiB free on the output
filesystem for the six greedy inputs. The runner deletes temporary FP32 scores.
Use `--no-full-kl` to compare only target scores and the ordered top five
with a KL lower bound. Single-library and reused runs skip the full calculation.

Qwen3-0.6B supports text only. Its test disables nanosgl prefix reuse to score
every prompt row. Selecting a single library records replies without a parity
verdict. SGLang comparisons without comparable histories are marked unverified.
Failed comparisons, execution errors and selections with no results exit nonzero.

## Batch parity

[run_parity.py](run_parity.py) also accepts `--batch-sizes` or `--mixed` for Qwen3.8-27B.
It calls Transformers `generate` once per batch
and gives the same conversations to nanosgl `LLM.generate`. Both engines choose
their own tokens through each request's EOS. The first command repeats each
prompt in its own batch. The second mixes the two prompts in one batch.

```bash
python tests/run_parity.py --examples france kv-cache --batch-sizes 2 8 32
python tests/run_parity.py --examples france kv-cache --mixed
python tests/run_parity.py --batch-sizes 2 --temperatures 0 1 --seeds 42
```

By default batch runs use greedy generation on France and KV cache. The third
command adds one sampled run for each. Batches always use fresh Transformers
and nanosgl runs with full KL. The existing `python tests/batch_parity.py`
command still works and defaults to `--batch-sizes 2`.

Open `.parity/batches/<timestamp>/report.html` or its companion `results.json`
for per-request verdicts, layout, reasoning counts, final answers,
log-probability errors, top five and full KL.
The subdirectories hold each engine's token traces. Greedy runs score prompts
and replies. Sampling scores replies only. Padding never counts. If replies
diverge, KL stops at the first differing choice because later histories differ.
Any changed token, score or incomplete answer fails the run. A `uniform` layout
runs the offline group as one matrix. `continuous` means the scheduler kept
individual projection shapes. This includes a single request, a group that
exceeded available capacity, or unequal prompt lengths requiring multiple chunks.

The default is 8,192 new tokens per request. `--max-prefill-length` sets the
nanosgl prefill budget for a chunking experiment. Allow roughly 1 MB per scored
position per engine for temporary distributions. Use the [offline benchmark](../benchmark/offline/bench_qwen.py)
for timing, since collecting scores adds overhead.

## Parity runs

[parity.py](parity.py) runs one conversation at a time. Start with the
[six inputs](../docs/parity/inputs/README.md). The default pair is Transformers
and nanosgl in reference mode. Each loads the same BF16 checkpoint and generates independently
with thinking enabled, `xhigh` effort and EOS stopping.

```bash
python tests/parity.py --help
python tests/parity.py example list
python tests/parity.py
python tests/parity.py --temperature 1
```

Add `--serving` to exercise experimental batched projections and paged decode on the same
inputs. Results go to `.parity/qwen38-serving`. The runner checks the recorded
execution mode before reusing a nanosgl trace. Reference runs use `.parity/qwen38`.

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
to start fresh. To resume interrupted runs, use `--resume`.
It runs missing requests for the selected libraries.

```bash
python tests/parity.py --libraries transformers nanosgl sglang --resume
python tests/parity.py --libraries transformers nanosgl sglang --temperature 1 --resume
```

To run only nanosgl again, name the saved libraries. Their per-library traces must already exist in `.parity/qwen38` from your own run. The checked-in summaries cannot be used with `--reuse`.

```bash
python tests/parity.py --libraries nanosgl --reuse transformers sglang
python tests/parity.py --libraries nanosgl --reuse transformers sglang --temperature 1
python tests/build_parity_report.py
```

Open `.parity/qwen38/report.html`. The builder needs all six inputs in both
modes, all three libraries and the checkpoint tokenizer. For a different
directory, pass the same `--output-dir` to every command. See
[reuse rules](../docs/parity/README.md#inspect-or-reuse-results) before mixing runs.
