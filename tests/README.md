# Testing nanosgl

Run commands from the repository root in the [shared environment](../README.md#run-it).
Use the `dev` extra for tests. The SGLang version depends on the model.
The Transformers video processor needs FFmpeg shared libraries.

| What you want to check | Where to start |
|---|---|
| A layer, scheduler change or media conversion | [Unit tests](unit/README.md) |
| Request batching, cache reuse or cancellation on a GPU | [Scheduler smoke tests](#scheduler-smoke-tests) |
| Inkling logits, replies and KL against Transformers and SGLang | [Inkling comparison](#inkling-checkpoint-comparison) |
| Matching a Qwen generation from Transformers or SGLang | [Parity runs](#parity-runs) |
| Every row of a Qwen3.8 batch against Transformers | [Batch parity](#batch-parity) |
| The saved measurements without downloading weights | [Offline report](../docs/parity/README.md#interactive-report) |

## Unit tests

```bash
export NANOSGL_QWEN_PATH="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
python -m pytest -q -rs
CUDA_VISIBLE_DEVICES="" python -m pytest -q -rs
```

Setting `CUDA_VISIBLE_DEVICES=""` runs the CPU subset. Pytest skips GPU checks and any
checks that need an unavailable local processor. Neither command launches
the full 27B generation suite.

## Inkling checkpoint comparison

Start with the [Inkling installation](../README.md#install-inkling-support).
The small test builds eight layers locally. The full comparison uses the
[official checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c)
on one GPU. Keep Hub access enabled for convolution kernels. The allocator
setting below helps limit fragmentation during long prompts.

```bash
python -m pytest -q tests/unit/test_inkling*.py
export PYTORCH_ALLOC_CONF=expandable_segments:True
export NANOSGL_INKLING_PATH="$(hf download thinkingmachines/Inkling-2-Mini \
    --revision 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c --exclude mtp.safetensors --format quiet)"
python tests/parity.py --model thinkingmachines/Inkling-2-Mini
python tests/parity.py --model thinkingmachines/Inkling-2-Mini --temperature 1
python tests/build_parity_report.py --model inkling-2-mini
```

Open `.parity/inkling/report.html`. Both temperatures use the same
[six conversations](replay/inputs.py) and `xhigh` reasoning. The border
collie example sends eight evenly spaced frames in chronological order.
Each library sees the same upright photos, including the EXIF rotation
for Candy. The [scoring guide](replay/README.md#inkling-scores) explains
the target scores, top-five predictions and KL divergence.

The Alice chapters produce 16,378 prompt tokens. An unchunked Transformers
prefill ran out of memory on the 96 GB card during attention. For Inkling
text longer than 4,096 tokens the runner uses the public Transformers
`generate(prefill_chunk_size=4096)` option and nanosgl's
`LLM(max_extend_tokens=4096)`. Both traces record `prefill_chunk_size`.
All other prompts use one prefill. SGLang chooses its own chunk size.

Add `--resume` to finish missing requests after an interruption. To
run only nanosgl against saved Transformers replies, use
`--libraries nanosgl --reuse transformers`. For a single input, try

```bash
python tests/parity.py example candy --model thinkingmachines/Inkling-2-Mini
python tests/build_parity_report.py --model inkling-2-mini --output-dir .parity/inkling/candy
```

Each engine's FP32 logits take about 0.8 MB per scored token. Keep
`.f32` files alongside the traces while running comparisons. The
[published HTML](../docs/parity/inkling.html) can be read without a GPU
or raw score files.

### Compare Inkling with SGLang

The released SGLang 1.0.0 package lacks the Inkling model. Use the
[Inkling implementation](https://github.com/sgl-project/sglang/pull/51926)
at the measured commit and its two changed dependencies. These commands use
the same project `.venv`. The first command restores the SGLang dependency
versions, including Transformers 5.19.0. The source build stays in an ignored
folder on the import path of the SGLang commands only. Keep the checkpoint
variable and the saved traces from the previous section. The first run
compiles FlashInfer kernels for SM120. On our 64 GB host, allowing Ninja
to compile one file per CPU exhausted system RAM. `MAX_JOBS` bounds the
number of compiler processes without changing inference.

```bash
uv pip install -e '.[dev,benchmark,sglang]' -c constraints.txt
export MAX_JOBS=3
SGLANG_BUILD_RUST_EXTS=none uv pip install --target .parity/inkling-sglang/site --no-deps \
  'sglang @ git+https://github.com/sgl-project/sglang.git@ffc106df9d1c59cc5e950f26fb728d363344e635#subdirectory=python' \
  sgl-deep-ep==0.1.3 tml-renderers==0.4.2
for temperature in 0 1; do
  PYTHONPATH="$PWD/.parity/inkling-sglang/site:$PWD/python:$PWD" python tests/parity.py \
    --model thinkingmachines/Inkling-2-Mini --libraries sglang \
    --reuse transformers nanosgl --temperature "$temperature" --full-kl
done
python tests/build_parity_report.py --model inkling-2-mini
```

SGLang seeds a whole engine. Run all six inputs in the saved order for each
seed. It generates the free replies before any extra calls to score a reference
continuation. `--full-kl` starts a separate scoring pass after generation.
If all three libraries already ran, replace `--libraries sglang --reuse transformers nanosgl`
with `--reuse transformers nanosgl sglang` to add full reply KL without new draws.
Return to the [Inkling installation](../README.md#install-inkling-support)
for new Transformers or nanosgl runs.

## Scheduler smoke tests

[smoke.py](smoke.py) defaults to Qwen3.8-27B with private recurrent state
and eager SDPA. It compares each prompt alone and in a batch, checks
cancellation and reuses the same request slots. Save the baseline first.
The second run disables overlap and changes the page size. The third runs
the experimental paged decode path separately.

```bash
python tests/smoke.py --report /tmp/nanosgl-qwen38.json
python tests/smoke.py --serial --page-size 16 --compare /tmp/nanosgl-qwen38.json
python tests/smoke.py --attn sdpa,fi
```

Use Qwen3-30B-A3B to test radix prefix reuse and graph padding. The script
checks that a cache hit reduces prefill work and reports the logit change
from recomputing only the suffix. This check allows BF16 rounding differences.
The second command compares greedy output IDs with graphs disabled. The
third uses FlashInfer prefill and TRT-LLM decode on SM120.

```bash
python tests/smoke.py --model Qwen/Qwen3-30B-A3B --report /tmp/nanosgl-moe.json
python tests/smoke.py --model Qwen/Qwen3-30B-A3B --no-graph --compare /tmp/nanosgl-moe.json
python tests/smoke.py --model Qwen/Qwen3-30B-A3B --attn fi,trtllm
```

## Run the parity suite

These commands use the [Qwen environment](../README.md#run-it). The
[Inkling comparison](#inkling-checkpoint-comparison) uses different
Transformers and SGLang versions.

[run_parity.py](run_parity.py) starts a fresh directory under `.parity/runs/`
with a UTC timestamp. Open the printed `report.html` while it runs. It refreshes
after each model and temperature. The same folder holds `results.json`, logs,
and individual traces. A complete three-library Qwen3.8 run adds an offline
token explorer in `Qwen3.8-27B/report.html`.

```bash
# All six Qwen3.8 inputs and all three libraries at both temperatures
python tests/run_parity.py --models Qwen/Qwen3.8-27B

# Compare all 248,320 scores per row against Transformers.
python tests/run_parity.py --models Qwen/Qwen3.8-27B --libraries transformers nanosgl

# Two text prompts and a single library
python tests/run_parity.py --models Qwen/Qwen3.8-27B \
  --examples france kv-cache --libraries transformers --temperatures 0

# Reuse the previous suite's Transformers runs on these same two prompts
python tests/run_parity.py --models Qwen/Qwen3.8-27B \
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

Selecting a single library records replies without a parity verdict. SGLang comparisons without comparable histories are marked unverified.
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
[six inputs](../docs/parity/inputs/README.md). The default Qwen pair is Transformers
and nanosgl in reference mode. Each loads the same BF16 checkpoint and generates
independently with thinking enabled, `xhigh` effort and EOS stopping.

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

Open `.parity/qwen38/report.html`. The published Qwen run includes all six
inputs in both modes, all three libraries and the checkpoint tokenizer. For a different
directory, pass the same `--output-dir` to every command. See
[reuse rules](../docs/parity/README.md#inspect-or-reuse-results) before mixing runs.
