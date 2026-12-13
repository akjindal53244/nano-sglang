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
| The saved measurements without downloading weights | [Offline report](../docs/parity/README.md#interactive-report) |

## Unit tests

```bash
python -m pytest -q
CUDA_VISIBLE_DEVICES="" python -m pytest -q
```

The second command runs the CPU subset. Pytest skips GPU checks and any
checks that need an unavailable local processor. Neither command launches
the full 27B generation suite.

## Inkling checkpoint comparison

Start with the [Inkling installation](../README.md#install-inkling-support).
The small test builds eight layers locally. The full suite loads the
[official checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c)
once per engine. Keep Hub access enabled for convolution kernels. Expandable
segments help the long report fit on the 96 GB GPU.

```bash
python -m pytest -q tests/unit/test_inkling*.py
export PYTORCH_ALLOC_CONF=expandable_segments:True
export NANOSGL_INKLING_PATH="$(hf download thinkingmachines/Inkling-2-Mini \
    --revision 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c --exclude mtp.safetensors --format quiet)"
python tests/parity.py --model inkling-2-mini
python tests/parity.py --model inkling-2-mini --temperature 1
python tests/build_parity_report.py --model inkling-2-mini
```

Open `.parity/inkling/report.html`. To start with one input, insert
`example candy` after `tests/parity.py` and pass
`--output-dir .parity/inkling/candy` to the report builder. Add
`--libraries nanosgl --reuse transformers` to rerun just nanosgl.
The two models use separate output directories.

The same [six conversations](replay/inputs.py) run with xhigh reasoning,
including a sequence of eight stills for the video question. See
[how the scores are aligned](replay/README.md). The raw FP32 logits take
about 0.8 MB per scored token **per engine**. Keep the `.f32` files alongside
the traces while comparing. The published HTML contains per-position KL,
target scores and top-five predictions, so reading it needs no GPU or raw files.

### Compare Inkling with SGLang

The released SGLang 1.0.0 package lacks the Inkling model. Use the
[Inkling implementation](https://github.com/sgl-project/sglang/pull/51926)
at the measured commit and its two changed dependencies. These commands use
the same project `.venv`. The first command restores the SGLang dependency
versions, including Transformers 5.19.0. The source build stays in an ignored
folder on the import path of the SGLang commands only. Keep the checkpoint
variable and the saved traces from the previous section.

```bash
uv pip install -e '.[dev,benchmark,sglang]' -c constraints.txt
SGLANG_BUILD_RUST_EXTS=none uv pip install --target .parity/inkling-sglang/site --no-deps \
  'sglang @ git+https://github.com/sgl-project/sglang.git@ffc106df9d1c59cc5e950f26fb728d363344e635#subdirectory=python' \
  sgl-deep-ep==0.1.3 tml-renderers==0.4.2
for temperature in 0 1; do
  PYTHONPATH="$PWD/.parity/inkling-sglang/site:$PWD/python:$PWD" python tests/parity.py \
    --model inkling-2-mini --libraries sglang --reuse transformers nanosgl --temperature "$temperature"
done
python tests/build_parity_report.py --model inkling-2-mini
```

SGLang seeds a whole engine. Run all six inputs in the saved order for each
seed. It generates the free replies before any extra calls to score a reference
continuation. Return to the [Inkling installation](../README.md#install-inkling-support)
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
