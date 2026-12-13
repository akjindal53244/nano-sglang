# Qwen3.8-27B parity

[Run a single example](#run-the-candy-example) · [Reproduce the full table](../../README.md#reproduce-the-full-table-and-html-report)
· [Run only nanosgl again](../../tests/README.md#resume-or-compare-all-three-libraries)
· [Trace a score](../../tests/replay/README.md)

## Interactive report

Open [report.html](report.html) in a current browser from a local checkout.
GitHub shows the source. The report works offline and includes all 108
independent generations, 30 score replays and the original media.

- **Overview** compares generated IDs and token scores separately. Select
  **Inspect peak at 1,562** to see how different scores led to the same answer.
- **Inputs & replies** shows the full conversation, model outputs, reasoning
  lengths, stop reasons and the first token where the selected pair differs.
- **Token explorer** highlights individual tokens. Use the arrow keys to move
  between targets, filter by prompt or reply, or jump to the final answer.
  **Largest |Δ| in view** respects the current filter and search. Select a
  single library to inspect an unpaired trace.
- **Export** saves comparisons as CSV or JSON. The complete JSON includes
  the unrounded traces and token labels. It contains only the recorded targets
  and top five predictions for each position.

To share a single file, run this from the checkout root with Python 3.11+.
It embeds the checked-in results, photos and video in `.parity/published/report.html`.
No GPU, model cache or package installation is needed.

```bash
python tests/build_parity_report.py --from-published --output-dir .parity/published
```

To build from your own measurements, run both [three-library commands](#install-sglang-locally)
and then run the command below. It recomputes each comparison from the original
traces and uses the cached checkpoint tokenizer to label tokens. Each seed
needs all six inputs in the original order. Set
`NANOSGL_QWEN_PATH` if your snapshot is outside the default cache.

```bash
python tests/build_parity_report.py
```

Open `.parity/qwen38/report.html`. If you generated runs in another directory,
pass the same `--output-dir` to the builder. To update the checked-in
report after replacing the four comparison JSONs, add `--publish`. This only
writes local files. The compressed evidence bundle stores repeated blocks once.

## Test setup

The [six inputs](inputs/README.md) are defined once in [inputs.py](../../tests/replay/inputs.py).
Three use a system instruction. All enable thinking with `reasoning_effort="xhigh"`.
The published runs used the eager BF16 path now selected by `--reference`, one request at a time on one RTX PRO 6000 Blackwell with the
[official BF16 checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0).
The default `--max-new-tokens 8192` leaves room for reasoning. EOS stays enabled.

Use the [root environment](../../README.md#run-it), including the dev dependencies.
The CUDA build matters for exact scores. On this GPU, PyTorch 2.14.1 with
CUDA 13.0 rounded the QKV projection differently at 2,048 and 2,049 rows.
With the official CUDA 13.2 wheels, both chunk tests pass without changing
either engine's settings. Check the installation on a GPU with
`python -m pytest -q -rs tests/unit/test_gdn.py -k split_gdn`. Both tests must pass.
A CPU-only run skips them.

The Transformers video processor uses TorchCodec and requires FFmpeg shared
libraries. Run the commands below from the repository root.

## Serving and reference mode

The parity CLI selects `LLM(..., reference=True)` by default to reproduce the
published experiment. Normal inference batches projections, splits compute over
TP ranks and uses paged FA2 decode. **The saved measurements do not cover this
new default.** Collect a separate serving run with the same Transformers calls.

```bash
python tests/parity.py --serving
python tests/parity.py --serving --temperature 1
```

These commands use `.parity/qwen38-serving`. Both modes report exact scores and
the [historical score bounds](#sglang). Reference mode requires exact equality.
Serving mode checks those bounds. Both require complete answers, and greedy
runs additionally require identical free generated IDs, stop and final answer.
Diverging replies trigger an extra replay of the Transformers IDs for scoring.
That replay cannot turn a different greedy answer into a match. SGLang results
are reported separately. A successful exit does not imply SGLang parity.

New traces include the execution environment and selected resolved SGLang
settings. Older raw traces predate this metadata. To diagnose activation
precision separately, run `python -m nanosgl --model Qwen/Qwen3.8-27B --shell --fp32-decoder`.
This diagnostic expands one decoder block at a time from the same BF16 weights.
It uses FP32 activations, KV and convolution history, keeps the original vision
tower, and does not change the baseline or recover checkpoint precision.

## Greedy generation

```bash
python tests/parity.py
```

[The six replies](qwen3.8-27b/greedy.md) matched on every generated token,
length, stop reason and answer. Both engines gave all five fixed answers
correctly. [The unrounded comparison](qwen3.8-27b/greedy.json) found zero
absolute log-probability error and identical top-five IDs and scores across
32,465 prefill and 1,526 cached decode predictions. All three media inputs
also matched on processed tensors and positions.

[Transformers 5.19.0](../../tests/replay/runner.py) uses the checkpoint's
`AutoProcessor.apply_chat_template`, `AutoModelForMultimodalLM.from_pretrained`
with `device_map="auto"`, and `generate(do_sample=False)`. The saved nanosgl run uses the eager reference path with a 2,048-token prefill
budget. Both generate freely. The 33,991 targets split into 10,631 text and
control prompt tokens, 21,828 visual placeholders and 1,532 generated IDs.
The first generated token belongs to prefill, so the phase breakdown above
puts six generated tokens there.

Transformers and nanosgl share the template, processor, vision encoder,
`get_rope_index`, FLA delta kernels, eager SDPA and prompt scorer. The
comparison tests how nanosgl implements the decoder and carries state across
chunks. A shared implementation error could agree on both sides.

1. Compare every prompt ID. The separate CPU check below compares the
   actual pixel values, patch grids, modality IDs, three-axis positions and
   rotary offset directly, before generation.
2. Compare the raw log-probability of every target token and the ordered top
   five IDs and their log-probabilities. For a prompt of P tokens and a reply
   of R tokens, prefill makes P predictions, including the first reply token.
   Cached decode makes R − 1 more. The final prediction includes EOS.
3. Check every generated ID, including reasoning, plus the final answer,
   output length and stop reason. Check the five fixed answers separately.
   The one-sentence KV explanation has no unique answer.

The [scorer](../../tests/replay/scores.py) calculates log-softmax in FP32 over
the full vocabulary before filtering. The saved comparisons use unrounded values,
without an error allowance. To avoid holding a prompt-by-vocabulary matrix in
memory, the runner projects the final prompt hidden states through each model's
own output head in 64-row blocks. Generated logits come from the original
generation calls. The JSON includes mean, median and maximum absolute errors
in nats, top-1 agreement, exact top-five rows and a lower bound on KL divergence
from the recorded top-five probabilities.

### Check the inputs without loading model weights

Point the test at the same cached snapshot. The check builds an empty model
on PyTorch's meta device to get the reference positions without loading weights.

```bash
export NANOSGL_QWEN_PATH="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
python -m pytest -q tests/unit/test_parity_runner.py -k prompt_ids_and_pixels
```

## Independent sampling

```bash
python tests/parity.py --temperature 1
```

[All 30 independent replies per library](qwen3.8-27b/sampling.md) reached EOS.
Transformers and nanosgl each answered **25/25** fixed questions correctly.
All 30 pairs differed in at least one generated token. On a separate replay of
the 5,382 generated Transformers tokens, nanosgl matched every target
log-probability and ordered top-five prediction. [See the full metrics](qwen3.8-27b/sampling.json).

The default seeds are 42, 123, 456, 789 and 1024. Use `--seeds` to provide
a different set. The runner records five independent replies per input and
engine. The [reasoning report](qwen3.8-27b/reasoning.md) shows the counts, mean and range
for each input. Count the generated tokens before the first `</think>`. The
opening tag comes from the prompt. A reply without a closing tag is marked
incomplete and excluded from the mean. A small sample can reveal a large
difference, but cannot establish that the distributions are the same.

The video accounts for the largest difference. Transformers averaged
505.8 reasoning tokens and nanosgl averaged 907.0, including one 1,670-token
sample. On the financial report, the means were 177.2 and 177.4.
Across all 30 replies, Transformers generated 5,382 tokens and nanosgl
generated 7,347, including answers and EOS.

The [Qwen thinking settings](https://huggingface.co/Qwen/Qwen3.8-27B) are
`temperature=1`, `top_p=0.95`, `top_k=20`, `min_p=0`, `presence_penalty=0`
and `repetition_penalty=1`. Libraries without a parameter use its no-op
behavior. Each library samples its own answer. A shared seed can produce
different draws across libraries.

For the score comparison, when the samples differ, nanosgl runs a **separate**
pass over the Transformers continuation. This gives both engines exactly the
same history for each generated target. Neither free answer changes. Prompt
scores are already covered by the greedy run. Accuracy uses exact answer text
after the thinking block, with outer whitespace removed. It is independent
of the score comparison.

## SGLang

[SGLang 1.0.0](qwen3.8-27b/sglang-greedy-comparison.json) got all five
fixed answers right. It worded the KV explanation differently. All three
engines reached EOS on every input. Only the France and financial report
replies matched token for token, including reasoning. Transformers and
nanosgl match exactly, so the table applies to either comparison with SGLang.

| Input | Generated tokens, Transformers and nanosgl / SGLang | Identical generated IDs | Exact target log-probabilities | Median absolute error | Max prefill error | Max decode error |
|---|---:|---|---:|---:|---:|---:|
| France | 33 / 33 | Yes | 16/111 | 0.0067 | 0.6247 | 0.1643 |
| KV cache | 56 / 56 | No | 6/103 | 0.0025 | 0.3935 | 0.0695 |
| Financial report | 189 / 189 | Yes | 161/10,140 | 0.0768 | 17.8140 | 0.0496 |
| Mallard | 76 / 68 | No | Unverified | — | — | — |
| PIA26811 | 1,059 / 2,119 | No | Unverified | — | — | — |
| Candy | 119 / 119 | No | Unverified | — | — | — |

Errors are in nats. We compare only identical text histories and targets.
For the KV explanation, the first 44 generated tokens match. This gives
59 prompt targets and 44 reply targets before the histories diverge.
Across the three text inputs, 10,270 of 10,354 predictions have the same
most likely token. Only 34 match on all five ordered IDs and their scores.

**All three greedy text comparisons with SGLang fail at least one historical
dense-model bound.** The [earlier harness](https://github.com/akjindal53244/nano-sglang/blob/a59d2ea/tests/parity.py#L111-L124)
calibrated these on short prompts. They are a diagnostic for long contexts.
Visual inputs and independent samples have no comparable SGLang score verdict.

| Absolute error or distribution metric (nats) | Earlier limit | Financial report |
|---|---:|---:|
| Median target error | 0.06 | 0.0768 |
| Maximum target error | 0.75 | 17.814 |
| Maximum decode error | 0.20 | 0.0496 |
| Largest margin on a top-1 change | 0.50 | 4.125 |
| Mean KL lower bound | 0.001 | 0.00363 |
| Maximum KL lower bound | 0.05 | 4.004 |

France and the KV explanation both exceed the mean KL bound. In the financial
report, 45 shared predictions have a KL lower bound above 0.1 and nine above
1. The largest value is at score 2,688, followed by 9,309 and 1,088. At 2,688
the probability of `<|im_end|>` shifts from about 0.44 to 0.9986. See the
[raw comparison](qwen3.8-27b/sglang-greedy-comparison.json).

The largest **target** difference occurs inside the financial report after
`expected inflation over the`. At zero-based score index 1,562, the target
is token 1727 (` next`). Transformers and nanosgl give it −7.8910 nats.
SGLang gives it −25.7050. Both rank `<|im_end|>` first at that point.
The next score differs by 0.2694 nats. All three generate the same 189
tokens and finish with `108000`.

To check the scorer, we also called `model(**inputs)` once on the entire
financial prompt and computed log-softmax on all the logits at once.
Every one of the 9,951 prompt scores matched Transformers generation and
nanosgl exactly. SGLang returned its own identical prompt scores across
all five sampling seeds. This rules out the runner's blockwise scoring as
the cause of this gap. Which engine operation first diverges remains open.

SGLang reports zeros for visual placeholders and does not expose processed
pixels in the generation result. For the two photos, every other prompt ID
matches. For candy, all three produce 119 tokens and answer `Turtle`, but
only the first 104 generated IDs match. For the video, Transformers and
nanosgl select 71 frames and repeat the last frame to form 36 pairs.
SGLang uses 35 pairs, giving 9,341 prompt tokens instead of 9,606.
Each library uses its own default processing.

At temperature 1, SGLang also answered 25/25 fixed questions correctly.
[Of its 30 samples](qwen3.8-27b/sglang-sampling-comparison.json), three matched
nanosgl token for token and none matched Transformers. These are independent
samples. We do not compare SGLang scores on different histories. Compare the
[individual reasoning counts](qwen3.8-27b/reasoning.md) across all three.

### Why the France prompt has a larger error than the reply

In the token explorer, choose France, Transformers vs SGLang, greedy, score 18.
The leading dot in `·validate` represents a space. Qwen's `xhigh` template
inserted this word before the geography instruction. All three libraries
received identical prompt IDs. Score 18 uses the prefix through the comma at
`prompt[18]` to predict `prompt[19]`, token 9307. The prompt supplies the actual
word regardless of the prediction. Both models ranked ` but` first.

| Scope | Targets | Largest absolute log-probability difference (nats) | Score index |
|---|---:|---:|---:|
| Prompt | 78 | 0.624664 | 18 |
| Generated reply including reasoning and EOS | 33 | 0.164254 | 81 |

The first reply token belongs to the reply even though prefill predicts it.
All 33 generated IDs matched. Transformers and nanosgl also agreed on every
one of the 111 scores.

The difference at score 18 is already present before log-softmax. We captured
the BF16 output of the language model head. A separate SGLang run with
observation hooks and graphs disabled reproduced all 111 stock scores and
ordered top-five rows. Its logit for ` validate` was 13.6875 and its top
logit was 28.25. Transformers gave 13.9375 and 27.875. Subtracting the top
logit from the target gives a difference of 0.625 before normalization.

The first differences occur in layer 0. On identical input embeddings, the
FlashInfer RMSNorm used by SGLang and the PyTorch RMSNorm used by Transformers
rounded three values differently in the 19-token prefix. Separately, combining
QKV and Z into one matrix multiplication changed 14 of the 10,240 QKV values
at the comma even with identical normalized inputs. Both computations use
the same BF16 weights. The order of operations affects rounding.

| Experiment | Log probability of ` validate` |
|---|---:|
| Transformers control | −13.939803 |
| Change only the first RMSNorm to FlashInfer | −14.189951 |
| Pack only the first QKV and Z projections | −14.252048 |
| Stock SGLang | −14.564467 |

Each middle row changes one operation in an isolated replay and keeps the
remaining layers fixed. The effects interact and cannot be added together.
Changing every token after the comma, including the target, left all 248,320
Transformers logits at this position identical. In a separate SGLang check,
requesting the score of ID 9307 explicitly gave the same −14.564467 and
the same top five even after replacing the suffix. These experiments explain
why the engines can disagree on an input score while choosing the same reply.
The original comparisons keep the full measured difference.

Run the [first-layer experiment](../../tests/replay/diagnose_prompt.py) on the
same GPU from the repository root. It reads the saved traces and writes no
benchmark results.

```bash
python tests/parity.py example france --libraries transformers sglang --output-dir .parity/prompt-check
python -m tests.replay.diagnose_prompt --output-dir .parity/prompt-check
```

### Install SGLang locally

All three libraries use the same Python environment, PyTorch 2.14.1 and
Transformers 5.19.0. Install the optional SGLang engine once from the repo root.

```bash
source .venv/bin/activate
uv pip install -e '.[dev,benchmark,sglang]' -c constraints.txt
uv pip check
```

Collect fresh outputs for all three libraries in one command per mode.

```bash
python tests/parity.py --libraries transformers nanosgl sglang
python tests/parity.py --libraries transformers nanosgl sglang --temperature 1
```

The stock Engine controls preprocessing, kernels and generation. The runner
sets the seed once per SGLang engine, so the order of sampled inputs matters.
The SGLang reports describe differences. The exact equality check applies
only to the Transformers and nanosgl comparisons.

## Run the candy example

These commands run all three libraries on the same photo. The sampled run uses
all five seeds. For the [one-seed example](../../README.md#run-one-input), add
`--seeds 42` to both the generation and reuse commands at temperature 1.
Keep single-example draws separate from the full suite because SGLang seeds
each sequence of requests once.

```bash
python tests/parity.py example candy --libraries transformers nanosgl sglang --output-dir .parity/candy-run
python tests/parity.py example candy --libraries transformers nanosgl sglang --output-dir .parity/candy-run --temperature 1
```

Select one engine with `--libraries transformers`, `--libraries nanosgl` or
`--libraries sglang`. Omit `--libraries` to compare Transformers and nanosgl.
Use `--temperature 1 --seeds 123` for one sampled draw. Rebuild the reports
from saved results without loading any models.

```bash
python tests/parity.py example candy --output-dir .parity/candy-run --reuse transformers nanosgl sglang
python tests/parity.py example candy --output-dir .parity/candy-run --temperature 1 --reuse transformers nanosgl sglang
```

## Inspect or reuse results

Run `python tests/parity.py example list` to see the other input names.
Each library prints its answer and writes a trace under
`.parity/qwen38/<example>/`. Each trace includes token IDs and scores. The report
contains the final answers and summary metrics. A single example writes the
report in its own directory. The full suite writes it in `.parity/qwen38/`.
Use `--output-dir` to keep another run separate.

When running Transformers alongside another library, the runner loads the
checkpoint in a temporary process for Transformers. On our GPU a cuBLAS
workspace kept 51 GiB reserved after the model was deleted. Process exit
releases that memory before nanosgl starts.
A single library runs directly.

`--resume` fills missing files for the selected libraries, which default
to Transformers and nanosgl. Naming a library after `--reuse` adds its saved
results to the comparison and requires the files to exist. A missing sampled
score replay can still require a nanosgl forward pass.

To resume a partial SGLang sampling run, the runner repeats the earlier
draws for that seed and verifies their IDs before filling the gaps. It keeps
the original traces. Reuse checks the conversation, file paths, checkpoint
revision, token budget and sampling settings. It does not detect a new library
version or changed bytes at the same path. Rerun affected libraries after code,
dependency or input changes.

Rebuild both reports from a complete local run without loading weights.

```bash
python tests/parity.py --reuse transformers nanosgl sglang
python tests/parity.py --temperature 1 --reuse transformers nanosgl sglang
```

These results cover the six single-request inputs above. They do not establish
batch, multi-GPU or serving-mode parity. Earlier tests are
[archived in Git](https://github.com/akjindal53244/nano-sglang/tree/a59d2ea/docs/parity).
