# Qwen3.8-27B parity

For Inkling-2-Mini, see its [results and diagnostics](inkling-2-mini/README.md),
[interactive report](inkling.html) and [reproduction commands](../../tests/README.md#inkling-checkpoint-comparison).
Both models use the [same six conversations](inputs/README.md).

[Run a single example](#run-the-candy-example) · [Reproduce the full table](../../README.md#reproduce-the-full-table-and-html-report)
· [Run only nanosgl again](../../tests/README.md#resume-or-compare-all-three-libraries)
· [Trace a score](../../tests/replay/README.md)
· [Compare native batches](qwen3.8-27b/batches.md#exactness)

## Interactive report

Open [report.html](report.html) in a current browser from a local checkout.
GitHub shows the source. The offline report includes 108 free generations, six per
input per library. Transformers and nanosgl needed no forced replays.

- **Overview** compares generated IDs and token scores separately. Select
  **Inspect peak at 5,448** to compare the engines on the Alice prompt.
- **Inputs & replies** shows the full conversation, model outputs, reasoning
  lengths, stop reasons and the first token where the selected pair differs.
- **Token explorer** highlights individual tokens. Use the arrow keys to move
  between targets, filter by prompt or reply, or jump to the final answer.
  **Largest |Δ| in view** respects the current filter and search. Select a
  single library to inspect an unpaired trace.
- **Export** saves comparisons as CSV or JSON. The complete JSON includes
  the unrounded traces and token labels. It contains only the recorded targets
  and top five predictions for each position, plus summaries of the full vocabulary check.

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
We ran nanosgl with its default eager BF16 path, one request at a time on
one RTX PRO 6000 Blackwell with the
[official BF16 checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0).
The default `--max-new-tokens 8192` leaves room for reasoning. EOS stays enabled.

The [CPU input check](#check-the-inputs-without-loading-model-weights) covers
all six conversations. Alice spans 15,162 prompt tokens. The border collie
clip yields 8,800 visual tokens in an 8,955-token prompt. Run the full suite
afresh after changing the input order. SGLang seeds
each engine once, so later sample draws can change when an earlier input changes.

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

The single-request suite uses `LLM(checkpoint)`. The [batch suite](../../tests/README.md#batch-parity)
uses the same default engine and submits a whole list at once. Transformers
runs its standard `generate` call on that list with left padding. The suites
use the same scoring code. The greedy test compares every prompt target
after the first and all generated tokens including EOS. The five sampled
runs score generated tokens and check free generation, with no forced replay.

Offline batches can share a matrix across rows. Continuously scheduled
requests still run projections individually in reference mode. Both gather
paged KV for SDPA. [Measure latency and throughput](../../benchmark/README.md#qwen38-27b-vs-transformers)
separately so recording full-vocabulary distributions stays outside the timer.
The experimental `--attn sdpa,fi` option batches projections, distributes TP
compute and decodes directly from pages. To measure it separately, run

```bash
python tests/parity.py --serving
python tests/parity.py --serving --temperature 1
```

These commands write to `.parity/qwen38-serving`. All six
[experimental greedy comparisons](qwen3.8-27b/serving-greedy.json) failed exact
score parity. Three free replies were identical. Both modes require exact
matches, including generated IDs. The [historical bounds](#sglang) are diagnostic.
If a reply changes, a separate replay isolates scoring differences on a shared
history. The original generation still fails.

The traces record the software versions, GPU, source revision and selected
SGLang settings. To diagnose activation
precision separately, run `python -m nanosgl --model Qwen/Qwen3.8-27B --shell --fp32-decoder`.
This diagnostic expands one decoder block at a time from the same BF16 weights.
It uses FP32 activations, KV and convolution history, keeps the original vision
tower, and does not change the baseline or recover checkpoint precision.

## Greedy generation

```bash
python tests/parity.py --full-kl
```

[All six replies](qwen3.8-27b/greedy.md) matched on every generated ID, length,
stop reason and answer. Each engine got all five fixed answers right.
[All 37,024 prefill and 584 cached decode rows](qwen3.8-27b/greedy.json) matched
exactly, across the entire vocabulary.

[Transformers 5.19.0](../../tests/replay/runner.py) uses the checkpoint's
`AutoProcessor.apply_chat_template`, `AutoModelForMultimodalLM.from_pretrained`
with `device_map="auto"` and `generate(do_sample=False)`. The nanosgl prefill
budget was 2,048 tokens. Of the 37,608 targets, 15,606 were prompt text and
control tokens, 21,412 were image or video placeholders and 590 were generated.
The first generated token of each reply belongs to prefill. Placeholder
scores help compare hidden states and carry no answer-quality meaning.

Transformers and nanosgl share the template, processor, vision encoder,
`get_rope_index`, FLA delta kernels, eager SDPA, multinomial sampling and prompt scorer. The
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
own output head in 64-row blocks. A read-only hook on the final decoder
norm saves the prompt rows without retaining every layer’s output. Generated
logits come from the original generation calls. The JSON includes mean, median and maximum absolute errors
in nats, top-1 agreement, exact top-five rows and a lower bound on KL divergence
from the recorded top-five probabilities.

`--full-kl` also writes temporary FP32 log probabilities for every vocabulary
column. We compare both matrices in tiles before deleting them. An identical
row has KL zero by definition. Otherwise the scorer normalizes both rows in
FP64 and sums `p × (log p − log q)` with Transformers as `p`. Every log
probability must match even if the computed KL rounds to zero. The JSON stores
the number of identical rows and mean and maximum full KL per conversation.
Reproducing this check requires a fresh pair and about 55 GiB of free disk.

### Check the inputs without loading model weights

Point the test at the same cached snapshot. The check builds an empty model
on PyTorch's meta device to get the reference positions without loading weights.

```bash
export NANOSGL_QWEN_PATH="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
python -m pytest -q tests/unit/test_parity_runner.py -k prompt_ids_and_pixels
```

## Independent sampling

```bash
python tests/parity.py --temperature 1 --full-kl
```

[All 30 pairs](qwen3.8-27b/sampling.md) independently generated identical
replies through EOS. Both libraries answered 25/25 fixed questions correctly.
[All 3,554 generated targets](qwen3.8-27b/sampling.json) had identical
full distributions. No continuation needed replay.

The default seeds are 42, 123, 456, 789 and 1024. Use `--seeds` to provide
a different set. The runner records five independent replies per input and
engine. The [reasoning report](qwen3.8-27b/reasoning.md) shows the counts, mean and range
for each input. Count the generated tokens before the first `</think>`. The
opening tag comes from the prompt. A reply without a closing tag is marked
incomplete and excluded from the mean. A small sample can reveal a large
difference, but cannot establish that the distributions are the same.

Previously nanosgl consumed random draws on unfinished prompt chunks and used
a different sampling kernel. The eager Qwen path now samples only when it
needs a token, applies top-k and top-p in the same order and draws with PyTorch
`multinomial`. Each library starts from the same seed. Neither reads the
other's choice during generation.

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

[SGLang 1.0.0](qwen3.8-27b/sglang-greedy-comparison.json) got all five fixed
greedy answers right. The comparisons below are identical against Transformers
and nanosgl. **All three text inputs fail exact parity.**

We regenerated the Transformers and nanosgl traces at `2980bd2` and rescored
the saved SGLang 1.0.0 generations against both. SGLang ran at `f00c93b`
for greedy decoding and at `ac97ce5` and `004f4c4` for sampling. Each trace
retains its original engine settings and revision.

| Input | Generated IDs, nanosgl / SGLang | Same IDs | Exact log-probs | Median error | Max prefill error | Max decode error |
|---|---:|---|---:|---:|---:|---:|
| France | 33 / 33 | Yes | 16/111 | 0.0067 | 0.6247 | 0.1643 |
| KV cache | 56 / 56 | No | 6/103 | 0.0025 | 0.3935 | 0.0695 |
| Alice | 203 / 203 | Yes | 84/15,364 | 0.1246 | 21.1557 | 0.0813 |
| Mallard | 76 / 68 | No | Unverified | — | — | — |
| Border collie | 103 / 103 | Yes | Unverified | — | — | — |
| Candy | 119 / 119 | No | Unverified | — | — | — |

Errors are in nats. The KV explanation shares 59 prompt targets and 44
generated targets before diverging. At zero-based score 103, the engines
see the same history but choose different tokens. Transformers and nanosgl
favor “instead” over “during” by 0.125 nats. SGLang favors “during” by 0.250
nats. Their margins add up to **0.375 nats**. Expand [the first different reply
token](report.html#tokens?input=kv-cache&pair=sglang) to inspect both rankings.
We exclude that row from target
log-probability errors because the targets differ. Across the three text
inputs there are 15,578 shared targets and 15,579 shared histories. Of those
histories, 14,878 have the same top token and nine match on all five ordered
tokens and scores. The mean KL lower bounds of 0.001412, 0.001246 and
0.024981 all exceed the
[earlier short-prompt diagnostic](https://github.com/akjindal53244/nano-sglang/blob/a59d2ea/tests/parity.py#L111-L124)
of 0.001.

For Alice, score 5,448 has the largest target error, 21.1557 nats. Both
engines prefer `<|im_end|>` there. At score 11,405 the KL lower bound peaks at
10.5326 nats and the top tokens differ. The France investigation below does
not establish the cause of either discrepancy.

SGLang's visual placeholders carry cache identifiers and its API does not
expose processed pixels. The dog video also produced a 5,915-token prompt
versus 8,955 in Transformers. Matching the video answer cannot verify these
inputs. [Temperature 1](qwen3.8-27b/sglang-sampling-comparison.json) produced
0/30 identical replies. Each engine got 25/25 fixed answers right. Sample
score parity is unverified.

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
python tests/parity.py --libraries transformers nanosgl sglang --full-kl
python tests/parity.py --libraries transformers nanosgl sglang --temperature 1 --full-kl
```

The stock Engine controls preprocessing, kernels and generation. The runner
sets the seed once per SGLang engine, so the order of sampled inputs matters.
The SGLang reports describe differences. The exact equality check applies
only to the Transformers and nanosgl comparisons in `tests/parity.py`.
The [suite runner](../../tests/README.md#run-the-parity-suite) also fails
on comparable SGLang mismatches.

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

The interactive report covers six single-request inputs. See the
[separate batch results](../../README.md#batch-speed-and-exactness).
Multi-GPU and paged serving remain outside the passing results. Earlier tests are
[archived in Git](https://github.com/akjindal53244/nano-sglang/tree/a59d2ea/docs/parity).
