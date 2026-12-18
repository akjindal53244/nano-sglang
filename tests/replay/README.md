# Follow one parity score

Use [tests/run_parity.py](../run_parity.py) for a [live suite or native batch](../README.md#run-the-parity-suite).
To inspect an individual trace, run the short France conversation from
the repository root in the [shared environment](../../README.md#run-it).

```bash
python tests/parity.py example france --output-dir .parity/prompt-check
```

Compare `transformers-greedy.json` and `nanosgl-greedy.json` under
`.parity/prompt-check/france/`. Greedy score `i` predicts token `i + 1` in the
combined prompt and reply. For a prompt of length `P`, score `P − 1` predicts
the first generated token. The last score includes EOS when the model stops.

| File | What to follow |
|---|---|
| [inputs.py](inputs.py) | `EXAMPLES` holds the messages, local assets and expected answers. `prepare_generation_request` records the exact request. |
| [runner.py](runner.py) | Transformers uses `generate`. nanosgl observes the decoder output and sampler. Both save the independent reply first. |
| [scores.py](scores.py) | `compare_with_transformers` checks IDs, then compares target log-probabilities and the ordered top five IDs and scores. |
| [sglang.py](sglang.py) | SGLang reports native scores. Qwen compares shared greedy text prefixes. Inkling also scores the reference continuation in a separate prefill. |

## Read the comparison

For Qwen3.8 reference mode, passing against Transformers requires complete
answers through EOS, identical generated IDs and final text, and exact
scores at both temperatures. Expected-answer accuracy is reported separately.
`tests/parity.py` writes SGLang differences to `sglang-*-comparison.json`.
The [live suite](../run_parity.py) also includes SGLang failures in its exit status.

Use `python tests/parity.py example france --serving` to check the experimental paged
backend. The [historical score limits](../../docs/parity/README.md#sglang) are diagnostic.
For Qwen3.8, `--full-kl` writes FP32 log probabilities into a temporary directory
and compares every vocabulary entry in tiles. The JSON keeps the number of
identical rows and the mean and maximum KL in nats. Without this flag the
top-five comparison provides only a lower bound.
New traces record runtime versions, the GPU, CUDA and the repository revision. A `-dirty` suffix flags uncommitted changes to tracked files.
The SGLang trace also includes selected resolved server settings.

At either temperature each library generates freely. For individual requests,
if replies differ, nanosgl scores the Transformers tokens on a separate pass.
Those scores live in `replay`. Sampled score index zero predicts the first
generated token. `reasoning.md` counts only the independent replies.

Native batches share both generation functions in [runner.py](runner.py).
For a mixed-length batch, ignore left padding when scoring the prompt and
stop each row at its own EOS. [batch_parity.py](../batch_parity.py) compares
distributions through the first differing choice. It never forces the rest
of a batched reply.

## Inkling scores

[Run the six conversations](../README.md#inkling-checkpoint-comparison) with
`--model thinkingmachines/Inkling-2-Mini`. Transformers and nanosgl apply the language
head to normalized prompt states in tiles of 64 rows, then apply Inkling's
logit softcap in FP32. Each actual generated prediction comes directly from
the model before the sampling filters. Every row has 200,058 columns.

The default Inkling comparison reads corresponding tiles of raw scores from
disk. For each row, let P be Transformers' distribution and Q be nanosgl's.
It sums `P(token) * (log P(token) - log Q(token))` over the entire vocabulary.
Identical logits give zero KL. The test also counts equal logits since a
constant shift can leave probabilities unchanged. The top-five KL lower
bound alone can miss differences in the tail.

The standard SGLang trace contains target and top-five log-probabilities.
Its KL column is a lower bound. The engine replaces image token IDs with internal cache hashes.
The collector requests the real placeholder's score at those positions and
retains the engine's reported IDs. A matching layout covers the count and
location of patches. It makes no claim about the image features themselves.

For full reply KL, `--full-kl` asks stock SGLang for every vocabulary entry
at each Transformers reply position. A request supplies the original prompt
plus the continuation through that position. SGLang predicts each target
from the tokens before it. Its flat output format keeps up to 96 rows per
request manageable. The runner restores vocabulary order, checks each target
and computes KL in FP64. The report lists this second measurement separately
because a score-only prefill can give different probabilities from cached
generation. It includes EOS and excludes prompt rows. The nanosgl comparison
shares this result only when every raw logit matches Transformers.

The shared prefix contains only matching IDs from the independent replies. If
generation diverges, the separate SGLang replay submits the prompt plus the
Transformers continuation with zero requested new tokens. Those scores use
prefill kernels even where the original reply used cached decoding. Inspect
the independent replies for actual answers, length and termination.

To investigate the largest prompt difference, follow the
[Alice experiment](../../docs/parity/inkling-2-mini/README.md#why-the-alice-prompt-score-moves).
It keeps the prefix fixed and tests how routing later tokens to experts
affects the earlier scores in a single prefill.

## Investigate a Qwen prompt difference

Add a stock SGLang run to the saved Transformers result from the first command.
The diagnostic reads both greedy traces and loads the model on the GPU.
It varies one operation at a time without
modifying the saved results.

```bash
python tests/parity.py example france --libraries sglang --reuse transformers --output-dir .parity/prompt-check
python -m tests.replay.diagnose_prompt --output-dir .parity/prompt-check
```

See [the France experiment](../../docs/parity/README.md#why-the-france-prompt-has-a-larger-error-than-the-reply)
for the measured effect. Run `python -m pytest -q tests/unit/test_parity.py tests/unit/test_parity_runner.py tests/unit/test_batch_parity.py`
after editing the runner or scoring code.
