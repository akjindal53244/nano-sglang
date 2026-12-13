# Follow one parity score

Use [tests/parity.py](../parity.py) from the repository root in the
[shared environment](../../README.md#run-it). Try the short France conversation.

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
| [scores.py](scores.py) | `compare_generation_results` checks IDs, then compares target log-probabilities and the ordered top five IDs and scores. |
| [sglang.py](sglang.py) | SGLang reports native scores. Qwen compares shared greedy text prefixes. Inkling also scores the reference continuation in a separate prefill. |

## Read the comparison

For Transformers and nanosgl, a successful comparison requires complete answers
through EOS and exact scores. Greedy runs also require identical generated IDs
and final text. Expected-answer accuracy is reported separately. SGLang
differences appear in `sglang-*-comparison.json` and do not decide this exit status.

At temperature 1 each library samples freely. If the replies differ, nanosgl
then scores the Transformers tokens on a separate pass. Those scores live in
`replay`. Sampled score index zero predicts the first generated token.
`reasoning.md` counts only the independent replies.

## Inkling scores

[Run the six conversations](../README.md#inkling-checkpoint-comparison) with
`--model inkling-2-mini`. Both Transformers and nanosgl apply the language
head to normalized prompt states in tiles of 64 rows, then apply Inkling's
logit softcap in FP32. Each actual generated prediction comes directly from
the model before the sampling filters. Every row has 200,058 columns.

`compare_full_vocabulary` reads corresponding tiles of raw scores from disk.
For each row, let P be Transformers' distribution and Q be nanosgl's.
It sums `P(token) * (log P(token) - log Q(token))` over the entire vocabulary.
Identical logits give zero KL. The test also counts equal logits since a
constant shift can leave probabilities unchanged. In contrast, the top-five
KL lower bound can miss differences in the tail.

SGLang returns target and top-five log-probabilities. Its KL column is the
lower bound. The engine replaces image token IDs with internal cache hashes.
The collector requests the real placeholder's score at those positions and
retains the engine's reported IDs. A matching layout covers the count and
location of patches. It makes no claim about the image features themselves.

Free-prefix scores include only targets predicted after identical IDs. If
generation diverges, the separate SGLang replay submits the prompt plus the
Transformers continuation with zero requested new tokens. Those scores use
prefill kernels even where the original reply used cached decoding. Inspect
the free generations for actual sampled answers, length and termination.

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
for the measured effect. Run `python -m pytest -q tests/unit/test_parity.py tests/unit/test_parity_runner.py`
after editing the runner or scoring code.
