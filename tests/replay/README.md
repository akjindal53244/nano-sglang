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
| [sglang.py](sglang.py) | SGLang reports native scores. Compare rankings through the first differing greedy text token and target scores up to the preceding token. Visual scores remain unverified. |

## Read the comparison

For Transformers and nanosgl reference mode, a successful comparison requires complete answers
through EOS, identical generated IDs and final text, and exact scores at both temperatures. Expected-answer accuracy is reported separately. SGLang
differences appear in `sglang-*-comparison.json` and do not decide this exit status.

Use `python tests/parity.py example france --serving` to check the experimental paged
backend. The [historical score limits](../../docs/parity/README.md#sglang) are diagnostic.
`--full-kl` writes all raw FP32 log probabilities into a temporary directory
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

## Investigate a prompt difference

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
