# Qwen3.8 text inputs

[The replay script](../../../../tests/parity.py) reads these files directly.
Row numbers below start at zero and match the `prompts` arrays in the
[standard](../../qwen3.8-27b/hf.json), [512-token chunk](../../qwen3.8-27b/hf-512.json)
and long Transformers reports. The [original long targets](../../qwen3.8-27b/hf-long.json)
and [whole-prompt targets](../../qwen3.8-27b/hf-long-whole.json) share these
input IDs. Their generated continuations differ.

| Run | Row | Input | Qwen3.8 tokens |
|---|---|---|---:|
| Standard and 512 | 0 | [Capital of France](france.txt) | 5 |
| Standard and 512 | 1 | [Python completion](fibonacci.txt) | 17 |
| Standard and 512 | 2 | [Retrieve item 5 from 220 facts](retrieval-2743.txt) | 2,743 |
| Standard and 512 | 3–6 | [Arithmetic, KV caching, haiku and planets](chats.json) | 62, 60, 59, 62 |
| Long | 0 | [Retrieve item 5](retrieval-4096.txt) | 4,096 |
| Long | 1 | [Retrieve item 17](retrieval-8192.txt) | 8,192 |

Read the text files as UTF-8 and keep every character. The Python prompt ends
in a newline. The other raw prompts do not. Each retrieval fact assigns item
`i` the code `(i * 7919) % 10007`. The two longer inputs end the fact list
mid-sentence and use three ` X` markers to fit the question into the exact
token budget.

Each chat includes its original `messages` and the complete `rendered` Qwen3.8
prompt. Each model renders the messages with its own checkpoint template using
`tokenize=True`, `add_generation_prompt=True` and `return_dict=False`. The
thinking options are omitted. In the pinned Qwen3.8 template this selects
`xhigh` and includes the opening `<think>` marker.

To verify every ID using the local tokenizer from revision
`37561816e66b5b9153b1b64c10968c18c1e6f4a0`, run from the repository root.

```bash
NANOSGL_QWEN_PATH=/path/to/snapshot python -m pytest -q tests/test_parity.py -k published_qwen_text_inputs
```
