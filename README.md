# nanosgl

A small LLM inference engine for learning how serving works, from a chat message
to GPU execution and back. This educational revamp builds on
[sgl-project/mini-sglang](https://github.com/sgl-project/mini-sglang), with the
readability goals of [nanoGPT](https://github.com/karpathy/nanoGPT) and
[nanochat](https://github.com/karpathy/nanochat).

Explore two multimodal models in your browser. [Inside Qwen3.8-27B](#inside-qwen38-27b)
follows a candy photo through a dense decoder. [Inside Inkling-2-Mini](#inkling-2-mini)
shows how reusing the middle 12 layers turns 24 layers into 48 steps.
Each guide links directly to the implementation. Compare [Qwen](#qwen38-27b-parity) and
[Inkling](#inkling-parity) against Transformers and SGLang on six conversations.

The engine uses Python and PyTorch with no native extensions of its own.
One scheduler handles both offline and online Qwen inference. You can follow
continuous batching, chunked prefill, paged KV storage, CUDA graphs, CPU/GPU
overlap and parallel execution in the source. Qwen3-MoE illustrates radix
prefix reuse and expert routing.

[Source map](python/nanosgl/README.md) · [Walk through a request](docs/learning-guide.md)
· [Test commands](tests/README.md) · [Benchmark commands](benchmark/README.md)

**Qwen3.8 defaults to BF16 with eager PyTorch attention.** Offline `LLM.chat`
and `LLM.generate` can [run a whole batch together](#batch-speed-and-exactness).
The HTTP scheduler accepts requests as they arrive and still runs reference
projections individually. The experimental `--attn sdpa,fi` path batches
continuous traffic and uses paged FlashInfer decode with CUDA graphs. It changes
scores and some greedy replies. Both modes keep recurrent state private and
disable radix prefix reuse.

## Inside Qwen3.8-27B

Open [`docs/qwen3.8-27b.html`](docs/qwen3.8-27b.html) in a browser from your
local checkout. GitHub shows the HTML source. The walkthrough and its saved
parity report work offline without installing Python or loading the model.

```text
Chat → token embeddings             Image or video → vision encoder → merger
              └─────────────────────┬─────────────────────┘
                                    ↓
                   One sequence of 5,120-wide rows
                                    ↓
            16 groups of [Gated DeltaNet × 3 → full attention × 1]
                     Each layer also runs a dense MLP.
                                    ↓
       Final norm → vocabulary scores → choose one token → feed it back
```

Pick a spot on the [Candy photo](docs/parity/inputs/media/candy.JPG) to see
how its position enters the [decoder](python/nanosgl/model.py). Select any
layer to find its [recurrent state](python/nanosgl/gdn.py) or
[KV cache](python/nanosgl/kvcache.py). Step through the six prompt chunks,
then inspect the predictions for `T`, `urtle` and the stop token.

## Run it

The reference environment uses **Linux, Python 3.12 and CUDA Toolkit 13.2**.
SGLang 1.0.0, Transformers 5.19.0 and nanosgl share PyTorch 2.14.1.
The project selects PyTorch's CUDA 13.2 wheels for torch, torchvision and
TorchCodec. SGLang also requires TorchAudio 2.11.0. Its CPU wheel avoids a
CUDA 13.0 import conflict. These examples use text, images and video only.
You need an NVIDIA GPU, a compatible driver, the CUDA toolkit (`nvcc`), a C++
compiler, and Python's headers (`python3.12-dev` if you use the system Python).
FlashInfer and Triton compile kernels on first use, and the first launch can take
about a minute. Starting the shell downloads Qwen3.8-27B. Allow
about 51 GiB of GPU memory for the BF16 weights alone, plus room for
activations and caches.

```bash
git clone https://github.com/akjindal53244/nano-sglang
cd nano-sglang
uv venv --python 3.12
source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
uv pip install -e '.[dev,benchmark,sglang]' -c constraints.txt
uv pip check
python -m nanosgl --model Qwen/Qwen3.8-27B --shell --enable-thinking false
```

Use the same root `.venv` for inference, tests, parity runs and benchmarks.
Omit the `sglang` extra if you only need nanosgl and Transformers.
When replacing an older installation, use `uv venv --clear --python 3.12 .venv` in place
of the creation command above. This deletes the old environment.
The model cache and local reports in `.parity/` survive the rebuild.

Try `What is 2+2?`. The first example disables thinking for a short answer.
`/reset` clears the conversation and `/exit` closes the workers.

On the tested **RTX PRO 6000 Blackwell (SM120)**, the default `--attn auto`
uses PyTorch SDPA for Qwen3.8 and FlashInfer FA2 for Qwen3-MoE.
[constraints.txt](constraints.txt) records the tested direct dependencies.
See [TODO.md](TODO.md) for backend performance work.

## Qwen3.8-27B with text, images and video

Start with [five tokens through the hybrid decoder](docs/learning-guide.md#follow-five-tokens-through-qwen38).
The [checkpoint table](docs/qwen3.8-27b.html#config) maps weights to the
decoder, vision tower and unused draft head. See the
[Qwen checklist](docs/qwen3.8-27b-todo.md) for open questions.
The example below uses one GPU with automatic KV sizing and the default
thinking mode. nanosgl loads about 50.1 GiB of
BF16 text weights and 0.86 GiB of vision weights, including for text chats.

```bash
python -m nanosgl --model Qwen/Qwen3.8-27B --shell
```

Startup estimates vision memory from a small image and the checkpoint's
processor settings. A fixed `--num-pages` value limits the KV pool. Leave
enough room for the expanded prompt, the answer and vision activations.

Type a question or attach a local file in the shell. Each turn includes the
conversation so far. Use `/reset` to drop the previous attachments.

```text
/image docs/parity/inputs/media/mallard.jpg What bird is this?
What color is its bill?
/reset
/video docs/parity/inputs/media/border_collie_running.mp4 Does the dog run toward or away from the camera?
/exit
```

To compare an image and a clip in one turn, pass a batch of conversations to
`LLM.chat`. Each result has the same `text` and `token_ids` fields as `LLM.generate`.

```python
from nanosgl.core import SamplingParams
from nanosgl.llm import LLM

parts = [
    {"type": "image", "image": "docs/parity/inputs/media/mallard.jpg"},
    {"type": "video", "video": "docs/parity/inputs/media/border_collie_running.mp4"},
    {
        "type": "text",
        "text": "What color is the duck's bill? Does the dog run toward or away from the camera?",
    },
]
chat = [{"role": "user", "content": parts}]
with LLM("Qwen/Qwen3.8-27B") as llm:
    replies = llm.chat([chat], SamplingParams(max_tokens=128), enable_thinking=False)
    print(replies[0]["text"])
```

Offline code can also pass PIL images or a list of 2–768 equally sized PIL
frames at 24 fps. The processor receives RGB frames. For files, use PNG,
JPEG, WebP or a short MP4 with fixed dimensions, a frame count and a frame
rate. The decoder applies the MP4 display rotation before patch extraction.
Each request can include up to eight items, 32 MiB per file,
3,600 source video frames in total and 64 Mi pixels across decoded images and sampled
frames. MP4 decoding also has a separate budget of 1,073,741,824 pixels per
request. Count every frame through the last sampled frame, including skipped
frames. For example, a 1920 × 1080 clip can use up to 517 decoded frames.
The checkpoint processor chooses the resolution for each input.
nanosgl uses the installed Transformers image decoder. For JPEG files and
uploads, Transformers 5.19.0 reads pixels in file order and 5.27.1 applies
EXIF rotation. Both honor EXIF for PIL inputs. Each group of four patches
becomes a visual token.
nanosgl counts those tokens alongside timestamps, template tokens and text.
If the expanded prompt exceeds the context or estimated GPU capacity,
nanosgl rejects the request without silently resizing it.

Try the [actual prompts, photos and videos](docs/parity/inputs/), including
[a mallard](docs/parity/inputs/media/mallard.jpg) and
[a border collie video](docs/parity/inputs/media/border_collie_running.mp4). See
[how an image becomes six tokens](docs/learning-guide.md#how-an-image-becomes-six-tokens)
and [the parity measurements](docs/parity/README.md).

Qwen3.8 defaults to 32 request rows, a 2,048-token prefill budget and the naive
cache. The shell uses one row. Prefix reuse would need a matching snapshot of
every recurrent layer. Eager SDPA gathers the prefix on a resumed prompt and
on every decode step. Long prefills can pause active decodes. The default
`--reference` mode also reproduces full-width matrix shapes on each TP rank.
For each chunk it pads the two small GDN gate projections to the prompt length
to preserve BF16 rounding. At a fixed chunk size the work for those gates
[grows quadratically with prompt length](docs/learning-guide.md#why-does-a-chunk-need-to-know-the-prompt-length).
Selecting `--attn sdpa,fi` or requesting a positive CUDA graph size opts into
sharded TP compute and paged decode. In Python, use `LLM(path, attention_backend="sdpa,fi")`.

**Qwen3.8 chat defaults to thinking enabled with medium effort in nanosgl.**
The [published template](https://huggingface.co/Qwen/Qwen3.8-27B#instruct-or-non-thinking-mode)
uses `xhigh` when no effort is specified. Choose `low`, `medium` or `xhigh`
with `--reasoning-effort` in the shell or `reasoning_effort` in a chat request.
For a direct answer use `--enable-thinking false`, `llm.chat(..., enable_thinking=False)`
or `"chat_template_kwargs": {"enable_thinking": false}` over HTTP. Omit effort
when thinking is disabled. Raw prompts bypass the template.

Assistant history accepts `reasoning_content` and the template option
`preserve_thinking`. Both thinking switches work inside `chat_template_kwargs`.
HTTP returns raw generated text. On the next turn, nanosgl separates the
reasoning at `</think>` before rendering Qwen history. A truncated thought
stays intact. Increase HTTP `max_tokens` above its 1,024 default if reasoning
uses the entire budget before the answer.

## Inkling-2-Mini

Open [`docs/inkling-2-mini.html`](docs/inkling-2-mini.html) from your checkout.
Select a patch on the mallard photo, trace it through three visits to the
same layer and inspect the predicted answer token. The
[loop walkthrough](docs/learning-guide.md#how-inkling-turns-24-layers-into-48-steps)
explains why each visit needs its own cache even though the passes share
weights.

[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
accepts text and images. `LLM.chat` and `LLM.generate` process requests one
at a time, offline on one GPU. Transformers expands the compressed expert
weights for BF16 inference. Allow about 50 GiB for weights and additional
room for attention. Eager attention builds a matrix of query rows by key
columns. For long text prompts, pass `max_extend_tokens=4096` to `LLM` to
process up to 4,096 query rows at once. The cache keeps the history across
chunks. Image prompts stay in one piece.

### Install Inkling support

Use the same root `.venv` and CUDA setup as [above](#run-it). Choose one
Transformers version at a time. SGLang 1.0.0 requires 5.19.0. Inkling uses
5.27.1. If SGLang is installed, remove it with `uv pip uninstall sglang`
before switching. The install command under [Run it](#run-it) restores the
SGLang environment for the published Qwen comparison.

```bash
uv pip install -e '.[dev,benchmark,inkling]' -c constraints-common.txt
uv pip check
export PYTORCH_ALLOC_CONF=expandable_segments:True
```

Keep Hub access enabled for the first run so Transformers can fetch its
convolution kernels. Run this example from the repository root.

```python
from nanosgl.core import SamplingParams
from nanosgl.llm import LLM

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "docs/parity/inputs/media/mallard.jpg"},
            {"type": "text", "text": "What color is the duck's bill? Answer in one word."},
        ],
    }
]

with LLM("thinkingmachines/Inkling-2-Mini") as llm:
    reply = llm.chat([messages], SamplingParams(max_tokens=512))[0]
    print(reply["text"])
```

The chat template controls reasoning. Omit `reasoning_effort` for the checkpoint
default. Passing `reasoning_effort="none"` can still yield reasoning tokens.
The reply includes the model's message delimiters and excludes the stopping EOS.

### Inkling parity

Open the [Inkling report](docs/parity/inkling.html) from a local checkout
to inspect each reply, target log probability and top-five prediction. The
[same six questions](docs/parity/inputs/) run with `xhigh` reasoning. For
the border collie question, all three libraries receive eight ordered
frames from the original video. This measures a sequence of still images.

| nanosgl vs Transformers 5.27.1 | Identical replies | Exact target log-probs and ordered top five | Exact logits | Maximum full KL |
|---|---:|---:|---:|---:|
| [Greedy](docs/parity/inkling-2-mini/greedy.json) | 6/6 | 30,622/30,622 | 6,126,176,076/6,126,176,076 | 0 |
| [Temperature 1, five seeds](docs/parity/inkling-2-mini/sampling.json) | 30/30 | 8,387/8,387 | 1,677,886,446/1,677,886,446 | 0 |

The two libraries generated independently. Every reply matched through
reasoning and EOS. Greedy scores include the prompt. Sampled scores cover
the reply only. The candy answer was lowercase `turtle` twice, so both
libraries scored 28/30 on the case-sensitive questions. The KV cache
explanation has no single correct wording.

**SGLang differs from both.** With its [native GPU implementation](https://github.com/sgl-project/sglang/tree/ffc106df9d1c59cc5e950f26fb728d363344e635),
5/6 greedy and 23/30 sampled final answers matched nanosgl. The entire
generated sequence matched on 1/6 greedy and 0/30 sampled replies.
See the [three-way comparison](docs/parity/inkling-2-mini/README.md)
for prompt and reply scores, full reply KL and the first differing prediction.
The [Alice experiment](docs/parity/inkling-2-mini/README.md#why-the-alice-prompt-score-moves)
shows how expert grouping can change an earlier prompt score even inside
Transformers alone.

After [installing Inkling support](#install-inkling-support), run both
temperatures against Transformers, then open `.parity/inkling/report.html`.

```bash
python tests/parity.py --model thinkingmachines/Inkling-2-Mini
python tests/parity.py --model thinkingmachines/Inkling-2-Mini --temperature 1
python tests/build_parity_report.py --model inkling-2-mini
```

For the [SGLang comparison](tests/README.md#compare-inkling-with-sglang),
keep the saved traces and switch to the specified SGLang build. The
[scoring guide](tests/replay/README.md#inkling-scores) explains how the
separate full-vocabulary and top-five measurements.

## Qwen3.8-27B parity

**Inspect saved results without a GPU.** Open [report.html](docs/parity/report.html)
from a local checkout. To share one file with 108 generations
and the media embedded, run the following from the repo root with Python 3.11+
and open `.parity/published/report.html`.

```bash
python tests/build_parity_report.py --from-published --output-dir .parity/published
```

The [six inputs](docs/parity/inputs/) cover two short prompts, five chapters of
*Alice’s Adventures in Wonderland*, two photos and a video of a border collie.
Three have system messages. All use `xhigh` thinking and the same BF16 checkpoint.

**For single requests, the default nanosgl path matched Transformers 5.19.0 on all 36 runs.**
Both generated their own replies on one RTX PRO 6000 Blackwell using PyTorch
2.14.1 and CUDA 13.2. All reasoning and answer tokens, lengths and EOS stops
matched. Every one of the 248,320 log probabilities at every scored position
was identical. Mean and maximum full-vocabulary KL divergence were zero.

| Comparison with nanosgl | Exact target log probabilities | Exact ordered top five | Identical replies including reasoning | Correct fixed answers |
|---|---:|---:|---:|---:|
| [Transformers, greedy](docs/parity/qwen3.8-27b/greedy.md) | 37,608/37,608 | 37,608/37,608 | 6/6 | 5/5 each |
| [Transformers, temperature 1](docs/parity/qwen3.8-27b/sampling.md) | 3,554/3,554 | 3,554/3,554 | 30/30 | 25/25 each |
| [SGLang 1.0.0, greedy](docs/parity/README.md#sglang) | 106/15,578 on shared text histories | 9/15,579 | 3/6 | 5/5 each |
| [SGLang, temperature 1](docs/parity/qwen3.8-27b/sglang-sampling-comparison.json) | Unverified | Unverified | 0/30 | 25/25 each |

The greedy comparison covers 15,606 prompt text and control targets, 21,412
visual placeholders and 590 generated tokens. Placeholders test hidden states.
The five sampled runs per input score generated tokens only. [Reasoning
lengths](docs/parity/qwen3.8-27b/reasoning.md) include the individual draws.

Transformers and nanosgl share the template, processor, vision encoder,
M-RoPE position builder, FLA kernels, PyTorch SDPA, multinomial sampling and
score calculation. This tests nanosgl's decoder, scheduling and state handling
on single requests. **SGLang score parity fails on all three text inputs.**
On the KV question, the ranking comparison includes the prediction where
the replies first split. The target log-probability comparison stops one row
earlier. SGLang media and sampled scores are unverified. See the [method and limitations](docs/parity/README.md).

### Run the complete Transformers check

```bash
python tests/run_parity.py --models Qwen/Qwen3.8-27B --libraries transformers nanosgl
```

Open the printed `.parity/runs/<UTC timestamp>/report.html` as the suite runs.
The same directory holds `results.json`, the logs and each engine's traces.
Fresh Transformers and nanosgl runs compare the full vocabulary by default.
Allow 55 GiB for temporary scores. The runner exits nonzero on a mismatch.
[Choose models, examples, libraries, temperatures or seeds](tests/README.md#run-the-parity-suite).

### Run one input

Use the [root environment](#run-it) on a GPU with space for the 27B model.
The runner loads one library at a time and prints each answer and file path.
Start with the [candy photo](docs/parity/inputs/media/candy.JPG). The expected
answer is `Turtle`. This command runs greedy generation and one sampled draw.

```bash
python tests/run_parity.py --models Qwen/Qwen3.8-27B --examples candy \
  --libraries transformers nanosgl --seeds 42
```

Open the timestamped `report.html`. Each per-model directory contains
`greedy.md`, `sampling.md` and per-library JSON traces. To include SGLang,
add `sglang` after `nanosgl` in the command.

### Reproduce the full table and HTML report

Install the `sglang` extra and FFmpeg shared libraries for the video.
This command runs both temperatures and writes a timestamped summary
plus a detailed token explorer under `Qwen3.8-27B/report.html`. It exits
nonzero for the SGLang text mismatches recorded above.

```bash
python tests/run_parity.py --models Qwen/Qwen3.8-27B
```

You can also rerun nanosgl against the greedy traces from **your own** full
run. Replace `<timestamp>` with that run’s directory name. The checked-in
summaries cannot serve as traces. Reusing a reference skips the fresh
full-vocabulary comparison.

```bash
python tests/run_parity.py --models Qwen/Qwen3.8-27B --temperatures 0 \
  --reuse-from ".parity/runs/<timestamp>" --reuse transformers sglang
```

See [test commands](tests/README.md) for resuming partial runs and
[how to interpret parity](docs/parity/README.md) for score definitions.

### Batch speed and exactness

**All 72 replies in two-request batches matched Transformers** across the six
examples, greedy and five sampled seeds. All 82,760 scored positions matched
over the whole vocabulary, with zero KL. The separate mixed-length pair and
the KV-cache checks at batch sizes 1, 8 and 32 also passed.

On one RTX PRO 6000 Blackwell, the 60-token KV-cache prompt gave the following
medians over three timed pairs. Each request produced 33 tokens. Decode tok/s
counts all requests and excludes the first token. The latency columns include
preprocessing, prefill, decoding and detokenization.

| Batch | Transformers decode tok/s | nanosgl decode tok/s | Transformers latency | nanosgl latency |
|---:|---:|---:|---:|---:|
| 1 | 23.08 | 22.97 | 1.440 s | 1.444 s |
| 8 | 166.79 | 168.23 | 1.633 s | 1.616 s |
| 32 | 561.30 | 625.95 | 2.162 s | 1.962 s |

Across all six two-request batches through EOS, the engines produced the same
1,194 tokens. Transformers took 46.75 s and nanosgl took 46.94 s in one timed
run. See the [per-input timings and exactness checks](docs/parity/qwen3.8-27b/batches.md).
A prompt can produce different tokens alone and in a group even in Transformers.
The tests compare the engines using the same batch shape and order.

**These timings cover offline batches.** By default, HTTP runs eager attention on one
request at a time and only reserves scratch space for one KV history. Offline
requests also fall back to continuous scheduling if the prompts need different
output budgets near the context limit. Set `LOG_LEVEL=DEBUG` to see when
clipping prevents a group from forming.

Time the default engines without score collection. Then check every score on
the same chat through EOS. Each engine generates its own replies.

```bash
python benchmark/offline/bench_qwen.py
python tests/run_parity.py --examples kv-cache --batch-sizes 1 8 32
python tests/run_parity.py --examples france kv-cache --mixed
```

To run all six inputs in pairs, use both temperatures in one command.
The runner prints a live `.parity/batches/<UTC timestamp>/report.html` path.
Allow about 110 GiB of temporary disk for greedy scores. The separate speed
benchmark keeps score collection outside the timing measurements.

```bash
examples="france kv-cache alice mallard border-collie candy"
python tests/run_parity.py --examples $examples --batch-sizes 2 --temperatures 0 1
python benchmark/offline/bench_qwen.py --examples $examples --batch-sizes 2 --max-new-tokens 8192 --repeats 1
```

See [how batches work](docs/learning-guide.md#why-can-a-neighbor-change-my-answer),
[the batch test](tests/README.md#batch-parity) and
[how to read the timings](benchmark/README.md#qwen38-27b-vs-transformers).

### Check experimental paged decode

`--serving` tests FlashInfer decode on the same six
inputs. It writes a separate timestamped report and uses the same exact verdict. The [greedy comparison](docs/parity/qwen3.8-27b/serving-greedy.json) **fails**. All five
fixed answers agreed but only three of six replies matched token for token.
Each request runs alone. Use the smoke test for concurrent requests.

```bash
python tests/run_parity.py --models Qwen/Qwen3.8-27B --libraries transformers nanosgl --serving
```

## Qwen3-MoE for prefix reuse

Use `Qwen/Qwen3-30B-A3B` to study a shared radix cache and routed experts
without recurrent state. Its [smoke test](tests/README.md#scheduler-smoke-tests)
checks repeated prompts, cache reuse and graph padding within nanosgl.
Numerical parity with other engines remains unverified for this checkpoint.

## Follow a single request

Start with one Qwen3.8 request and no overlap. Then set `overlap=True`
and compare the output IDs. To study radix prefix reuse, repeat the example
with `Qwen/Qwen3-30B-A3B` and `cache_type="radix"`. Send the same prompt
twice inside the `with` block to observe a cache hit.

```python
from nanosgl.core import SamplingParams
from nanosgl.llm import LLM

with LLM(
    "Qwen/Qwen3.8-27B",
    num_page_override=8192,  # Four requests of up to 2,048 tokens each.
    max_seq_len_override=2048,
    max_running_req=4,
    cuda_graph_bs=[],  # Run each decode step eagerly.
    overlap=False,
    cache_type="naive",
) as llm:
    question = [{"role": "user", "content": "What is 2+2?"}]
    prompt_ids = llm.encoder.encode(question, enable_thinking=False)
    result = llm.generate([prompt_ids], SamplingParams(temperature=0, max_tokens=32))
    print(result[0]["token_ids"], result[0]["text"])
```

String inputs to `LLM.generate` are raw prompts. Supply chat-template IDs, as
above, when matching the shell or HTTP behavior.

Read [model.py](python/nanosgl/model.py) first if you want to begin with the
familiar transformer. To trace execution, follow
[llm.py](python/nanosgl/llm.py) → [scheduler.py](python/nanosgl/scheduler.py) →
[engine.py](python/nanosgl/engine.py) → the model. The
[walkthrough guide](docs/learning-guide.md) explains the state and memory
invariants.

## Serve chat over HTTP

```bash
python -m nanosgl --model Qwen/Qwen3.8-27B --max-running-requests 8
```

Leave the server running. Send a request from a second terminal.

```bash
curl http://127.0.0.1:1919/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
      "model": "Qwen/Qwen3.8-27B",
      "messages": [{"role":"user","content":"What is 2+2?"}],
      "chat_template_kwargs": {"enable_thinking":false},
      "temperature": 0,
      "max_tokens": 64
    }'
```

Add `"stream":true` for SSE output. `/v1/models` lists the loaded model. This is a
small chat-completions API. It supports chat messages, temperature, top-k, top-p,
output budgets, and cancellation. Send `"prompt"` instead of `"messages"` to skip
the chat template. `max_tokens` defaults to 1024, since admission reserves KV for
the whole budget. Unsupported settings such as tools, stop strings, multiple
completions, and nonzero penalties are rejected. Usage token counts are currently
omitted.

For visual chat, send the same server inline data URLs in user turns. HTTP
accepts `image_url` and `video_url` blocks and rejects local paths and remote
URLs. HTTP bodies including base64 and JSON may total up to 384 MiB.
For large attachments start with `--shm-size=2g` in a container.
The server reserves one eighth of `/dev/shm` for other work. HTTP 413 means
the body is too large or the prompt exceeds the usable mount even when
empty. Reduce the input or increase the mount for shared memory errors. HTTP 503 means space is temporarily busy. Retry after
`Retry-After`. Text bypasses this check.

The same [video budgets](#qwen38-27b-with-text-images-and-video) apply to HTTP. Encoded images follow the checkpoint loader's file
orientation. Offline PIL images honor EXIF orientation.

```python
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

photo = Path("docs/parity/inputs/media/candy.JPG")
data = base64.b64encode(photo.read_bytes()).decode("ascii")
parts = [
    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
    {"type": "text", "text": "What animal is drawn on the teal candy?"},
]
body = {
    "model": "Qwen/Qwen3.8-27B",
    "chat_template_kwargs": {"enable_thinking": False},
    "max_tokens": 128,
    "messages": [{"role": "user", "content": parts}],
}
request = Request(
    "http://127.0.0.1:1919/v1/chat/completions",
    json.dumps(body).encode(),
    {"Content-Type": "application/json"},
)
with urlopen(request) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
```

For an MP4, use `video_url` for both the block type and payload key, and
`data:video/mp4;base64,` as the URL prefix.

The server is two kinds of process. The frontend serves HTTP, applies the chat
template, and turns tokens back into text. Each GPU rank runs a scheduler in its
own process. A queue carries requests to the schedulers, and a pipe brings their
tokens back. If a scheduler dies, the server exits with a nonzero code.

## Check correctness

Run the unit suite first, then check chunked prefill, cancellation and request
reuse with the real scheduler. Point `NANOSGL_QWEN_PATH` at a local snapshot
to enable processor and chat-template checks. Review the skip reasons.
The GPU smoke test in reference mode also checks each prompt alone and batched.
The Qwen3-MoE smoke test compares cold and cached requests within nanosgl.

```bash
export NANOSGL_QWEN_PATH="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
python -m pytest -q -rs
python tests/smoke.py --model Qwen/Qwen3.8-27B
python tests/smoke.py --model Qwen/Qwen3-30B-A3B
python tests/smoke.py --model Qwen/Qwen3.8-27B --attn sdpa,fi
```

See [tests/README.md](tests/README.md) for CPU-only checks, comparing CUDA
graphs with eager execution, and rerunning the [parity suite](#qwen38-27b-parity).

## Scope and switches

Run `python -m nanosgl --help` for the CLI. Useful switches are `--attn`,
`--page-size`, `--cache naive`, `--disable-overlap`, `--cuda-graph-max-bs 0`,
`--max-prefill-length`, `--tp`, and `--pp`.

The CLI serves the two Qwen architectures.
Use **Qwen3.8-27B** to study dense feed-forward layers, recurrent state
and visual inputs. Use **Qwen3-30B-A3B** for text with routed experts,
radix prefix reuse and CUDA graphs. See the
[architecture table](docs/learning-guide.md#start-with-the-transformer).
Inkling uses a separate offline path for sliding attention. Native quantized
execution and speculative decoding remain unsupported.

For Qwen, `--tp N` distributes each layer's weights across N ranks.
`--pp N` splits the decoder into N stages. Choose one form of parallelism
at a time. With fewer GPUs than ranks, ranks share a GPU and NCCL runs over
loopback TCP. This slow path lets you study both modes on one GPU. CPU tests check two and four Gloo ranks, including
KV-head replication. Multi-GPU behavior remains unverified.

The setup above includes the OpenAI client and Parquet reader. See
[benchmark/README.md](benchmark/README.md) for workloads and timing definitions.

See [follow-up work](TODO.md) for open parity questions, multi-GPU testing
and teaching ideas.

The [MIT license](LICENSE) covers the code. See the [example credits](docs/parity/inputs/README.md#sources) for the text, photos and video, including the noncommercial Candy photo.
