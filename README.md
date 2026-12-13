# nanosgl

A small LLM inference engine for learning how serving works, from a chat message
to GPU execution and back. This educational revamp builds on
[sgl-project/mini-sglang](https://github.com/sgl-project/mini-sglang), with the
readability goals of [nanoGPT](https://github.com/karpathy/nanoGPT) and
[nanochat](https://github.com/karpathy/nanochat).

New to the code? [Follow a photo through Qwen3.8-27B](#inside-qwen38-27b)
before reading the Python. The [parity results](#qwen38-27b-parity) compare
nanosgl with Hugging Face Transformers and SGLang on six conversations and
include commands to reproduce the measurements. For a looped mixture of
experts, try [Inkling-2-Mini](#inkling-2-mini).

The package is Python with no native extensions of its own. The
transformer is an ordinary PyTorch `nn.Module`. One scheduler handles offline and online Qwen inference. The optimizations remain visible: continuous batching,
chunked prefill, paged KV storage, radix prefix reuse, CUDA graphs, CPU/GPU
overlap, tensor and pipeline parallelism, and routed experts.

[Source map](python/nanosgl/README.md) · [Walk through a request](docs/learning-guide.md)
· [Test commands](tests/README.md) · [Benchmark commands](benchmark/README.md)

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

This checkout is tested on **RTX PRO 6000 Blackwell (SM120)**. `--attn auto` selects
PyTorch SDPA for Qwen3.8 and FlashInfer FA2 for Qwen3-MoE on this GPU.
Backend performance tuning remains in
[TODO.md](TODO.md). [constraints.txt](constraints.txt) records the tested direct
dependency versions; it is a reference environment, not a complete platform lock.

## Qwen3.8-27B with text, images and video

Start with [five tokens through the hybrid decoder](docs/learning-guide.md#follow-five-tokens-through-qwen38).
The [model overview](docs/qwen3.8-27b-plan.md) maps the checkpoint weights to
the decoder, vision tower and unused draft head.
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
/video docs/parity/inputs/media/PIA26811.mp4 Does the silhouette move up or down?
/exit
```

To compare an image and a clip in one turn, pass a batch of conversations to
`LLM.chat`. Each result has the same `text` and `token_ids` fields as `LLM.generate`.

```python
from nanosgl.core import SamplingParams
from nanosgl.llm import LLM

parts = [
    {"type": "image", "image": "docs/parity/inputs/media/mallard.jpg"},
    {"type": "video", "video": "docs/parity/inputs/media/PIA26811.mp4"},
    {"type": "text", "text": "What color is the duck's bill? Does the silhouette move up or down?"},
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
3,600 source frames per MP4 and 64 Mi pixels across decoded images and sampled
frames. The checkpoint processor chooses the resolution for each input.
nanosgl uses the installed Transformers image decoder. For JPEG files and
uploads, Transformers 5.19.0 reads pixels in file order and 5.27.1 applies
EXIF rotation. Both honor EXIF for PIL inputs. Each group of four patches
becomes a visual token.
nanosgl counts those tokens alongside timestamps, template tokens and text.
If the expanded prompt exceeds the context or estimated GPU capacity,
nanosgl rejects the request without silently resizing it.

Try the [actual prompts, photos and videos](docs/parity/inputs/), including
[a mallard](docs/parity/inputs/media/mallard.jpg) and
[a rover video](docs/parity/inputs/media/PIA26811.mp4). See
[how an image becomes six tokens](docs/learning-guide.md#how-an-image-becomes-six-tokens)
and [the parity measurements](docs/parity/README.md).

Qwen3.8 defaults to 32 request rows, a 2,048-token prefill budget and the naive
cache. The shell uses one row. Prefix reuse would need a matching snapshot of
every recurrent layer. The default uses eager PyTorch attention for both
phases. Try `--attn sdpa,fi --cuda-graph-max-bs 4` to experiment with paged
FA2 decode. That experimental path has changed long greedy continuations in earlier tests.

**Qwen3.8 chat defaults to thinking enabled with medium effort in nanosgl.**
The [published template](https://huggingface.co/Qwen/Qwen3.8-27B#instruct-or-non-thinking-mode)
uses `xhigh` when no effort is specified. Choose `low`, `medium` or `xhigh`
with `--reasoning-effort` in the shell or `reasoning_effort` in a chat request.
For a direct answer use `--enable-thinking false`, `llm.chat(..., enable_thinking=False)`
or `"chat_template_kwargs": {"enable_thinking": false}` over HTTP. Omit effort
when thinking is disabled. Raw prompts bypass the template.

Assistant history accepts `reasoning_content` and the template option
`preserve_thinking`. Replies include the model's generated reasoning markers.

## Inkling-2-Mini

[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
accepts text and images. Start with the [loop walkthrough](docs/learning-guide.md#inkling-visits-24-layers-48-times)
to see why reusing a layer’s weights still requires a fresh cache for each pass.

This first implementation runs offline on one GPU. `LLM.chat` and `LLM.generate`
process requests one at a time. Transformers expands the compressed weights for
BF16 inference. Allow about 50 GiB for weights and additional room for attention.
The eager attention matrices grow quadratically with prompt length. The long
financial report came close to filling a 96 GB RTX PRO 6000.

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
from nanosgl.llm import LLM, SamplingParams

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

[Run the checkpoint comparison](tests/README.md#inkling-checkpoint-comparison)
to check the exact prompt IDs, generated IDs and raw vocabulary logits at
every generation step through EOS. The test uses the same five text and photo
inputs as the Qwen suite. Inkling has no video input.

On one RTX PRO 6000, nanosgl matched stock Transformers 5.27.1 on all
ten greedy runs. Each cell counts **identical generated token IDs through
EOS**. At every step all 200,058 raw vocabulary logits matched exactly.

| Input | Default effort | `reasoning_effort="none"` |
|---|---:|---:|
| france | 58/58 | 40/40 |
| mallard | 57/57 | 53/53 |
| kv-cache | 182/182 | 109/109 |
| candy | 430/430 | 107/107 |
| financial-report | 153/153 | 109/109 |

The two columns are separate requests. Compare engines within a column.
The test checks prompt token IDs and generated scores. Interior prompt
logits, stochastic sampling and SGLang remain untested for Inkling.

## Qwen3.8-27B parity

**Inspect saved results without a GPU.** Open [report.html](docs/parity/report.html)
from a local checkout. To share one file with all 108 generations, 30 replays
and the media embedded, run the following from the repo root with Python 3.11+
and open `.parity/published/report.html`.

```bash
python tests/build_parity_report.py --from-published --output-dir .parity/published
```

The [six inputs](docs/parity/inputs/) cover two short text prompts, a financial
report, two photos and a video. Three include a system message. Each runs alone
with the same BF16 checkpoint, thinking enabled and `xhigh` effort.

| BF16 comparison | Target log-probabilities | Exact top-five predictions | Generated token IDs | Fixed answers correct |
|---|---|---|---|---|
| [nanosgl vs Transformers 5.19.0, greedy](docs/parity/qwen3.8-27b/greedy.md) | 33,991/33,991 exact | 33,991/33,991 | 6/6 replies identical | 5/5 each |
| [nanosgl vs Transformers 5.19.0, temperature 1](docs/parity/qwen3.8-27b/sampling.md) | 5,382/5,382 exact on replay | 5,382/5,382 on replay | 0/30 replies identical | 25/25 each |
| [nanosgl vs SGLang 1.0.0, greedy](docs/parity/README.md#sglang) | 183/10,354 exact on shared text targets | 34/10,354 | 2/6 replies identical | 5/5 each |
| [nanosgl vs SGLang 1.0.0, temperature 1](docs/parity/qwen3.8-27b/sglang-sampling-comparison.json) | No replay | No replay | 3/30 replies identical | 25/25 each |

Transformers and nanosgl matched through EOS on all 1,532 greedy IDs, including
reasoning. At temperature 1, all three engines sampled independently across
five seeds. They got all fixed answers right and used [different reasoning
lengths](docs/parity/qwen3.8-27b/reasoning.md), particularly on the video.
The KV explanation has no single correct wording. The sampled score comparison
uses a separate nanosgl pass over the Transformers tokens.

SGLang uses its own kernels and media processing. Its visual log-probabilities
are unverified. The largest text score difference was 17.814 nats inside
the financial report, even though all three engines generated the same
reply on that input.

### Run one input

Use the [root environment](#run-it) on a GPU with space for the 27B model.
The runner loads one library at a time and prints each answer and file path.
Start with the [candy photo](docs/parity/inputs/media/candy.JPG). The expected
answer is `Turtle`. These commands run greedy generation and one sampled draw.

```bash
python tests/parity.py example list
python tests/parity.py example candy --libraries transformers nanosgl sglang --output-dir .parity/candy-run
python tests/parity.py example candy --libraries transformers nanosgl sglang --output-dir .parity/candy-run --temperature 1 --seeds 42
```

Open `.parity/candy-run/candy/greedy.md` or `sampling.md`. The JSON files
include token scores and separate SGLang comparisons. For the default pair,
run `python tests/parity.py example candy --output-dir .parity/candy-run`.

### Reproduce the full table and HTML report

Install the `sglang` extra and FFmpeg shared libraries for the video.
Run both modes on all six inputs. The second command uses five seeds.
The last command verifies the saved comparisons and builds
`.parity/qwen38/report.html` using the cached tokenizer.

```bash
python tests/parity.py --libraries transformers nanosgl sglang
python tests/parity.py --libraries transformers nanosgl sglang --temperature 1
python tests/build_parity_report.py
```

After changing nanosgl, rerun it against the saved greedy references with
`python tests/parity.py --libraries nanosgl --reuse transformers sglang`.
Add `--temperature 1` for the saved samples. See [test commands](tests/README.md)
for resuming partial runs and [how to interpret parity](docs/parity/README.md)
for score definitions and known differences.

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
URLs. In a container, allow space for queued CPU tensors with `--shm-size=1g`.
The server reserves one eighth of `/dev/shm` for other work. If a visual prompt
would exceed the remaining space, the server returns HTTP 503 before streaming.
Retry after the interval in `Retry-After` or reduce the input. Text-only requests
bypass this check.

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
reuse with the real scheduler. The Qwen3.8 smoke test also compares each
request alone and in a batch on the default SDPA path. The Qwen3-MoE smoke
test compares cold and cached requests within nanosgl. Only Qwen3.8 has
the [cross-library comparison](#qwen38-27b-parity) above.

```bash
python -m pytest -q
python tests/smoke.py --model Qwen/Qwen3.8-27B
python tests/smoke.py --model Qwen/Qwen3-30B-A3B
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

`--tp N` splits each layer across N ranks; `--pp N` splits the decoder into N stages
of layers. They are alternatives, not a grid. With fewer GPUs than ranks, ranks
share a GPU and NCCL runs over loopback TCP: slow, but the real code path, so both
can be studied on one GPU. Only that single-GPU mode has been tested so far.

The setup above includes the OpenAI client and Parquet reader. See
[benchmark/README.md](benchmark/README.md) for workloads and timing definitions.

See [follow-up work](TODO.md) for open parity questions, multi-GPU testing
and teaching ideas.

nanosgl is released under the [MIT license](LICENSE).
