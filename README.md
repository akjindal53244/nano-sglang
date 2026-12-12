# Nano-SGLang

A small LLM inference engine for learning how serving works, from a chat message
to GPU execution and back. This educational revamp builds on
[sgl-project/mini-sglang](https://github.com/sgl-project/mini-sglang), with the
readability goals of [nanoGPT](https://github.com/karpathy/nanoGPT) and
[nanochat](https://github.com/karpathy/nanochat).

See [Qwen3.8-27B parity](#qwen38-27b-parity) for comparisons with Hugging Face
and SGLang, including the 2,048-token prefill fix and commands to reproduce the results.

The package is **15 Python files with no native extensions of its own**. The
transformer is an ordinary PyTorch `nn.Module`. One scheduler handles both offline
and online inference. The optimizations remain visible: continuous batching,
chunked prefill, paged KV storage, radix prefix reuse, CUDA graphs, CPU/GPU
overlap, tensor and pipeline parallelism, and routed experts.

| File | What it owns |
|---|---|
| [llm.py](python/nanosgl/llm.py) | Offline API: submit prompts, step the scheduler, collect tokens |
| [scheduler.py](python/nanosgl/scheduler.py) | Which requests run next: admission, prefill and decode batches, overlap |
| [engine.py](python/nanosgl/engine.py) | One GPU: weights, KV sizing, CUDA graphs, the forward pass, sampling |
| [model.py](python/nanosgl/model.py) | The transformer, RoPE, tensor-parallel layers, checkpoint loading |
| [gdn.py](python/nanosgl/gdn.py) | How a recurrent matrix and convolution history summarize the prefix |
| [attention.py](python/nanosgl/attention.py) | Attention kernels over paged KV |
| [kvcache.py](python/nanosgl/kvcache.py) | KV storage, page allocation, the radix prefix cache |
| [moe.py](python/nanosgl/moe.py) | Routed experts (Qwen3-MoE) |
| [media.py](python/nanosgl/media.py) | Chat templates, image patches, video frames and visual positions |
| [server.py](python/nanosgl/server.py) | HTTP and shell, streaming text, one scheduler process per rank |
| [core.py](python/nanosgl/core.py), [config.py](python/nanosgl/config.py), [distributed.py](python/nanosgl/distributed.py), [utils.py](python/nanosgl/utils.py) | Request and batch state, settings, ranks, helpers |

## Run it

The reference environment is **Linux, Python 3.12, PyTorch 2.9.1 with CUDA 12.8**.
You need an NVIDIA GPU, a compatible driver, the CUDA toolkit (`nvcc`), a C++
compiler, and Python's headers (`python3.12-dev` if you use the system Python):
FlashInfer and Triton compile kernels on first use, and the first launch can take
about a minute.

```bash
git clone https://github.com/akjindal53244/nano-sglang
cd nano-sglang
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[dev,benchmark]' -c constraints.txt --torch-backend cu128
uv pip check
python -m nanosgl --model Qwen/Qwen3-0.6B --shell
```

Use the same root `.venv` for inference, tests, parity runs and benchmarks.
In an existing checkout, activate it and repeat the install and check commands
when dependencies change. The `.parity/` directory holds local checkpoints and reports.

Try `What is 2+2? /no_think`. Qwen3 otherwise may produce a long thinking trace.
`/reset` clears the conversation; `/exit` closes the workers.

This checkout is tested on **RTX PRO 6000 Blackwell (SM120)**. `--attn auto` selects
FlashInfer for both phases of the original decoders. The hybrid Qwen path below
defaults to PyTorch SDPA. Backend performance tuning remains in
[TODO.md](TODO.md). [constraints.txt](constraints.txt) records the tested direct
dependency versions; it is a reference environment, not a complete platform lock.

## Qwen3.8-27B with text, images and video

Start with [five tokens through the hybrid decoder](docs/learning-guide.md#follow-five-tokens-through-qwen38).
The example below uses one GPU and an 8,192-token KV pool. The first launch
downloads the full checkpoint. Nano loads about 50.1 GiB of BF16 text weights
and 0.86 GiB of vision weights, including for text chats.

```bash
python -m nanosgl --model Qwen/Qwen3.8-27B --shell --no-thinking \
    --num-pages 8192 --max-seq-len-override 8192 --disable-overlap --cuda-graph-max-bs 0
```

Omit `--num-pages` for automatic sizing. Startup then profiles a full
8,192-patch vision pass and allows up to 20 MiB of merged features per active
request. With a fixed page count you choose how much memory to leave free.

Type a question or attach a local file in the shell. Each turn includes the
conversation so far. Use `/reset` to drop the previous attachments.

```text
/image photo.png What is on the left?
What color is it?
/reset
/video clip.mp4 What changes between the first and last frames?
/exit
```

To compare an image and a clip in one turn, pass a batch of conversations to
`LLM.chat`. Each result has the same `text` and `token_ids` fields as `LLM.generate`.

```python
from nanosgl.core import SamplingParams
from nanosgl.llm import LLM

parts = [
    {"type": "image", "image": "photo.png"},
    {"type": "video", "video": "clip.mp4"},
    {"type": "text", "text": "When does this object first appear in the video?"},
]
chat = [{"role": "user", "content": parts}]
with LLM("Qwen/Qwen3.8-27B", num_page_override=8192, max_seq_len_override=8192) as llm:
    replies = llm.chat([chat], SamplingParams(max_tokens=128), enable_thinking=False)
    print(replies[0]["text"])
```

Offline code can also pass PIL images or a list of 2–768 sampled PIL frames
at 24 fps. The processor receives RGB frames. For files, use PNG, JPEG, WebP
or a short MP4 with fixed dimensions, a frame count and a frame rate.
Each request can include up to eight items, 32 MiB per file,
3,600 source frames per MP4 and 64 Mi pixels across decoded images and sampled
frames. The checkpoint processor shares an 8,192-patch budget across attachments.
After spatial merging, up to 2,048 visual tokens count toward the context limit,
plus timestamps, template tokens and text.

Try the [actual prompts, photos and videos](docs/parity/inputs/), including
[a mallard](docs/parity/inputs/media/mallard.jpg) and
[a rover video](docs/parity/inputs/media/PIA26811.mp4). See
[how an image becomes six tokens](docs/learning-guide.md#how-an-image-becomes-six-tokens)
and [the visual parity results](docs/parity/README.md#image-and-video-replays).

Qwen3.8 defaults to 32 request rows, a 2,048-token prefill budget and the naive
cache. The shell uses one row. Prefix reuse would need a matching snapshot of
every recurrent layer. The default uses eager PyTorch attention for both
phases. Try `--attn sdpa,fi --cuda-graph-max-bs 4` to experiment with paged
FA2 decode. **That variant changed both long greedy continuations.**

Chat follows the checkpoint's thinking default. Use `--no-thinking` in the shell
or `"enable_thinking": false` in an HTTP chat. With thinking enabled, choose
`reasoning_effort` from `low`, `medium` or `xhigh`. Assistant history accepts
`reasoning_content` and the template option `preserve_thinking`. Responses keep
the model's generated text, including any reasoning markers. These options
apply to chats. Raw prompts bypass the template.

## Qwen3.8-27B parity

The [nine text prompts and seven visual chats](docs/parity/inputs/) run on one
RTX PRO 6000 Blackwell. Each comparison uses the same [checkpoint](docs/qwen3.8-27b-plan.md#pinned-checkpoint-audit).
Transformers and SGLang choose their own engine settings. The default BF16
regression requires exact agreement with Transformers on the measured values.

### Default BF16 text

Transformers 5.19.0 reads each prompt in one pass. Nano uses eager SDPA,
overlap and a 2,048-token prefill budget. We first score the same token
histories one request at a time. Then we generate freely with EOS enabled,
comparing Nano's single and batched outputs to Transformers' single-request
outputs. A match requires every output token ID, including reasoning tokens.

<!-- qwen:start -->
| BF16 Nano vs Transformers | Standard | 4K | 8K | All |
|---|---:|---:|---:|---:|
| Prompt count | 7 | 1 | 1 | 9 |
| Targets scored, prefill / decode | 3,008 / 217 | 4,096 / 512 | 8,192 / 512 | 15,296 / 1,241 |
| Median absolute log-prob error | 0 | 0 | 0 | 0 |
| Max prefill log-prob error | 0 | 0 | 0 | 0 |
| Max decode log-prob error | 0 | 0 | 0 | 0 |
| Top-1 token agreement | 739/739 | 288/288 | 288/288 | 1,315/1,315 |
| Exact top-5 IDs and log-probs | 739/739 | 288/288 | 288/288 | 1,315/1,315 |
| Shared top-5 log-prob error, mean / max | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| KL lower bound, mean / max | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Exact greedy token IDs, single | 7/7 | 1/1 | 1/1 | 9/9 |
| Output length agreement, single | 7/7 | 1/1 | 1/1 | 9/9 |
| Stop reason agreement, single | 7/7 | 1/1 | 1/1 | 9/9 |
| Exact greedy token IDs, batched | 7/7 | 1/1 | 1/1 | 9/9 |
| Output length agreement, batched | 7/7 | 1/1 | 1/1 | 9/9 |
| Stop reason agreement, batched | 7/7 | 1/1 | 1/1 | 9/9 |
<!-- qwen:end -->

Errors are absolute differences in nats measured **before rounding**.
The top-five and KL rows cover the last 288 scored positions per sequence
or the entire sequence if shorter. Stop reason distinguishes EOS from
the output token limit. The [batch experiment](docs/parity/README.md#batch-composition)
explains why the reference path keeps matrix and RMSNorm reductions
independent of neighboring requests and what that costs.

```bash
# Rebuild the table from the saved measurements on CPU.
python tests/parity.py summary --defaults
# Rerun both engines on GPU with the pinned checkpoint.
python tests/defaults.py --out /tmp/defaults.json
# Isolate the batch difference and measure the cost of the fix.
python tests/batch.py
```

### Stock SGLang 0.5.23

SGLang generates its own continuation. Compare log-probabilities only
while the entire history and target ID match. The two gap columns show
maximum absolute differences in nats. The greedy columns compare fixed
lengths of 32 or 513 tokens. A separate EOS-enabled call checks stop
reason and output length.

<!-- stock:start -->
| Stock SGLang | Shared cached steps | vs HF prefill / cached | vs Nano prefill / cached | Greedy vs HF | Greedy vs Nano | Stops vs HF |
|---|---:|---:|---:|---:|---:|---:|
| Standard | 201/217 | 4.755256 / 0.079070 | 4.755256 / 0.079070 | 6/7 | 6/7 | 7/7 |
| 4K | 511/512 | 5.018294 / 0.135709 | 5.018294 / 0.135709 | 1/1 | 1/1 | 1/1 |
| 8K | 512/512 | 5.182316 / 0.720361 | 5.182316 / 0.720361 | 1/1 | 1/1 | 1/1 |
<!-- stock:end -->

SGLang differs from both engines on prefill and decode. The largest 8K
decode difference occurs at step 425. See the [independent run](docs/parity/README.md#independent-sglang-decode-check)
for the GPU command and the separate forced-token investigation.

```bash
python tests/parity.py summary
```

### Images, video and other execution modes

The [seven visual chats](docs/parity/README.md#image-and-video-replays)
matched whole-prompt Transformers on processor inputs, all 3,602 target
log-probabilities at six decimals and all greedy replies, alone and batched.
The [full comparisons](docs/parity/README.md#replay-results)
show where 17-token visual chunks and experimental FlashInfer decode
differ from whole-prompt Transformers. The [FP32 decoder check](docs/parity/README.md#checking-the-decoder-in-fp32)
is a separate precision experiment. Visual and FP32 SGLang runs are untested.

```bash
python -m pytest -q tests/test_multimodal_parity.py -k published_visual_replays
python tests/precision.py --out /tmp/fp32.json
```

## Follow a single request

Start without graphs, overlap, or prefix reuse. Then enable each optimization
and compare the output IDs. The same scheduler executes both versions.

```python
from nanosgl.core import SamplingParams
from nanosgl.llm import LLM

with LLM(
    "Qwen/Qwen3-0.6B",
    num_page_override=16384,  # A small, fixed KV pool for this example.
    max_seq_len_override=2048,
    max_running_req=4,
    cuda_graph_bs=[],  # No CUDA graphs: faster startup for one prompt.
    overlap=False,
    cache_type="naive",
) as llm:
    ids = llm.tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is 2+2?"}],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    result = llm.generate([ids], SamplingParams(temperature=0, max_tokens=32))
    print(result[0]["text"])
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
python -m nanosgl --model Qwen/Qwen3-0.6B \
    --max-running-requests 8 --cuda-graph-max-bs 8
```

```bash
curl http://127.0.0.1:1919/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"Qwen/Qwen3-0.6B", "messages":[{"role":"user","content":"What is 2+2? /no_think"}], "temperature":0, "max_tokens":64}'
```

Add `"stream":true` for SSE output. `/v1/models` lists the loaded model. This is a
small chat-completions API. It supports chat messages, temperature, top-k, top-p,
output budgets, and cancellation. Send `"prompt"` instead of `"messages"` to skip
the chat template. `max_tokens` defaults to 1024, since admission reserves KV for
the whole budget. Unsupported settings such as tools, stop strings, multiple
completions, and nonzero penalties are rejected. Usage token counts are currently
omitted.

For visual chat, start the Qwen3.8 command above without `--shell` or
`--no-thinking`. Send `messages` with inline data URLs in user turns. HTTP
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

data = base64.b64encode(Path("photo.png").read_bytes()).decode("ascii")
parts = [
    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
    {"type": "text", "text": "Describe this picture in one sentence."},
]
body = {
    "model": "Qwen/Qwen3.8-27B",
    "enable_thinking": False,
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

```bash
python -m pytest -q
python tests/smoke.py --report /tmp/nanosgl-reference.json
python tests/smoke.py --serial --no-graph --page-size 16 \
    --compare /tmp/nanosgl-reference.json
```

The GPU smoke workload repeats prompts, forces chunked prefill, pads decode batches,
checks that a cache hit preserves the logit distribution, and checks KV accounting.
Its last line gives the cached logits' mean shift, largest shift, and cosine against
the cold run.
Reports include checkpoint and software revisions, source hashes, input IDs, and
output IDs. Use a local Hub snapshot path with `--model` to freeze the checkpoint.
CPU tests need no model download.

On this SM120 setup, the hybrid backend can also be checked with:

```bash
python tests/smoke.py --attn fi,trtllm --compare /tmp/nanosgl-reference.json
```

## Parity with SGLang for earlier models

[tests/parity.py](tests/parity.py) measures how closely this engine reproduces
[SGLang](https://github.com/sgl-project/sglang) on the same checkpoint, dtype, and
token IDs. SGLang generates 32 greedy tokens for each prompt. Nano-SGLang is then
forced through those same tokens, so a rounding difference that changes one argmax
cannot shorten the comparison. All numbers are in nats.

<!-- parity:start -->
| Model | Prompt IDs equal | Log-prob error: median / max / decode max | Same top token | Top-5 log-prob difference: mean / max | KL: mean / max | Greedy identical | Stops agree | Result |
|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-0.6B | 7/7 | 0.022 / 0.447 / 0.086 | 98.8% (largest flip 0.125) | 0.037 / 0.549 | 4.5e-04 / 1.5e-02 | 6/7 | 7/7 (4 at a stop token) | PASS: 4 of 4 runs, 1 of 1 faults caught |
| unsloth/Qwen2.5-0.5B | 3/3 | 0.017 / 0.340 / 0.125 | 98.9% (largest flip 0.250) | 0.039 / 0.372 | 4.4e-04 / 5.2e-03 | 2/3 | 3/3 (1 at a stop token) | PASS: 1 of 1 runs |
| NousResearch/Llama-3.2-1B | 3/3 | 0.021 / 0.303 / 0.098 | 96.0% (largest flip 0.250) | 0.029 / 0.290 | 2.8e-04 / 3.6e-03 | 2/3 | 3/3 (1 at a stop token) | PASS: 1 of 1 runs |
| Qwen/Qwen3-30B-A3B | 7/7 | 0.039 / 3.207 / 0.192 | 99.5% (largest flip 0.375) | 0.059 / 3.207 | 1.3e-03 / 1.0e-01 | 7/7 | 7/7 (2 at a stop token) | PASS: 3 of 3 runs, 1 of 1 faults caught |

Measured against SGLang 0.5.23, bfloat16, NVIDIA RTX PRO 6000 Blackwell Workstation Edition.
<!-- parity:end -->

| Column | Meaning |
|---|---|
| Prompt IDs equal | Prompts that both engines' tokenizers and chat templates turn into the same IDs |
| Log-prob error | The difference in the forced token's log-probability, at every position. The median skips positions where both engines are more than 95% sure. Decode max covers only the tokens that decode steps produce |
| Same top token | Positions where both engines rank the same token first. Where they differ, the flip is how far the engines disagree about those two tokens. bf16 rounding moves a logit near 30 by 0.125, so flips between near-ties are that small. The reports keep top fives for the last 288 positions of each sequence, so this column and the next two cover those |
| Top-5 log-prob difference | The same difference, over every token that both engines list in their top five and that either finds at least 1% as likely as its top token |
| KL | KL(SGLang ‖ Nano-SGLang) at each of those positions, from below. Tokens that both top fives list count one by one. The tokens that only SGLang lists are one bucket, and all the others are another. How much Nano-SGLang gives the first bucket is unknown, but each token outside its top five has at most its fifth probability. The same is done for the tokens that only Nano-SGLang lists, and the larger result counts. The full value cannot be smaller, beyond the reports' rounding |
| Greedy identical | Prompts whose 32 freely generated tokens are the same. bf16 rounding can flip a near-tie, so this is reported and not required |
| Stops agree | Given SGLang's free run, Nano-SGLang stops at no earlier token, and treats the last token as SGLang did: as a stop token, or as an ordinary one |

A run passes when its prompt IDs and stops agree and its log-prob error, largest
flip, and KL stay within limits. `Result` counts every recorded run of a model: the
default configuration in this table and, where listed, TP=2, PP=2, and chunked
prefill with CUDA graphs and overlap. A fault is a deliberately broken run, which
the limits must reject. [docs/parity](docs/parity/README.md) has every run and the
limits. To measure again, or to add a model (one entry in `MODELS`):

```bash
python tests/parity.py run              # Rewrites reports and tables for the earlier models.
python tests/parity.py run qwen3-0.6b   # One model.
```

The earlier SGLang cases reuse the committed reference reports. SGLang 0.5.23
requires PyTorch 2.14.1, while Nano uses 2.9.1. To refresh a reference, see
the SGLang container command in `python tests/parity.py --help`. The test
suite checks the reports and the tables derived from them.

## Scope and switches

Run `python -m nanosgl --help` for the CLI. Useful switches are `--attn`,
`--page-size`, `--cache naive`, `--disable-overlap`, `--cuda-graph-max-bs 0`,
`--max-prefill-length`, `--tp`, and `--pp`.

The implemented decoder families are Llama, Qwen2/2.5, Qwen3, Qwen3-MoE,
the Qwen3.5 architecture used by Qwen3.8-27B, and Mistral text decoders.
See `model.py` for the architecture table. Visual inputs require the Qwen3.5
conditional architecture. Active short sliding windows, quantization and
speculative decoding remain unsupported.

`--tp N` splits each layer across N ranks; `--pp N` splits the decoder into N stages
of layers. They are alternatives, not a grid. With fewer GPUs than ranks, ranks
share a GPU and NCCL runs over loopback TCP: slow, but the real code path, so both
can be studied on one GPU. Only that single-GPU mode has been tested so far.

The setup above includes the OpenAI client and Parquet reader. See
[benchmark/README.md](benchmark/README.md) for workloads and timing definitions.

## Todo

1. **Model support.** Expand Qwen3.8-27B visual tests to longer videos and
   study Inkling-2-mini (MoE, multimodal, looped architecture).
2. **A conceptual walkthrough of the code.** Short chapters in the style of a blog
   post. Each one teaches a concept, checks it with calculations, and connects it to
   the code in this repository. Each ends with a few questions and answers, and a few
   tips and facts worth remembering.
3. **Talk to it.** Host the code and the chapters, with a chatbot on top, similar to
   the one in the verl repository. Ask it anything: it can refer to the code and the
   chapters, and search and fetch from the web.
4. **Coding assignments.** One or two exercises on this codebase, such as fixing a
   bug or extending the engine with a new feature.
5. **Multi-GPU support.** `--tp` and `--pp` are tested only with every rank on one
   GPU. Run and validate both across several GPUs.

[TODO.md](TODO.md) has engineering notes for Qwen3.8-27B, for item 5, and for
attention backend tuning.

Nano-SGLang is released under the [MIT license](LICENSE).
