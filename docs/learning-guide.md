# Walk through an inference engine

Begin with a single greedy request, then add batching, caching, and asynchronous
execution. This guide describes this checkout; original commits use older names.
The [README](../README.md) contains installation and runnable examples.

## Reading order

All 15 Python files live in `python/nanosgl/`. There are no
model registries, custom module frameworks, global batch contexts, message
classes, or scheduler manager hierarchies. Each file owns one mechanism or a small
group used together.

| Read | File | What it owns |
|---|---|---|
| 1 | [model.py](../python/nanosgl/model.py) | Decoder forward, RoPE, fused norms, TP layers, architecture differences, checkpoint loading |
| 2 | [core.py](../python/nanosgl/core.py) | Request state, batches, sampling settings, step outputs |
| 3 | [llm.py](../python/nanosgl/llm.py) | Offline loop: submit prompts, step the scheduler, collect tokens |
| 4 | [scheduler.py](../python/nanosgl/scheduler.py) | Admission, prefill/decode selection, overlap, completion |
| 5 | [engine.py](../python/nanosgl/engine.py) | GPU setup, weights, KV sizing, decode graphs, model execution, sampling, D2H copy |
| 6 | [kvcache.py](../python/nanosgl/kvcache.py) | KV tensors and their Triton store, physical pages, radix prefixes, locks, eviction |
| 7 | [attention.py](../python/nanosgl/attention.py) | Kernel calls and phase-specific attention metadata |
| 8 | [distributed.py](../python/nanosgl/distributed.py) | Rank information, GPU collectives, pipeline stages |
| 9 | [server.py](../python/nanosgl/server.py) | HTTP and shell, incremental text decoding, one scheduler process per rank |
| 10 | [moe.py](../python/nanosgl/moe.py) | Routing, expert weights, the Triton grouped expert matmul, and the weighted sum |
| 11 | [config.py](../python/nanosgl/config.py) | One runtime Config, normalized ModelConfig, CLI |
| 12 | [utils.py](../python/nanosgl/utils.py) | Shape arithmetic, Hub loading, logging |
| 13 | [gdn.py](../python/nanosgl/gdn.py) | Gated DeltaNet, recurrent matrices, convolution history and slot ownership |
| 14 | [media.py](../python/nanosgl/media.py) | Text and visual chats, frame sampling, placeholder expansion and position IDs |
| 15 | [__main__.py](../python/nanosgl/__main__.py) | CLI entry point |

There is no native code. GPU collectives are `torch.distributed` calls on NCCL,
embedding lookup is `F.embedding`, prefix comparison is numpy, and the KV write
is a nine-line Triton kernel. Each matched the custom CUDA code it replaced, bit
for bit. Inside decode graphs the Triton store takes about 1 µs per layer here,
versus about 4 µs for PyTorch indexing.

## Start with the transformer

`DecoderForCausalLM` is a normal `torch.nn.Module`: an embedding, a `ModuleList`
of pre-norm decoder blocks, a final RMSNorm, and an LM head. `create_model` selects
architecture options, sets eval mode, and disables gradients. Parameters are
allocated on the GPU, then overwritten from the checkpoint. One FP32 RoPE table
is shared by the full-attention layers.

For T newly processed tokens and H hidden features, the baseline decoder runs
the following steps.

```
input_ids [T] -> embedding [T,H]
  -> residual RMSNorm -> QKV projection -> optional Q/K norm -> RoPE
  -> write K/V -> causal attention -> output projection
  -> residual RMSNorm -> gate/up -> silu(gate) * up -> down
  -> repeat layers -> residual RMSNorm -> selected states -> vocabulary logits
```

For prefill, T is the sum of uncached prompt/chunk lengths. Only the final state
of each request needs the LM head. Decode consumes one token per request, so
T is the batch size, including padding when a graph is used.

`ResidualRMSNorm` carries two tensors: the new branch and the accumulated
residual. The fused kernel updates both in place. Read that contract before
rewriting the block as separate additions and normalizations.

| Architecture entry | Difference from the shared dense decoder |
|---|---|
| `LlamaForCausalLM` | Baseline: bias-free QKV, gated feed-forward |
| `Qwen2ForCausalLM` | QKV biases |
| `Qwen3ForCausalLM` | Per-head Q/K RMSNorm before RoPE |
| `Qwen3_5ForConditionalGeneration` | Qwen3.8 image and video encoder, GDN and gated partial-rotary attention |
| `Qwen3MoeForCausalLM` | Q/K norm plus routed experts |
| `MistralForCausalLM` | Dense text decoder |
| `Mistral3ForConditionalGeneration` | Text decoder under a multimodal checkpoint wrapper |

This table describes implemented paths, not blanket support for every model
using those family names. Sliding windows, alternative norms/activations, other vision towers,
and new recurrent blocks need explicit implementation and validation. A config
whose sliding window is shorter than its context is rejected: both attention
kernels would silently attend to the whole prefix.

Checkpoint keys follow ordinary module attribute names. Qwen3.8 uses
`q_proj`, `k_proj` and `v_proj` directly. The other decoders pack them into
`qkv_proj` to compute all three with one matrix multiplication. Each parameter's
`weight_loader` copies its own part of a checkpoint tensor into place. Q, K and V
are each sharded **before** packing. Splitting the packed tensor into equal
pieces would give ranks the wrong heads. A tied head shares the embedding
parameter, loaded once. The loader checks each projection's shape before taking
the rank's slice, rejects repeated slices, then checks that every parameter was
filled. The total element count alone can miss an error. If gate and up need
eight rows each, nine gate rows and seven up rows would still add up to sixteen.
The ninth gate row would overlap the first up row and leave the last row unwritten.

## Follow five tokens through Qwen3.8

Start with a puzzle. Two clients send the same prompt. Can the second request
skip the prompt if we saved every key and value from the first one?

Look at `DecoderModel` in [model.py](../python/nanosgl/model.py). The checkpoint
calls its decoder `qwen3_5_text`. In the 27B model each group of four blocks has
three Gated DeltaNet (GDN) layers followed by one full-attention layer. All four
have a dense feed-forward network. They differ in **what they remember**.

| Global block | Operation | Address on one GPU | What grows with the prompt? |
|---|---|---|---|
| 0, 1, 2 | GDN | Recurrent layers 0, 1, 2 | Neither the matrix nor the three-token history grows |
| 3 | Full attention | KV layer 0 | One key and value per token per KV head |
| 4 | GDN | Recurrent layer 3 | The same fixed amount of storage per request |
| 63 | Full attention | KV layer 15 | One more set of KV pages |

A pipeline stage restarts each storage counter at zero. Try the four-layer
fixture with two stages. The first stage owns blocks 0 and 1 and needs no KV
storage. See [the stage test](../tests/test_qwen_model.py).

### What does the matrix store?

Read `delta_rule` in [gdn.py](../python/nanosgl/gdn.py) from the CPU loop up.
Think of one value head. Its matrix has a row per key coordinate and a column
per value coordinate. Shrink the previous matrix by the decay. Multiplying the
key into it predicts a value. The update writes a fraction of the prediction
error back along the key. The query reads the **updated** matrix.

For example, use a two-coordinate key, one value coordinate and no decay.
With a zero matrix, key `[1, 0]`, value `6` and beta `0.5`, the prediction is
zero. The correction is three, so the matrix becomes a column containing
`[3, 0]`. Repeat the same token. The prediction is now three, so the correction
is only 1.5. A key `[0, 1]` still predicts zero. In the real model each key
head supplies three consecutive value heads, each with its own matrix.

On GPU, Flash Linear Attention (FLA) computes that update in chunks for prompts
and one step at a time for cached decode. PyTorch handles the depthwise
convolution. Only the indexed state copy needs a custom GDN kernel here.
[The independent scalar test](../tests/test_gdn.py) uses unequal key and value
widths so that a transposed matrix cannot accidentally pass.

### When can the row be reused?

Suppose `Scheduler._admit` assigns row 2 to prompt `A B C D E`, and the prefill
budget is three. Follow `prepare_linear_metadata` in
[engine.py](../python/nanosgl/engine.py). Each letter below stands for the
current layer's raw projection of a token. The width-four convolution needs
the three most recent projections before the current one.

| Forward | Position IDs | KV after the call | Convolution history in row 2 | Matrix in row 2 | Sample |
|---|---|---|---|---|---|
| Prefill `A B C` | 0, 1, 2 | A through C | A B C | after C | Discard |
| Prefill `D E` | 3, 4 | A through E | C D E | after E | Return F |
| Decode `F` | 5 | A through F | D E F | after F | Return G |

F has already been returned before it has a key, a value or a matrix update.
The scheduler's `cached_len` counts processed inputs. Look for the distinction
between scheduled and delivered tokens in the next sections.

Graph replay can pad that last row to four requests. Slot IDs `[2, -1, -1, -1]`
make three rows read zeros and write nothing. When a new owner gets row 2,
its first prefill ignores both old states. The engine stream orders its writes
after the previous owner's last update, even if that request was cancelled.

Now return to the puzzle. Reusing KV through E would also require the exact
history and matrix **after E** for every GDN layer. A matrix after F has
already incorporated another token. V0 uses the naive cache and recomputes a
shared prompt. At BF16, the 16 full layers need 64 KiB per token. The other
48 layers together need about 146.8 MiB per active row, mostly FP32 matrices.

### Where can the numbers diverge?

Compare `RotaryAttention` and `GatedDeltaNet`. In full attention, each query
head sits beside its sigmoid gate. Only the first 64 of 256 coordinates
rotate. Text positions coincide on all three M-RoPE axes. The zero-centered
norm adds one to its weight in FP32. GDN uses a plain scale and a SiLU output
gate. The two gates are easy to confuse.

Even equivalent formulas can round differently. V0 keeps Q, K and V as
separate matrix multiplications. It does the same for the MLP gate and up
projections. It follows the reference's BF16 beta and gated norm casts and
keeps log decay and recurrent matrices in FP32. Read `SDPABackend` in
[attention.py](../python/nanosgl/attention.py). A fresh prompt uses a triangular
mask. When the second chunk `D E` arrives, only D and E have new queries.
Their keys still include the entire prefix. Take the **last two rows** of the
five-token causal triangle.

```text
    A B C D E
D   ✓ ✓ ✓ ✓ ·
E   ✓ ✓ ✓ ✓ ✓
```

PyTorch's [`causal_lower_right(2, 5)`](https://docs.pytorch.org/docs/2.9/generated/torch.nn.attention.bias.causal_lower_right.html)
describes those rows without building a Boolean matrix. Both representations
allow the same tokens. The distinction matters because PyTorch can use
FlashAttention for the structured bias, just as it does for the whole
prompt. On a full 2,048-token chunk, the dense matrix switched kernels
and changed BF16 rounding at the first resumed token.

A short final chunk adds another wrinkle. A 2,109-token video prompt
has 61 rows left after the first 2,048. With few queries, FlashAttention
can divide the keys among workers. Combining the partial answers changes
the order of additions. Nano pads the projections on the right and the
attention queries on the left so the 61 real queries still line up with
the last 61 keys. Only real tokens write KV or recurrent state. For small
budgets that can still split the keys, Nano keeps an explicit mask.
During one-token decode, every key is visible.

### Why can a neighbor change my answer?

Try running a 62-token prompt alone and then with prompts of length 60,
59 and 62. The first gate projection multiplies the same weights by either
62 or 243 rows. Mathematically the other rows cannot affect the first 62.
On the GPU, the shape can select a different reduction order. The same
thing can happen inside RMSNorm, even though it normalizes each row
independently.

On the eager BF16 path, [per_request](../python/nanosgl/model.py) splits
the rows for projections and normalization and concatenates the results in
the original order. During decode the split is one row per request.
The scheduler still advances the requests together, and GDN still updates
all active state slots in one call. This costs extra kernel launches and
weight reads. The experimental FA2 path keeps packed projections and
CUDA graphs. See the [batch experiment](parity/README.md#batch-composition)
for the actual inputs and measurements.

For a hands-on check, run `python tests/parity.py run tiny-qwen3-5 --faults`.
Predict which outputs change when the convolution history is cleared before
decode. Prompt scores should survive. The next decode sees three missing
inputs, and its changed matrix can affect every later step. See
[the measured results](parity/README.md#qwen38-text-decoder).

## How an image becomes six tokens

Imagine two 96 × 64 pictures, one red and one blue. Ask the same question
about each. **Their token IDs are identical. Where does color enter the model?**
Follow [the offline test](../tests/test_media.py) through three steps.

1. **Turn pixels into patches.** In [media.py](../python/nanosgl/media.py),
   `PromptEncoder` routes structured media to the checkpoint's Transformers
   processor. For the tiny fixture, each picture covers 4 rows and 6 columns
   of 16 × 16 patches. The vision merger groups each 2 × 2 square. The
   processor therefore expands the placeholder to 2 × 3 = **six tokens**.
   It also returns the pixels, the patch grid and a type for every token.
2. **Replace the six embeddings.** Stage zero runs the Transformers vision
   encoder and merger. Each merged vector has the same width as a word
   embedding. `DecoderModel._insert_visual_features` in
   [model.py](../python/nanosgl/model.py) copies those six vectors into the
   six placeholder rows. This is where red and blue first differ in the
   decoder. All six rows pass through both kinds of attention.
3. **Give each row two kinds of position.** Suppose the first visual token
   starts at position `p`. Add `p` to every number in this table.

| Offset | First | Second | Third | Fourth | Fifth | Sixth | Next text token |
|---|---|---|---|---|---|---|---|
| Logical KV position | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| M-RoPE time | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| M-RoPE row | 0 | 0 | 0 | 1 | 1 | 1 | 3 |
| M-RoPE column | 0 | 1 | 2 | 0 | 1 | 2 | 3 |

Each visual token stores its own K and V. The next token follows the largest
rotary coordinate, so its position is `p + 3` on every axis. The difference
from its KV position is **−3**. Transformers computes these axes once for the
whole chat. Nano interleaves their frequencies in the rotated part of each
head. Ordinary text has three equal coordinates and uses one lookup.

**What if the first prefill stops after the fourth patch group?**
The next chunk needs feature rows 4 and 5 and their original coordinates.
The request retains the merged features, and the scheduler slices the full
position grid. A video can have multiple runs of placeholders separated by
timestamps. The decoder counts earlier rows of the same type to find the
correct offset. It encodes each modality once per request. After prefill
the request releases its visual inputs and features. Each decode step uses
`cached_len + rope_delta` for rotation and `cached_len` for KV storage.

Qwen groups video frames in pairs. Five sampled frames therefore cost three
pairs. Before choosing the spatial resolution, we repeat the last RGB frame
and its timestamp so all six frames count toward the patch budget. The clip
still ends at the original time.

Try `python -m pytest -q tests/test_media.py tests/test_qwen_model.py`.
The tiny replay splits an image and a video inside one message, then checks
every logit against a single Transformers forward. The [27B replay](parity/README.md#image-and-video-replays)
also compares the actual pixel tensors. A cache keyed by token IDs alone
would give the red and blue prompts the same key. V0 recomputes both.

## Trace one message to a response

```mermaid
sequenceDiagram
    participant Client
    participant Frontend as Frontend process: HTTP / shell
    participant Scheduler as Scheduler process, one per rank
    participant GPU as Engine + model
    Client->>Frontend: Messages, optional media and sampling settings
    Frontend->>Scheduler: (uid, prepared prompt, sampling settings) on a queue
    loop Prefill chunks, then decode
        Scheduler->>GPU: Batch, KV locations, attention metadata
        GPU-->>Scheduler: GPU sample + asynchronous CPU copy
        Scheduler-->>Frontend: Output(uid, token, finish reason) after the copy completes
        Frontend-->>Client: New text / SSE
    end
```

The scheduler has three entry points: `submit`, `abort`, and `step`. Offline
inference calls them in one process: `LLM` encodes prompts, submits them, and
calls `step()` until the scheduler is idle. Online inference has two kinds of
process. The frontend serves HTTP or the shell, applies the chat template, and
turns each request's tokens back into text. Each GPU rank runs one `Scheduler` in
its own process, so text work never delays the scheduling loop. A
`multiprocessing.Queue` carries requests and aborts to rank 0 as tuples, and a
`multiprocessing.Pipe` brings each step's list of `Output` back.

The two directions differ for a reason. A pipe's `send` waits while the pipe is
full, and a scheduler in the middle of a step lets it fill. A frontend that waited
there would stop reading outputs; the scheduler would then wait on its own full
pipe, and neither would move again. A queue's `put` returns at once, because a
thread feeds its pipe.

Tokenizing a long prompt and decoding video can take longer than one generation
step. `Frontend.tokenize` sends that CPU work to a thread while the event loop
streams earlier answers. The frontend prepares one chat at a time so an entire
burst of videos cannot start decoding at once.

The queue can hold many prepared prompts. At 8,192 patches, one float32 pixel
tensor alone costs `8192 × 1536 × 4 = 48 MiB`. PyTorch normally moves that storage
into shared memory in the queue's background thread. Two requests could both
see the same free bytes before the thread runs. Instead, `_prepare_prompt`
checks free space and calls `share_memory_()` under one lock before submission.
The queue sends handles to that storage. Linux returns the space when the last
reference disappears, even if a client disconnected while its message was queued.

For a live walkthrough, stop in these functions in order:

1. `media.PromptEncoder.encode` routes text to the tokenizer and visual chats to
   the processor. Encoding rendered text with special tokens again can duplicate BOS.
2. `Scheduler.submit`: check the context limit and token IDs, then queue the request.
3. `_prefill_batch`: match a prefix, lock it, reserve capacity, choose a prompt chunk.
4. `_prepare_batch`: allocate pages, build input IDs and positions, prepare kernel metadata.
5. `Engine.forward_batch`: run the model or graph, sample, enqueue the CPU copy.
6. `_finish_batch`: wait for that copy, append the ID, finish or continue.
7. `IncrementalDecoder.decode`: turn overlapping token context into new text.

The last `Output` of a request distinguishes `stop` (any EOS token from
`config.json` or `generation_config.json`) from `length` (output budget).
An ignored EOS remains an output token. Starlette watches the connection for a
streamed reply. For a whole reply, `_whole_reply` waits for either completion or
disconnect, even before the first token arrives. If the client leaves, cancelling
the generator sends an abort. The next scheduler step releases any row and pages
that the request owns.

The scheduler checks token IDs against the full model vocabulary before admission.
An invalid ID can fail an embedding lookup on one rank. Under TP, every rank would
consider the ID someone else's responsibility and the sum would be a zero vector.

A dead scheduler process can never reply. The frontend checks its workers once a
second and exits with a nonzero code when one is gone, so clients see a closed
connection instead of waiting forever. On Ctrl-C or SIGTERM the frontend gives
open streams five seconds, then closes the reply pipe and puts `None` on the
queue. Every rank reads it at the same step, shuts its engine down, and exits.
The schedulers ignore both signals: a terminal, `timeout`, and systemd signal
every process of the server, and a scheduler that died of one would look like a
crash. The frontend acts on the first Ctrl-C or SIGTERM only: a launcher such as
`uv run` forwards the signal that the process group also delivers, and the
second copy would interrupt the cleanup. A frontend that is killed outright
sends nothing, so each scheduler also checks at every step that its parent
process is alive; an idle one wakes once a second to do so.

## Separate scheduled work from delivered tokens

| Request field | Meaning |
|---|---|
| `prompt_len` | Full prompt length for the final prefill request |
| `cached_len` | Logical prefix whose KV writes and any recurrent updates have been submitted |
| `scheduled_len` | Logical input length at the next forward |
| `num_new_tokens` | `scheduled_len - cached_len` |
| `num_output_tokens` | Output IDs already appended to CPU history |
| `max_total_len` | Prompt length plus admitted output budget |

For a four-token prompt, prefill processes positions `[0,1,2,3]`, writes their
KV, and samples y0. Now `cached_len=4`, `scheduled_len=5`. Decode consumes y0 at
position 4, writes its KV, and samples y1. The final sampled token needs no KV
because no later forward consumes it.

Advancing those lengths submits work; it does not imply GPU completion or CPU
visibility. With overlap, the following forward may already be queued when the
previous ID arrives on CPU. Only **delivered** tokens exhaust the output budget.

Chunked prefill uses a fixed token budget per batch. A seven-token prompt with
budget three runs chunks of 3, 3, and 1, all in one `Request` that keeps its row,
prefix lock, and KV. A chunk's sampled ID is discarded; the next input is prompt
text. With overlap, a batch is retired one step late, when its request may already
be on the next chunk. So `Batch.emits` records, at scheduling time, which
rows produce output; reading the request's current state would emit chunk tokens.
Prefill has priority over decode in this scheduler; it does not implement a more
elaborate fairness policy or mixed prefill/decode batches.

## Keep logical positions, token slots, and pages separate

| Structure | Index | Stored value |
|---|---|---|
| `next_tokens` | Request row | Latest sampled token ID, the next decode's input |
| `page_table` | Request row, logical position | Physical KV token slot |
| KV pool | K/V, layer, page, token, local KV head, feature | K or V vector |
| GDN pool | Linear layer, request row | Last three raw projections and one matrix per local value head |
| `free_pages` | Free-page entry | Page-aligned physical token offset |
| Radix tree | CPU token prefix | Reusable physical KV token slots |

For page size four, free entries `[0,4,8]` describe three pages. The middle page
contains slots `[4,5,6,7]`. Admission reserves **whole pages** through the future
KV length, not just the count of requested tokens. Otherwise many one-token
requests can appear to fit while exhausting the actual page pool.

After loading weights and allocating recurrent state, `Engine` measures peak
memory for prefill and sampling on a temporary KV pool. Several short prompts
can fill the token budget together, and each request adds a vocabulary-sized
logit row. The warm-up spreads tokens across the available rows, with at
least one token per row to cover a full decode batch.

`--num-pages` limits the temporary pool too. With 512 one-token pages and 256
rows, each row gets two distinct slots even if the prefill budget is 8,192.
For automatic sizing, the first pipeline stage also runs an 8,192-patch
image through the vision tower. The decoder can reuse the encoder's scratch
space, so we take the larger peak and allow for the prompt embeddings that
are live during vision. Merged features stay with each request across chunks.
For 32 slots that adds up to `32 × 2048 × 5120 × 2` bytes, or 640 MiB.
KV gets
`memory_ratio` of free memory minus weights, workspaces, and that peak. Ranks
sharing one GPU split both that budget and the device-wide usage they measure.
Reserving whole requests up front means no request is ever preempted.

KV bytes per token on one rank are:

```
2 * local_full_attention_layers * local_kv_heads * head_dim * dtype.itemsize
```

The factor two is K plus V. KV-head replication means increasing TP eventually
stops reducing this term. Allocator pages and attention-library pages need not
match: FlashInfer sees this same storage as one-token pages. The TRTLLM adapter
converts token slots to page numbers at page boundaries.

`KVCacheManager` coordinates two owners: active requests and the prefix tree.
A prefix in the tree can be resident **and evictable**; that memory is capacity
admission can reclaim. Locks protect every node from the match to the root.
Only a 0↔1 lock-count transition changes the protected/evictable token totals.

Read `_split_edge`, `cache_req`, and `evict` together. Splitting preserves old
handles and their path locks. Insertion clones KV locations so later reuse of a
request's page-table row cannot overwrite the cache. Concurrent requests may
compute duplicate prefixes; insertion retains one copy and frees the duplicate.
Only complete pages enter the tree; an unshared partial tail is freed on finish.
Matching excludes the prompt's final token because the cache stores KV, not its
logits: one prompt token must still run to produce the next-token distribution.

## Add overlap, CUDA graphs, and backend choices

With `overlap=False`, one `Scheduler.step` submits a forward and consumes its
CPU result. With overlap, it submits the current forward before consuming the
previous result. Prefill reads prompt IDs from CPU lists. Decode reads each row's
latest sample from `next_tokens` on the GPU, without waiting for the CPU copy.

```
CPU:   prepare batch N -> submit N -> retire CPU result N-1 -> prepare N+1
GPU:         forward N-1 -> sample/copy -> forward N -> sample/copy
```

At startup the scheduling stream waits once for the engine stream to initialize
the page table and free list. From then on, the scheduling stream owns both
tensors. It allocates and releases pages inside `step`, so `abort` only records
the request until the next step.

Before each forward, the engine stream waits for the scheduling stream to finish
the batch metadata. The scheduler can then prepare the next batch while the
forward runs. Each forward reads its own copy of the page-table rows, and only
the engine stream reads and writes `next_tokens`.

A `Batch` owns its index and sampling tensors, and the scheduler
keeps it until the corresponding work finishes: memory freed earlier could be
reused while the forward still reads it. FlashInfer also reuses pinned host
planning buffers: its event guard prevents a new plan from overwriting memory
still being copied asynchronously. Removing that wait can corrupt metadata
without a Python exception.

Graphs reduce decode launch overhead. Capture uses fixed input, position, KV
location, and logit addresses. Replay copies new values into those addresses.
A batch of three can run a graph captured for four. A dummy row and page absorb
the extra KV writes. A negative slot ID skips recurrent updates. Prefill and
sampling remain outside the captured model forward.

| `--attn` | Implementation in this checkout |
|---|---|
| `sdpa` | Qwen3.8 default, eager PyTorch attention for both phases |
| `sdpa,fi` | Qwen3.8 experimental paged FA2 decode, also selected by requesting decode graphs |
| `fi` | FlashInfer FA2 for the original decoders, shorthand for `sdpa,fi` on Qwen3.8 |
| `trtllm` | FlashInfer TRTLLM context and decode entry points |
| `fi,trtllm` | FlashInfer prefill, TRTLLM decode |

Qwen3.8's memory budget reserves room to
gather and expand a long prefix for SDPA. For the other decoders, auto
selection checks every GPU assigned to a rank. All ranks must agree on
the page size, so they use `trtllm` only if every active GPU supports the target
architecture. Otherwise they use `fi`. RTX PRO 6000 Blackwell is SM120. The SM10x TRTLLM
prefill path does not work there, but `fi,trtllm` does. TRTLLM requires allocator
page sizes 16/32/64; other values are resolved to 64. Backend speed depends on
model, batch, context, and phase; no speed ranking is assumed here.

FlashAttention has no backend here for the tested dependency set: importing SGL-Kernel
0.3.21's FA entry point fails with CUTLASS DSL 4.8.1, while FlashInfer
0.7.2.post1 requires DSL >=4.6.2. This is a version compatibility limit, not a
claim about every future release. Restoring FA needs a compatible set and GPU validation.

Splitting fused QKV produces strided views. The TRTLLM adapter makes Q contiguous
because its kernels read packed batch rows. Testing one request can hide this bug:
later rows in a batch expose it. Preserve varied batched prompts when validating
kernel changes.

## Add tensor parallelism, pipeline parallelism, and experts

Column-parallel QKV and gate/up projections shard output features. Row-parallel
output/down projections compute partial hidden states and sum them. When TP exceeds KV heads,
adjacent ranks replicate a head. Vocabulary projection all-gather returns
`[rank,token,local_vocab]`; permute to `[token,rank,local_vocab]` before flattening
and trimming padded vocabulary rows.

`server._receive` uses Gloo to distribute requests in order. Every tensor
parallel rank runs its own vision tower. In a pipeline, only stage zero
needs pixels. Later stages receive IDs and rotary coordinates and use
the preceding stage's hidden states. Running requests live in a list, which keeps one order on
every rank; a Python set's order can differ between processes. Only the last rank
samples and broadcasts the tokens. Independent samplers on each rank would agree
only while their random states stayed identical. GPU collectives are ordinary
`torch.distributed` calls on NCCL. A single GPU needs neither a process group nor
a distributed TCP port.

An idle primary wakes once a second to broadcast an empty packet. Without that
tick, other ranks wait in a Gloo receive that fails after Gloo's default 30-minute
timeout.

Pipeline parallelism cuts by depth instead of width. Each stage owns a contiguous
range of layers and only their KV, so the gain is memory, not latency: one forward
still passes through every stage. This engine runs stages in lockstep, with no
micro-batching to keep several stages busy at once.

```
stage 0: embed -> layers 0..13  -- send x, residual [T,H] -->
stage 1:          layers 14..27 -> norm -> lm_head -> sample
every rank <-- broadcast next tokens [batch] -- stage 1
```

The design leans on one fact: every rank runs an identical scheduler on identical
messages, so all ranks already agree on batches, page tables, and T. Stages need no
shape exchange, and no rank coordinates another. Only sampled tokens have to travel
back, because each scheduler must retire the same work. Unlike TP, PP changes no
arithmetic, so its logits should match a single rank bit for bit.

Decode graphs capture these NCCL calls along with the kernels, so TP all-reduces
and PP sends and receives replay without Python. TP and PP are alternatives here;
combining them needs two communicators and a rank grid.

To try either on one GPU, pass `--tp 2` or `--pp 2`. NCCL normally rejects two ranks
on one device ("Duplicate GPU detected"), so `Engine` gives each rank its own
`NCCL_HOSTID`. NCCL then treats them as separate hosts and talks over loopback.

For MoE, begin at `MoEFeedForward`: router logits select top-k experts, optional
renormalization sets route weights, and expert projections shard the intermediate
features across TP ranks. `moe.py` sorts/blocks token-expert assignments,
launches two grouped matmuls, and sums each token's weighted expert outputs. Read
its tensor shapes before the Triton kernel at the end of the file.

## Bugs worth reproducing

Each of these was silent or delayed, and each has a regression test. Revert the fix
and watch it fail.

| Symptom | Cause | Test |
|---|---|---|
| Two identical prompts; one turns to garbage once a later request arrives | The loser of a prefix insert freed its pages but kept decoding from them | `test_duplicate_prefix_repoints_the_live_row_before_freeing_its_pages` |
| An idle TP server dies when a Gloo receive times out, and its ranks outlive a killed frontend | Rank 0 slept until a request came, so the other ranks never left their Gloo receive | `test_an_idle_scheduler_wakes_every_second` |
| A client waits forever after a scheduler process dies; so does the shell, when the rank is not rank 0 | Nothing watched the worker processes. Only rank 0 holds the reply pipe, so another rank's death closes nothing | `test_a_dead_scheduler_stops_the_server`, `test_waiting_for_a_reply_ends_when_a_scheduler_has_died` |
| `kill %1`, `timeout`, or systemd stops a busy server with exit code 1 and a scheduler crash in the log | They signal every process. The schedulers ignored SIGINT but died of SIGTERM, before the frontend could stop them | `test_scheduler_process_turns_messages_into_submits_aborts_and_outputs` |
| Ctrl-C on a busy server takes five seconds longer, and rank 0 dies without cleanup | The frontend stopped reading the reply pipe before it sent the stop message. Rank 0 was waiting to write into the full pipe, and never read it | `test_a_stop_signal_interrupts_the_server_once`, `test_scheduler_process_turns_messages_into_submits_aborts_and_outputs` |
| Started with `uv run`, a server that gets SIGTERM kills its scheduler before the cleanup, or prints a traceback while the model loads | `uv run` forwards a signal that the process group also delivers. The frontend got it twice, and the second copy interrupted its cleanup | `test_a_stop_signal_interrupts_the_server_once` |
| A stream whose client left keeps generating to its token limit | Nothing told the scheduler to stop | `test_a_client_that_leaves_aborts_its_request` |
| After a client leaves, KV pages are lost or owned twice; a PP server dies with an illegal memory access | The abort released pages outside `step`, on another CUDA stream than the one that allocates them | `test_abort_during_chunking_releases_its_row_and_pages_once` |
| With overlap, sampled tokens change, greedy ones too; serial mode is correct | Sampling tensors were freed when `step` returned, before the forward on the other stream read them | `test_prepared_batch_owns_its_flattened_inputs_kv_slots_and_sampling_tensors` |
| YaRN tables pass tests but change attention temperature | Both implementation and expected table omitted amplitude | `test_rope_tables_match_transformers` |
| Parity passes an error at a position where one engine is certain, or a NaN | Confidence filtering discarded the bad position | `test_median_keeps_positions_where_only_one_engine_is_certain`, `test_nonfinite_scores_fail_on_either_side` |
| Parity passes although probability moved to a token that only one engine lists in its top five | The KL put every token that the two top fives do not share into one bucket, and that bucket weighed about the same in both engines | `test_kl_sees_chance_on_tokens_that_only_one_engine_lists` |
| Parity passes an off-by-one decode position | A limit set by prefill error dwarfed decode error | `test_decode_error_too_small_for_the_prefill_limit_still_fails` |
| A burst of streams waits longer for its first tokens than its prompts need | The frontend tokenized the whole burst before the scheduler saw its first request | `test_a_burst_of_streams_reaches_the_scheduler_one_request_at_a_time` |
| Streamed Llama 3 text loses letters: `'something'` arrives as `'omething'` | The tokenizer deleted spaces before punctuation after decoding, so a stream's pieces no longer lined up | `test_legacy_chat_template_loads_from_a_local_snapshot` |
| After `LLM.generate` fails on a bad prompt, the next call returns another call's tokens | The prompts before the bad one were already queued | `test_offline_generation_reports_a_bad_prompt_after_the_others_finish` |
| A stream loses its last word at the token limit | Text held for an incomplete character was never flushed | `test_final_token_flushes_text_held_for_an_incomplete_character` |
| Generation runs past `<|endoftext|>` on Qwen3 | Stop tokens came from `config.json`; `generation_config.json` lists more | `test_stop_tokens_come_from_every_config` |
| Mistral with a window of 8 is 4.96 logprob off HF, yet short tests pass | `sliding_window` was dropped; the kernels attended to the whole prefix | `test_checkpoints_the_decoder_would_compute_wrongly_are_rejected` |
| KV sizing leaves too little activation memory at a short context | Warm-up ran one prompt of one context length, not a full batch of short ones | `test_warmup_covers_the_largest_batch_the_scheduler_can_form` |
| A checkpoint missing `up_proj` loads, leaving that half uninitialized | A duplicate `gate_proj` file balanced the element count | `test_weight_loading_fills_every_parameter_or_fails` |
| Batched `fi,trtllm` decode returns garbage or NaN after an unrelated allocation change | XQA keeps synchronization counters in a workspace that was allocated uninitialized | `test_trtllm_workspace_starts_with_zeroed_synchronization_counters` |
| TP=2 of a 30B MoE on one GPU finds no memory for KV | Each rank subtracted the whole device's usage from its share of the budget | `test_automatic_kv_sizing_shares_device_memory_once` |

## Validation workflow

Start with CPU regressions (`python -m pytest -q`), then use `tests/smoke.py` as
shown in the README. Its report records the workload and environment. Compare
serial eager execution with graphs/overlap and different page sizes before
benchmarking. A local snapshot path freezes weights/tokenizer/config together;
a mutable model name alone does not.

Matching a reference engine requires identical checkpoint files, input IDs, dtype,
and sampling settings. [tests/parity.py](../tests/parity.py) uses
[cached Transformers decode](parity/README.md#qwen38-text-decoder) for Qwen3.8.
The [Qwen3.8 regression](parity/README.md#default-bf16-reference) checks
exact agreement on the pinned workload. It scores fixed targets and also
lets each engine choose its own tokens with EOS enabled.

### Earlier models and their error limits

The following example uses SGLang for Qwen3. It freezes the Hub snapshot,
records the hardware and package versions, then updates the earlier-model
tables in both READMEs. The limits below apply to those historical tests.

```bash
python tests/parity.py run qwen3-0.6b
```

SGLang generates 32 greedy tokens for each prompt. The same request returns a
log-probability for every position: prefill scores the prompt tokens and the first
generated token, and each later token takes a decode step. Nano-SGLang then
**scores those same IDs**. It computes the prompt targets in prefill and is forced
through SGLang's tokens in real decode steps, including when chunking, graphs, and
overlap are enabled. Prefill is compared with prefill and decode with decode, and
greedy divergence never shortens the check.
Scores must be finite, complete, and associated with the same checkpoint, dtype,
prompt IDs, and continuation IDs.

One number cannot see every bug, so each comparison has several, each with a limit:

| Numbers | What they see |
|---|---|
| Log-prob error of the forced token: median, max, decode max | Wrong weights, masks, positions, or KV state behind the tokens that were fed |
| Largest flip, where the engines rank different tokens first | Engines that each prefer their own token by a real margin. A flip between near-ties costs nothing |
| KL(SGLang ‖ Nano-SGLang), from below, over the two top fives | Probability that moved between tokens other than the forced one, also to a token that only one engine lists |
| Prompt IDs equal | A tokenizer or chat-template difference, such as a doubled BOS token |
| Stops agree | A stop token that one engine obeys and the other ignores |

The forced-token score covers every position. The top five tokens are kept for the
last 288 positions of each sequence. The share of equal top tokens, the top-5
differences, and greedy equality are reported without a limit.

The maximum error includes every position. The median excludes a position only
when **both** engines give its target probability above about 95%. Using `max`
instead of `min` for that filter hid asymmetric errors: a logprob of -0.01 versus
-10 incorrectly passed. NaNs also passed the old filter. Regression tests now
reject both cases.

Decode has its own limit because shared statistics hide it. Prefill errors reach
0.46, on a chat-template token that both engines find unlikely (0.3% in SGLang,
0.2% here). They set the 0.75 maximum, and prefill supplies most uncertain
positions. On Qwen3-0.6B, shifting RoPE by one position in decode alone left the
median at 0.023 and the maximum at 0.447, and kept the largest flip and the KL
within their limits. Only the decode maximum crossed its limit, at 0.287. Every
healthy dense run, including graphs, TP, and PP, stays at or below 0.142, so the
decode limit is 0.2: a narrow margin chosen on this corpus. The first continuation
token is excluded: the last prefill position scores it. The broken run is stored
as `broken-decode-rope-shift.json`, and `pytest` fails if the limits stop rejecting
it.

The other dense limits come from the same runs (bf16, RTX PRO 6000 Blackwell; 7
prompts for Qwen3-0.6B, and 3 for the two checkpoints without a chat template).
Healthy runs measure a median of at most 0.023, flips of at most 0.25, a mean KL of
at most 5.2e-4, and a largest KL of 0.019. Their limits are 0.06, 0.5, 1e-3, and
0.05. The checkpoints are `Qwen/Qwen3-0.6B`, `unsloth/Qwen2.5-0.5B`, and
`NousResearch/Llama-3.2-1B`. These measurements support the check on this corpus;
they do not establish a universal numerical error bound or prove that every
difference is rounding.

A trained MoE behaves differently. On Qwen3-30B-A3B (128 experts, top-8; bf16
fits in 96 GB):

| Run | median / max / decode max |
|---|---|
| Default (PP=2 reproduces it exactly) | 0.039 / 3.21 / 0.192 |
| TP=2 | 0.039 / 2.38 / 0.161 |
| Without top-k renormalization | 0.658 / 11.8 / 11.8 |

Top-k routing is discrete. A rounding difference that swaps the 8th and 9th expert
can move one position by whole nats, so a large tail is expected without any
bug: TP=2 differs from single-rank by up to 2.27 with the same code. (Routing
traces would be needed to attribute a particular outlier to a tie.) The median stays
informative: dropping top-k weight renormalization raises it from 0.039 to 0.66.
The MoE limits therefore keep the 0.06 median and widen the others: maximum 5,
decode maximum 0.6, flip 1, and KL 5e-3 mean / 0.5 max. A decode-only RoPE shift
is invisible here (decode max 0.182, below the healthy 0.192): use the dense 0.6B
model for that class.

Tiny random-weight checkpoints cover code that no small trained model has:
Qwen3-MoE with and without `norm_topk_prob` (the former also under TP=2 and PP=2),
the Mistral decoder, and YaRN in float16. They are compared with Transformers, and
[tests/make_tiny_checkpoints.py](../tests/make_tiny_checkpoints.py) writes them.
Random weights check code paths only.

With a 128-token prefill budget, every decode batch padded into a four-row CUDA
graph, and overlap, TP=2 scores the Qwen3-0.6B targets at 0.023 / 0.460 / 0.128.
PP=2 reproduces the single-stage scores exactly, there and on the 30B MoE, and
`pytest` checks both. These distributed runs use one physical GPU over loopback;
real multi-GPU execution still needs validation.

bf16 has seven explicit fraction bits, giving a logit near 30 a rounding step of
0.125. Close argmaxes can therefore flip without a large distribution change.
That is why greedy equality has no limit and a flip is judged by its size. A small
RoPE base error can still hide within these tolerances, so
[test_model.py](../tests/test_model.py) compares the complete tables with
Transformers' actual rotary forward.

YaRN needs more than inverse frequencies: its attention factor multiplies both
cosine and sine, rescaling Q and K even at position zero. At factor 4 the default
amplitude is about 1.13863, not 1. The tests cover this amplitude, explicit scale
settings, fractional correction ranges, and the default/llama3 variants. On a GPU,
the `tiny-yarn` reports compare a random-weight YaRN checkpoint with Transformers.

A cache hit has the same subtlety. It recomputes only the uncached suffix, so
rounding can break an exact tie and change a greedy token without any KV error.
`tests/smoke.py` compares logit vectors, and prints their mean shift, largest
shift, and cosine at the worst step. Rounding moves them 0.04 to 0.21 on average
across page sizes 1 to 64, serial and eager runs, and the hybrid backend, while
reading the wrong KV slots moves them about 0.5; the limit is 0.25.

Serving adds one more source. Request arrival times decide which prompts share a
prefill batch, and batch composition changes rounding. Identical concurrent requests
to one single-GPU server gave different greedy text in 1 of 5 runs. Send requests one
at a time when comparing two configurations.

Benchmark scripts are separate from CPU tests. See
[benchmark/README.md](../benchmark/README.md) for timing definitions and optional
dependencies. Keep numerical validation and speed measurements together when
changing a kernel.

Further reading:
[RadixAttention](https://lmsys.org/blog/2024-01-17-sglang/),
[Sarathi-Serve](https://arxiv.org/abs/2403.02310),
[FlashInfer attention APIs](https://docs.flashinfer.ai/api/attention.html), and
[CUDA graphs](https://pytorch.org/docs/stable/notes/cuda.html#cuda-graphs).
