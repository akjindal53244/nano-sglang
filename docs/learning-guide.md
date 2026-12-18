# Walk through an inference engine

For a model-first introduction, open [Inside Qwen3.8-27B](qwen3.8-27b.html)
in a browser from your checkout. It follows the Candy photo through the vision
encoder and all 64 decoder layers. This guide goes deeper into the engine
that runs those layers for many requests.

Begin with a single greedy request, then add batching, caching, and asynchronous
execution. This guide describes this checkout; original commits use older names.
The [README](../README.md) contains installation and runnable examples.

## Reading order

The source lives in [python/nanosgl](../python/nanosgl/README.md).
The frontend sends plain tuples to the scheduler. The scheduler returns
named `Output` tuples with a token, finish reason or error.

| Read | File | What it owns |
|---|---|---|
| 1 | [config.py](../python/nanosgl/config.py) | One runtime Config, normalized ModelConfig, CLI |
| 2 | [llm.py](../python/nanosgl/llm.py) | Offline loop: submit prompts, step the scheduler, collect tokens |
| 3 | [media.py](../python/nanosgl/media.py) | Text and visual chats, frame sampling, placeholder expansion and position IDs |
| 4 | [model.py](../python/nanosgl/model.py) | Decoder forward, RoPE, fused norms, TP layers, architecture differences, checkpoint loading |
| 5 | [gdn.py](../python/nanosgl/gdn.py) | Gated DeltaNet, recurrent matrices, convolution history and slot ownership |
| 6 | [attention.py](../python/nanosgl/attention.py) | Kernel calls and phase-specific attention metadata |
| 7 | [core.py](../python/nanosgl/core.py) | Request state, batches, sampling settings, step outputs |
| 8 | [scheduler.py](../python/nanosgl/scheduler.py) | Admission, prefill/decode selection, overlap, completion |
| 9 | [engine.py](../python/nanosgl/engine.py) | GPU setup, weights, KV sizing, decode graphs, model execution, sampling, D2H copy |
| 10 | [kvcache.py](../python/nanosgl/kvcache.py) | KV tensors and their Triton store, physical pages, radix prefixes, locks, eviction |
| 11 | [distributed.py](../python/nanosgl/distributed.py) | Rank information, GPU collectives, pipeline stages |
| 12 | [server.py](../python/nanosgl/server.py) | HTTP and shell, incremental text decoding, one scheduler process per rank |
| 13 | [moe.py](../python/nanosgl/moe.py) | Routing, expert weights, the Triton grouped expert matmul, and the weighted sum |
| 14 | [utils.py](../python/nanosgl/utils.py) | Shape arithmetic, Hub loading, logging |
| 15 | [__main__.py](../python/nanosgl/__main__.py) | CLI entry point |
| 16 | [inkling.py](../python/nanosgl/inkling.py), [inkling_moe.py](../python/nanosgl/inkling_moe.py) | [Repeated decoder layers and expert routing](#how-inkling-turns-24-layers-into-48-steps) |

There is no native code. GPU collectives are `torch.distributed` calls on NCCL,
embedding lookup is `F.embedding`, prefix comparison is numpy, and the KV write
is a nine-line Triton kernel. Each matched the custom CUDA code it replaced, bit
for bit. Inside decode graphs the Triton store takes about 1 µs per layer here,
versus about 4 µs for PyTorch indexing.

## Start with the transformer

Start at `DecoderForCausalLM`. Its constructor builds an embedding, a
`ModuleList` of pre-norm decoder blocks, a final RMSNorm and a vocabulary
projection. It sets evaluation mode and disables gradients. The engine
allocates parameters on the GPU and loads the checkpoint into them.
Full-attention layers share one FP32 RoPE table.

Start with a full-attention block of Qwen3.8. Let T be the number of newly
processed tokens and H the hidden width. Trace the two residual branches.

```
hidden states [T,H] -> residual RMSNorm -> project Q, gate, K, V
  -> normalize Q and K -> rotate part of each head -> write K/V
  -> causal attention -> multiply by sigmoid(gate) -> output projection [T,H]
  -> residual RMSNorm -> gate/up -> silu(gate) * up -> down [T,H]
```

For prefill, T is the sum of uncached prompt/chunk lengths. Only the final state
of each request needs the LM head. Decode consumes one token per request, so
T is the batch size, including padding when a graph is used.

`add_and_normalize` returns two tensors, the normalized input for the next
branch and the running residual. Qwen3.8 rounds the sum to the model dtype
before normalization. Qwen3-MoE fuses both operations in place.

| Checkpoint and architecture | Attention | Feed-forward | Prefix storage |
|---|---|---|---|
| Qwen3.8-27B (`Qwen3_5ForConditionalGeneration`) | Gated DeltaNet and gated full attention with partial M-RoPE | One dense MLP per layer | Private KV pages and recurrent state |
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json) (`Qwen3MoeForCausalLM`) | Full attention with whole-head RoPE | Each token uses 8 of 128 experts in each layer | KV pages shared through a radix tree by default |
| [Inkling-2-Mini](#how-inkling-turns-24-layers-into-48-steps) (`Inkling2LoopForConditionalGeneration`) | Sliding and full attention with relative position bias | 8 of 128 experts per token, with repeated layers | Private per-visit KV and convolution histories |

Qwen checkpoint keys follow ordinary module attribute names. Qwen3.8 uses
`q_proj`, `k_proj` and `v_proj` directly. Qwen3-MoE packs them into
`qkv_proj` to compute all three with one matrix multiplication. Each parameter's
`weight_loader` copies its own part of a checkpoint tensor into place. Q, K and V
are each sharded **before** packing. Splitting the packed tensor into equal
pieces would give ranks the wrong heads. A tied head shares the embedding
parameter, loaded once. The loader checks each projection's shape before taking
the rank's slice, rejects repeated slices, then checks that every parameter was
filled. The total element count alone can miss an error. If an expert's gate and up need
eight rows each, nine gate rows and seven up rows would still add up to sixteen.
The ninth gate row would overlap the first up row and leave the last row unwritten.

## Follow five tokens through Qwen3.8

Start with a puzzle. Two clients send the same prompt. Can the second request
skip the prompt if we saved every key and value from the first one?

Look at `DecoderForCausalLM` in [model.py](../python/nanosgl/model.py). The checkpoint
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
storage. See [the stage test](../tests/unit/test_qwen_model.py).

### What does the matrix store?

Read `apply_delta_rule` in [gdn.py](../python/nanosgl/gdn.py) from the CPU loop up.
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
and one step at a time for cached decode. PyTorch computes the depthwise
convolution and SiLU. During decode, `index_select` collects the active rows
and `index_copy_` returns the new state to those same rows.
[The independent scalar test](../tests/unit/test_gdn.py) uses unequal key and value
widths so that a transposed matrix cannot accidentally pass.

### When can the row be reused?

Suppose `Scheduler._admit` assigns row 2 to prompt `A B C D E`, and the prefill
budget is three. Follow `run_conv_and_delta_rule` in
[gdn.py](../python/nanosgl/gdn.py). Each letter below stands for the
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

A four-row graph can run one request by sending its three padding rows to
the spare row. With 32 request rows, the graph would read `[2, 32, 32, 32]`.
No request can own row 32. When a new owner gets row 2, its first prefill
ignores both old states. All updates run in order on the engine stream, even
if the previous owner was cancelled.

Now return to the puzzle. Reusing KV through E would also require the exact
history and matrix **after E** for every GDN layer. A matrix after F has
already incorporated another token. V0 uses the naive cache and recomputes a
shared prompt. At BF16, the 16 full layers need 64 KiB per token. The other
48 layers together need about 146.8 MiB per active row, mostly FP32 matrices.

### Where can the numbers diverge?

The next three sections explain the **default Qwen execution mode** used by the parity
runner. The experimental `--attn sdpa,fi` path packs the projections across requests, uses TP shards
at their actual widths and skips the padding described here.

Compare `RotaryAttention` and `GatedDeltaNet`. In full attention, each query
head sits beside its sigmoid gate. Only the first 64 of 256 coordinates
rotate. Text positions coincide on all three M-RoPE axes. The zero-centered
norm adds one to its weight in FP32. GDN uses a plain scale and a SiLU output
gate. The two gates are easy to confuse.

Even equivalent formulas can round differently. Full attention keeps Q, K
and V as separate matrix multiplications. GDN loads its packed `in_proj_qkv`
directly. The MLP keeps gate and up projections separate.
GDN follows the reference's BF16 beta and gated norm casts and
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

PyTorch's [`causal_lower_right(2, 5)`](https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.bias.causal_lower_right.html)
describes those rows without building a Boolean matrix. Both representations
allow the same tokens. The distinction matters because PyTorch can use
FlashAttention for the structured bias, just as it does for the whole
prompt. On a full 2,048-token chunk, the dense matrix switched kernels
and changed BF16 rounding at the first resumed token.

A short final chunk adds another wrinkle. For a 2,109-token prompt,
61 rows remain after the first 2,048. With few queries, FlashAttention
can divide the keys among workers. Combining the partial answers changes
the order of additions. nanosgl pads the projections on the right and the
attention queries on the left so the 61 real queries still line up with
the last 61 keys. Only real tokens write KV or recurrent state. For small
budgets that can still split the keys, nanosgl keeps an explicit mask.
During one-token decode, every key is visible.

### Why does a chunk need to know the prompt length?

The [candy question and photo](../tests/replay/inputs.py) give the decoder
11,912 tokens with `xhigh` thinking. The scheduler sends five chunks of 2,048
and a final 1,672.

Inside [Gated DeltaNet](../python/nanosgl/gdn.py), each gate projects
5,120 features to just 48 numbers. Changing the number of rows can change
how the GPU sums the products. To keep those BF16 sums consistent, nanosgl
temporarily pads the input to these two projections to 11,912 rows and
discards the extra outputs. The larger projections run one chunk at a time.

This has a cost. A prompt of `P` tokens takes `ceil(P / 2048)` chunks.
Each of the 48 GDN layers runs its two gates on `P` rows for every chunk.
Double the length of a long prompt and these projections do about four times
the work. At 262,144 tokens the padded BF16 input alone is 2.5 GiB per layer
per chunk. The engine reuses memory between layers. The experimental batched
path skips that padding and can round differently.

FLA normalizes the 16 query and key heads and maps each to three
value heads. It can do this directly, so we only repeat heads explicitly
in the reference loop.

Only real tokens advance the convolution and recurrent matrix. Even if
one prompt token remains, it goes through the prefill kernel. Try
`python -m pytest -q tests/unit/test_gdn.py -k split_gdn` on CUDA to compare
every output and both final states against a single pass.

### Why can a neighbor change my answer?

Try running a 62-token prompt alone and then with prompts of length 60,
59 and 62. The first gate projection multiplies the same weights by either
62 or 243 rows. Mathematically the other rows cannot affect the first 62.
On the GPU, the shape can select a different reduction order. The same
thing can happen inside RMSNorm, even though it normalizes each row
independently.

For a single request, the right comparison is a single Transformers call.
For an offline group, compare the same rows in the same order in **one**
Transformers batch. Changing the batch can change BF16 rounding and which
random draws belong to each row.

Follow [`Scheduler.plan_offline_batch`](../python/nanosgl/scheduler.py) from
[`LLM.generate`](../python/nanosgl/llm.py). The default Qwen path checks
that the rows share generation settings and fit together in KV, recurrent
and vision memory. Then three details let the decoder use one matrix per
projection while keeping requests independent.

1. **Unequal short prompts.** For lengths 60 and 79, row one gets 19 leading
   slots. Its first real key lives at KV offset 19 but has rotary position zero.
   A Boolean mask hides the leading keys from attention. GDN zeros the padded
   inputs before convolution. Neither request sees the other row.
2. **Long prompts of equal length.** With two rows and 2,048 tokens per
   step, each request advances 1,024 tokens. Keeping cuts at multiples of 64
   preserves FLA block boundaries. Projections see `[2048, hidden]`. Attention
   and the convolution recover `[2, 1024, ...]`. Each row gathers its own
   KV prefix, convolution history and recurrent state. The vision encoder
   processes each modality together and splits the features by placeholder count.
   During decode the scheduler assigns consecutive state rows. At batch size 32
   those matrices occupy 4.5 GiB across the 48 recurrent layers. A slice lets
   [FLA update them in place](../python/nanosgl/gdn.py). Shuffled rows still
   need an indexed gather and scatter.
3. **Early EOS.** Suppose row one stops at step 50 and row two at step 70.
   Only row two returns tokens after step 50. Both rows still participate
   in the matrix products and the batched random draw through step 70. This
   keeps the same shapes and random sequence that `generate` uses. The extra
   computation is a cost of keeping the group together.

The HTTP scheduler and offline groups that cannot fit use continuous
scheduling. This includes unequal prompts that need multiple chunks. Even
two short prompts can need different output budgets if one reaches the
context limit first. Set `LOG_LEVEL=DEBUG` to see why that pair is split.
In reference mode [`apply_per_request`](../python/nanosgl/model.py) splits
these projections and norms by request. The experimental `sdpa,fi` path
batches projections even for ragged requests and uses paged decode.
Try `python tests/run_parity.py --mixed` for the 79- and 60-token chats
and `python -m pytest -q tests/unit/test_qwen_model.py -k bf16_reductions`
on CUDA for the effect of changing the projection shape.

## How an image becomes six tokens

Imagine two 96 × 64 pictures, one red and one blue. Ask the same question
about each. **Their token IDs are identical. Where does color enter the model?**
Follow [the offline test](../tests/unit/test_media.py) through three steps.

1. **Turn pixels into patches.** In [media.py](../python/nanosgl/media.py),
   `PromptEncoder` routes structured media to the checkpoint's Transformers
   processor. For the tiny fixture, each picture covers 4 rows and 6 columns
   of 16 × 16 patches. The vision merger groups each 2 × 2 square. The
   processor therefore expands the placeholder to 2 × 3 = **six tokens**.
   It also returns the pixels, the patch grid and a type for every token.
2. **Replace the six embeddings.** Stage zero runs the Transformers vision
   encoder and merger. Each merged vector has the same width as a word
   embedding. `DecoderForCausalLM._insert_visual_features` in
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
whole chat. nanosgl interleaves their frequencies in the rotated part of each
head. Ordinary text has three equal coordinates and uses one lookup.

**What if the first prefill stops after the fourth patch group?**
The next chunk needs feature rows 4 and 5 and their original coordinates.
The request retains the merged features, and the scheduler slices the full
position grid. A video can have multiple runs of placeholders separated by
timestamps. The decoder counts earlier rows of the same type to find the
correct offset. It encodes each modality once per request. After prefill
the request releases its visual inputs and features. Each decode step uses
`cached_len + rope_delta` for rotation and `cached_len` for KV storage.

Phones can store a portrait video sideways. The MP4 display rotation tells
the decoder how to turn each frame before building the patch grid. A missed
quarter turn swaps height and width, changing both the pixels and their rotary
positions. Qwen groups video frames in pairs. Five sampled frames therefore
cost three pairs. We pass the original timestamps to the checkpoint processor. It
chooses the spatial resolution and repeats the last frame to complete the
third pair. Count the resulting placeholders to know how much space the
video needs. Counting only complete pairs would miss the final slice.

Timestamps become text tokens. In the [border collie clip](parity/inputs/media/border_collie_running.mp4),
300 frames play in 10.01 seconds. The processor selects 20 frames and forms
10 pairs. The first pair is labeled `<0.3 seconds>` and the last `<9.7 seconds>`.
With 80 × 44 patches per pair and a 2 × 2 merger, the clip contributes
10 × 80 × 44 ÷ 4 = **8,800 visual tokens**. Check the prompt IDs alongside
the pixels because a different frame rate can change the timestamp strings.

Try `python -m pytest -q tests/unit/test_media.py tests/unit/test_qwen_model.py`.
The tiny replay splits an image and a video inside one message, then checks
every logit against a single Transformers forward. The [27B comparison](parity/README.md)
checks the pixel tensors, patch grids and rotary positions. A cache keyed by token IDs alone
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

The queue can hold many prepared prompts. The [candy photo](parity/inputs/README.md)
produces 47,376 patches. Its float32 pixel tensor alone costs
`47376 × 1536 × 4` bytes, about 278 MiB. PyTorch normally moves that storage
into shared memory in the queue's background thread. Two requests could both
see the same free bytes before the thread runs. Instead, `_prepare_prompt`
checks free space and calls `share_memory_()` under one lock before submission.
The queue sends handles to that storage. Linux returns the space when the last
reference disappears, even if a client disconnected while its message was queued.

For a live walkthrough, stop in these functions in order:

1. `media.PromptEncoder.encode` routes text to the tokenizer and visual chats to
   the processor. Encoding rendered text with special tokens again can duplicate BOS.
2. `Scheduler.submit`: check the context limit and token IDs, then queue the request.
3. `_build_prefill_batch`: match a prefix, lock it, reserve capacity, choose a prompt chunk.
4. `_prepare_batch`: allocate pages, build input IDs and positions, prepare kernel metadata.
5. `Engine.forward_batch`: run the model or graph, sample, enqueue the CPU copy.
6. `_finish_batch`: wait for that copy, append the ID, finish or continue.
7. `IncrementalDecoder.decode`: turn overlapping token context into new text.

The last `Output` of a request distinguishes `stop` (any EOS token from
`config.json` or `generation_config.json`) from `length` (output budget).
An ignored EOS remains an output token. Starlette watches the connection for a
streamed reply. For a whole reply, `_collect_reply` waits for either completion or
disconnect, even before the first token arrives. If the client leaves, cancelling
the generator sends an abort. The next scheduler step releases any row and pages
that the request owns. A cancelled prefill drops its pixels and visual features
immediately, even if the previous batch still holds a reference to the request.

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
| `prompt_len` | Total input length before chunking, including expanded visual placeholders |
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
prefix lock and KV. Before the last chunk, the next input is prompt text.
The engine discards the intermediate prediction. On the default Qwen path it
uses argmax for that unused prediction so it consumes no random draw. With overlap, a batch is retired one step late, when its request may already
be on the next chunk. So `Batch.emits_token` records, at scheduling time, which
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
| `free_page_starts` | Free-page entry | Page-aligned physical token offset |
| Radix tree | CPU token prefix | Reusable physical KV token slots |

Follow a prefill with two requests through [`_prepare_batch`](../python/nanosgl/scheduler.py).
Row 7 reuses a four-token prefix and adds three tokens. Row 2 starts a new
prompt with two tokens. Suppose the allocator gives them pages starting at
slots 12 and 4. The [`Batch`](../python/nanosgl/core.py) has **B = 2 requests**
and **T = 5 new tokens**.

| Batch field | Shape | Example values | What the numbers index |
|---|---|---|---|
| `table_rows` | `[B]` | `[7, 2]` | Rows of the page table |
| `positions` | `[T]` | `[4, 5, 6, 0, 1]` | Positions within each request |
| `kv_write_slots` | `[T]` | `[12, 13, 14, 4, 5]` | Physical destinations for the new keys and values |
| `last_token_indices` | `[B]` | `[2, 4]` | Rows of the flattened hidden states sent to the language model head |

For example, the third new token is at position 6 in row 7. Its KV goes to
slot 14. Its hidden state is row 2 of the five-row tensor, so it predicts
the next token for the first request.

For page size four, free entries `[0,4,8]` describe three pages. The middle page
contains slots `[4,5,6,7]`. Admission reserves **whole pages** through the future
KV length, not just the count of requested tokens. Otherwise many one-token
requests can appear to fit while exhausting the actual page pool.

After loading weights and allocating recurrent state, `Engine` measures peak
memory for prefill and sampling on a temporary KV pool. Several short prompts
can fill the token budget together, and each request adds a vocabulary-sized
logit row. The warm-up spreads tokens across the available rows, with at
least one token per row to cover a full decode batch. For Qwen the engine
also measures one long chunk and uses the larger peak.

`--num-pages` limits the temporary pool too. With 512 one-token pages and 256
rows, each row gets two distinct slots even if the prefill budget is 8,192.
The first pipeline stage runs a small synthetic image through the vision
tower to estimate bytes per merged token. For automatic sizing we reserve
space based on the checkpoint's image and video settings. The scheduler
ends the batch after a resumed visual prompt. Short prompts in a batch
share a single token budget. This bounds the embeddings that can coexist
with the vision tower. After allocating KV, we estimate how many visual
tokens fit in the remaining memory and check each actual prompt against it.

KV gets `memory_ratio` of free memory minus weights, workspaces and activations. Ranks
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

`KVCacheManager` gives each request private pages in naive mode. It returns
them all when the request ends. To see page sharing in radix mode, run
`python tests/smoke.py --model Qwen/Qwen3-30B-A3B`. Compare the three
`prefill_tokens` counts. With BF16, FlashInfer FA2, decode graphs and one
token per page on the RTX PRO 6000, we measured `[381, 4, 4]`.
Each repeat ran just the last prompt token of each of the four requests.

A prefix in the tree can be resident **and evictable**. Admission can
reclaim those pages. Locks protect every node from the match to the root.
Only a 0↔1 lock-count transition changes the protected/evictable token totals.

Read `_split_edge`, `cache_request_prefix`, and `evict` together. A request keeps a
direct pointer to the last node of its matched prefix. When another match splits
an edge, that node's path still spells the same tokens and keeps the same locks.
Insertion clones KV locations so later reuse of a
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

The same `Batch` holds its inputs, the CPU copy of the sampled IDs and the
event that marks the copy complete. The engine records that event **after**
writing `next_tokens`. Waiting for the event also protects the row indices
until the last GPU operation that reads them has finished.

FlashInfer also reuses pinned host planning buffers. Its event guard
prevents a new plan from overwriting memory
still being copied asynchronously. Removing that wait can corrupt metadata
without a Python exception.

Graphs reduce decode launch overhead. Capture uses fixed input, position, KV
location, and logit addresses. Replay copies new values into those addresses.
A batch of three can run a graph captured for four. A dummy row and page absorb
the extra KV writes. The KV budget includes that private page, which the
scheduler never hands to a real request. Graph padding reads and writes a spare recurrent row that no live request owns. Prefill and sampling remain outside the captured model forward.

| `--attn` | Implementation in this checkout |
|---|---|
| `sdpa` | Qwen3.8 default, eager PyTorch attention for both phases |
| `sdpa,fi` | Qwen3.8 experimental paged FA2 decode, also selected by requesting decode graphs |
| `fi` | FlashInfer FA2 for Qwen3-MoE, shorthand for `sdpa,fi` on Qwen3.8 |
| `trtllm` | Qwen3-MoE with FlashInfer TRTLLM context and decode entry points |
| `fi,trtllm` | Qwen3-MoE with FlashInfer prefill, TRTLLM decode |

Qwen3.8's memory budget reserves room to
gather and expand a long prefix for SDPA. For Qwen3-MoE, auto
selection checks every GPU assigned to a rank. All ranks must agree on
the page size, so they use `trtllm` only if every active GPU supports the target
architecture. Otherwise they use `fi`. RTX PRO 6000 Blackwell is SM120. The SM10x TRTLLM
prefill path does not work there, but `fi,trtllm` does. TRTLLM requires allocator
page sizes 16/32/64; other values are resolved to 64. Backend speed depends on
model, batch, context, and phase; no speed ranking is assumed here.

Splitting fused QKV produces strided views. The TRTLLM adapter makes Q contiguous
because its kernels read packed batch rows. Testing one request can hide this bug:
later rows in a batch expose it. Preserve varied batched prompts when validating
kernel changes.

## Add tensor parallelism, pipeline parallelism, and experts

Each tensor-parallel rank owns a group of heads and a slice of the MLP.
On Qwen3-MoE and the experimental Qwen3.8 serving path, row-parallel
output projections sum partial dot products across ranks.
In BF16 this can lose a small value. Split `1 + 1/256 - 1` after the second
term. The first rank rounds `1 + 1/256` to `1`. Adding the other rank's
`-1` gives zero. Completing the dot product first gives `1/256`.

By default on Qwen3.8, [GatheredLinear](../python/nanosgl/model.py) gathers the input features
so each rank computes whole dot products for its own weight rows. A second
gather restores the hidden state for the residual. Both gathers turn
`[rank, token, feature]` into `[token, rank, feature]` before flattening.
The vocabulary projection already has the full input and needs just the
output gather. When ranks outnumber KV heads, adjacent ranks share a head.

Matrix shape matters too. On the tested GPU, changing the number of output
rows can change how cuBLAS groups additions. Reference mode temporarily pads the
projection to its original width. FLA prefill similarly needs the original
head count to choose its reduction. The extra heads cannot affect real
heads and never enter the state pool.

Even a single decode token can expose the difference. Its query has
24 heads with 256 values each. To normalize one head we average its
256 squared values. On two ranks PyTorch sees only 12 heads at once
and can add those same 256 values in a different order. For this mean,
[GemmaRMSNorm](../python/nanosgl/model.py) adds rows of zeros to restore
the original shape. Each real head still averages exactly 256 values.

When a smaller query changes how PyTorch splits attention over KV,
SDPA uses expanded batch views and keeps the first result. These choices
keep weights and caches sharded but spend extra compute and temporary memory.
The [query norm test](../tests/unit/test_qwen_model.py) splits a 24-head query
in half on one GPU and checks the two halves against a single normalization.

`server._receive_scheduler_messages` uses Gloo to distribute requests in order. Every tensor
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

Pipeline parallelism splits the model by depth. Each stage owns a contiguous
range of layers and their KV or recurrent state. This saves memory on each
GPU. The stages run in lockstep, so a forward pass still visits every stage.
For Qwen3.8 split across two ranks, each rank holds 32 layers.

```
stage 0: embed -> layers 0..31  -- send x, residual [T,H] -->
stage 1:          layers 32..63 -> norm -> lm_head -> sample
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

## How Inkling turns 24 layers into 48 steps

[Explore the loop and image patches](inkling-2-mini.html) · [Inspect the measured scores](parity/inkling.html)

Try a different way to spend compute on each token. [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json)
stores 24 decoder layers. It reuses the middle 12 three times before predicting
the next token. Start in [Inkling.forward](../python/nanosgl/inkling.py) and
follow one row. The processor has already placed a placeholder for each image
feature. Replacing these rows in the token embeddings gives one tensor with
shape `[1, tokens, 2304]`.

| Execution order | Layer weights | Cache indices | Input |
|---|---|---|---|
| Prefix | 0–5 | 0–5 | Text and image embeddings |
| First pass | 6–17 | 6–17 | Prefix output |
| Second pass | 6–17 | 24–35 | Prefix output and messages from pass one |
| Third pass | 6–17 | 36–47 | Prefix output and messages from pass two |
| Suffix | 18–23 | 18–23 | Third pass output |

**Why give layer 6 three cache indices?** At the first token, the second visit
can already see a message from the first pass. Its keys, values and convolution
inputs may therefore differ. At the second token, visit two must read what
visit two wrote for token one. Reusing slot 6 would mix two different histories.
`new_cache()` creates separate histories before any layer sees its first token.
The five sliding layers in each six-layer block attend to the latest 1,024
positions. The sixth attends to the full prefix. Each visit also tracks four
short convolution histories.

**What crosses passes?** Each group of six layers builds a residual block.
The next pass restarts at the prefix. A learned query reads the previous pass’s
blocks for each of four destinations, query, key, value and feed-forward input.
In `run_layers`, `message_input` returns those four vectors per token. Meanwhile
`cache_offset` changes where attention and convolution read and write. No model
weights are copied.

**Where do experts enter?** In [InklingMoE.route_tokens](../python/nanosgl/inkling_moe.py),
each token gets 128 sigmoid scores. A learned bias affects which eight experts
win. Mixing uses their original scores, normalized to sum to eight. For example,
a score of 0.6 and a score of 0.3 still give a 2-to-1 contribution ratio even if
the bias put the second expert first.

The [Transformers implementation](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py)
supplies the checkpoint conversion, processor, vision tower, individual decoder
blocks and expert matrix multiplications. nanosgl runs the loop, routes tokens,
owns the request’s cache, and samples the next token. Separate BF16 linear calls
per expert changed the France reply at generated token 12 even though the
router agreed. The [checkpoint test](../tests/README.md#inkling-checkpoint-comparison)
checks every output logit so a matching final answer cannot hide that drift.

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
| A bad logit outside the top five goes unnoticed | Checking only the chosen token can miss invalid values elsewhere in the vocabulary | `test_reject_nonfinite_logits_and_scores` |
| Two target scores match while the distribution changes | Comparing only the chosen token hides movement among the other likely tokens | `test_top_five_kl_detects_changes_without_exceeding_full_kl` |
| A score is counted twice or skipped at a chunk boundary | The last row of a chunk predicts the first token of the next chunk | `test_nanosgl_scores_each_prediction_once` |
| A burst of streams waits longer for its first tokens than its prompts need | The frontend tokenized the whole burst before the scheduler saw its first request | `test_a_burst_of_streams_reaches_the_scheduler_one_request_at_a_time` |
| After `LLM.generate` fails on a bad prompt, the next call returns another call's tokens | The prompts before the bad one were already queued | `test_offline_generation_reports_a_bad_prompt_after_the_others_finish` |
| A stream loses its last word at the token limit | Text held for an incomplete character was never flushed | `test_final_token_flushes_text_held_for_an_incomplete_character` |
| Generation runs past `<|endoftext|>` on Qwen3-MoE | Reading only `config.json` skips the extra stop token in `generation_config.json` | `test_stop_tokens_come_from_every_config` |
| KV sizing leaves too little activation memory at a short context | Warm-up ran one prompt of one context length, not a full batch of short ones | `test_warmup_covers_the_largest_batch_the_scheduler_can_form` |
| A checkpoint missing `up_proj` loads, leaving that half uninitialized | A duplicate `gate_proj` file balanced the element count | `test_weight_loading_fills_every_parameter_or_fails` |
| Batched `fi,trtllm` decode returns garbage or NaN after an unrelated allocation change | XQA keeps synchronization counters in a workspace that was allocated uninitialized | `test_trtllm_workspace_starts_with_zeroed_synchronization_counters` |
| TP=2 of a 30B MoE on one GPU finds no memory for KV | Each rank subtracted the whole device's usage from its share of the budget | `test_automatic_kv_sizing_shares_device_memory_once` |

## Validation workflow

Run `python -m pytest -q` for [unit tests](../tests/unit/README.md). Use [tests/smoke.py](../tests/smoke.py)
to exercise the scheduler on a GPU. For example, changing page size should
change where KV lives while preserving which rows each token can read.

### Compare one conversation

Run the [parity script](../tests/parity.py) on a GPU with room for the BF16
checkpoint. The two libraries load one at a time.

```bash
python tests/parity.py example candy --output-dir .parity/candy-run --full-kl
python tests/parity.py example candy --output-dir .parity/candy-run --reuse transformers nanosgl
```

The first command runs the same chat through Transformers and nanosgl. The
second compares the saved traces again. Look in `.parity/candy-run/candy/` for
the answers and scores. Read the comparison in this order.

1. **Did the engines see the same question?** Each library prepares the
   [conversation](../tests/replay/inputs.py) independently. Check the prompt
   token IDs first. For images and video, also compare the processed pixels,
   patch grids, token types, rotary positions and offset.
2. **Did the engines score the same tokens?** For a prompt of length `P` and
   a reply of length `R`, greedy generation gives `P + R − 1` predictions.
   The first token has no predecessor. The last prompt row predicts the
   first generated token, so prefill accounts for `P` scores. Decode accounts
   for `R − 1`, including the stop token when the reply has multiple tokens.
   At every position, compare the target log-probability and the five most
   likely token IDs and their log-probabilities before sampling.
   `--full-kl` also checks every other vocabulary column, then discards the
   temporary scores and keeps the row counts and KL metrics.
3. **Did the engines return the same reply?** Check all generated IDs,
   including reasoning and EOS, then the length, stop reason and final answer.
   A matching answer can hide a different sequence of predictions. Both
   engines can also agree on a wrong answer, so check accuracy separately.

### What changes when sampling?

```bash
python tests/parity.py --temperature 1 --full-kl
```

The runner uses five seeds and reports the mean and range of reasoning
tokens per question in `reasoning.md`. It counts generated tokens before
`</think>` and marks unfinished thoughts separately. An engine can produce
the right answer with far more reasoning, which costs more decode steps.

A seed controls a library's random draws. Different samplers can choose
different tokens even from the same probabilities. After the first different
token, the engines are answering different histories. Comparing their next
log-probabilities directly would mix up two effects.

For Qwen3.8 reference mode and Inkling,
[`sample_with_torch`](../python/nanosgl/engine.py) keeps ties at
the top-k cutoff. It sorts scores, excludes the low-probability tail for
top-p, then moves the mask back to vocabulary order before calling
`torch.multinomial`. For a single sample, [PyTorch](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/Distributions.cpp)
draws an independent exponential value `E` for each token and picks the
largest `probability / E`. Returning to token-ID order gives each token the
same draw as in Transformers when both random generators start at the same
point. A partial prefill chunk takes no draw. In a batch, other requests
consume draws from the same generator, so changing the batch can still change
a seeded reply. The [batch tests](../tests/README.md#batch-parity) compare
identical batch layouts separately from the single-request runs.

The [runner](../tests/replay/runner.py) keeps both independent replies. If
their IDs differ, it also runs nanosgl on the generated Transformers tokens
to measure scores on the same history. That separate pass cannot change
either answer. Five questions have a fixed answer. The KV explanation can
be worded many ways and is excluded from exact-answer accuracy.

The [parity guide](parity/README.md) covers all six inputs and the scope of
each measurement. A single-request result leaves batching, tensor and pipeline
parallelism, alternate attention kernels and other hardware to test separately.

Benchmark scripts are separate from CPU tests. See
[benchmark/README.md](../benchmark/README.md) for timing definitions and optional
dependencies. Keep numerical validation and speed measurements together when
changing a kernel.

Further reading:
[RadixAttention](https://lmsys.org/blog/2024-01-17-sglang/),
[Sarathi-Serve](https://arxiv.org/abs/2403.02310),
[FlashInfer attention APIs](https://docs.flashinfer.ai/api/attention.html), and
[CUDA graphs](https://pytorch.org/docs/stable/notes/cuda.html#cuda-graphs).
