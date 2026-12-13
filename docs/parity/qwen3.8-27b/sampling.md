# Qwen/Qwen3.8-27B · sampling · xhigh

BF16 · 37561816e66b5b9153b1b64c10968c18c1e6f4a0 · Transformers vs nanosgl reference

Scores include EOS. Log-probability errors are absolute differences in nats.
When free replies differ, scores use a separate replay of the Transformers tokens.
Scores cover the generated tokens on Transformers histories. Answers come from independent samples.

| Input | Seed | Exact log-probabilities | Max prefill | Max decode | Exact top 5 | Within historical score bounds | Same generated IDs | Same answer |
|---|---:|---:|---:|---:|---:|---|---|---|
| france | 42 | 200/200 | 0 | 0 | 200 | True | True | True |
| kv-cache | 42 | 63/63 | 0 | 0 | 63 | True | True | True |
| alice | 42 | 165/165 | 0 | 0 | 165 | True | True | True |
| mallard | 42 | 60/60 | 0 | 0 | 60 | True | True | True |
| border-collie | 42 | 126/126 | 0 | 0 | 126 | True | True | True |
| candy | 42 | 155/155 | 0 | 0 | 155 | True | True | True |
| france | 123 | 37/37 | 0 | 0 | 37 | True | True | True |
| kv-cache | 123 | 60/60 | 0 | 0 | 60 | True | True | True |
| alice | 123 | 261/261 | 0 | 0 | 261 | True | True | True |
| mallard | 123 | 59/59 | 0 | 0 | 59 | True | True | True |
| border-collie | 123 | 122/122 | 0 | 0 | 122 | True | True | True |
| candy | 123 | 121/121 | 0 | 0 | 121 | True | True | True |
| france | 456 | 139/139 | 0 | 0 | 139 | True | True | True |
| kv-cache | 456 | 55/55 | 0 | 0 | 55 | True | True | True |
| alice | 456 | 218/218 | 0 | 0 | 218 | True | True | True |
| mallard | 456 | 76/76 | 0 | 0 | 76 | True | True | True |
| border-collie | 456 | 89/89 | 0 | 0 | 89 | True | True | True |
| candy | 456 | 148/148 | 0 | 0 | 148 | True | True | True |
| france | 789 | 35/35 | 0 | 0 | 35 | True | True | True |
| kv-cache | 789 | 99/99 | 0 | 0 | 99 | True | True | True |
| alice | 789 | 201/201 | 0 | 0 | 201 | True | True | True |
| mallard | 789 | 64/64 | 0 | 0 | 64 | True | True | True |
| border-collie | 789 | 104/104 | 0 | 0 | 104 | True | True | True |
| candy | 789 | 138/138 | 0 | 0 | 138 | True | True | True |
| france | 1024 | 38/38 | 0 | 0 | 38 | True | True | True |
| kv-cache | 1024 | 103/103 | 0 | 0 | 103 | True | True | True |
| alice | 1024 | 251/251 | 0 | 0 | 251 | True | True | True |
| mallard | 1024 | 58/58 | 0 | 0 | 58 | True | True | True |
| border-collie | 1024 | 115/115 | 0 | 0 | 115 | True | True | True |
| candy | 1024 | 194/194 | 0 | 0 | 194 | True | True | True |

## Full vocabulary

Exact rows require every vocabulary log probability to agree. KL is measured in nats.

| Input | Seed | Exact vocabulary rows | Mean KL | Max KL |
|---|---:|---:|---:|---:|
| france | 42 | 200/200 | 0 | 0 |
| kv-cache | 42 | 63/63 | 0 | 0 |
| alice | 42 | 165/165 | 0 | 0 |
| mallard | 42 | 60/60 | 0 | 0 |
| border-collie | 42 | 126/126 | 0 | 0 |
| candy | 42 | 155/155 | 0 | 0 |
| france | 123 | 37/37 | 0 | 0 |
| kv-cache | 123 | 60/60 | 0 | 0 |
| alice | 123 | 261/261 | 0 | 0 |
| mallard | 123 | 59/59 | 0 | 0 |
| border-collie | 123 | 122/122 | 0 | 0 |
| candy | 123 | 121/121 | 0 | 0 |
| france | 456 | 139/139 | 0 | 0 |
| kv-cache | 456 | 55/55 | 0 | 0 |
| alice | 456 | 218/218 | 0 | 0 |
| mallard | 456 | 76/76 | 0 | 0 |
| border-collie | 456 | 89/89 | 0 | 0 |
| candy | 456 | 148/148 | 0 | 0 |
| france | 789 | 35/35 | 0 | 0 |
| kv-cache | 789 | 99/99 | 0 | 0 |
| alice | 789 | 201/201 | 0 | 0 |
| mallard | 789 | 64/64 | 0 | 0 |
| border-collie | 789 | 104/104 | 0 | 0 |
| candy | 789 | 138/138 | 0 | 0 |
| france | 1024 | 38/38 | 0 | 0 |
| kv-cache | 1024 | 103/103 | 0 | 0 |
| alice | 1024 | 251/251 | 0 | 0 |
| mallard | 1024 | 58/58 | 0 | 0 |
| border-collie | 1024 | 115/115 | 0 | 0 |
| candy | 1024 | 194/194 | 0 | 0 |

## Exact answers

The KV explanation is open ended and excluded from accuracy.
- transformers answered 25/25 correctly.
- nanosgl answered 25/25 correctly.

## Independent replies

### france · seed 42

**transformers** · 200 tokens · eos

Paris

**nanosgl** · 200 tokens · eos

Paris

### kv-cache · seed 42

**transformers** · 63 tokens · eos

KV caching stores the key and value tensors computed from earlier tokens so a transformer can reuse them instead of recomputing attention for all previous tokens.

**nanosgl** · 63 tokens · eos

KV caching stores the key and value tensors computed from earlier tokens so a transformer can reuse them instead of recomputing attention for all previous tokens.

### alice · seed 42

**transformers** · 165 tokens · eos

7

**nanosgl** · 165 tokens · eos

7

### mallard · seed 42

**transformers** · 60 tokens · eos

Yellow

**nanosgl** · 60 tokens · eos

Yellow

### border-collie · seed 42

**transformers** · 126 tokens · eos

TOWARD

**nanosgl** · 126 tokens · eos

TOWARD

### candy · seed 42

**transformers** · 155 tokens · eos

Turtle

**nanosgl** · 155 tokens · eos

Turtle

### france · seed 123

**transformers** · 37 tokens · eos

Paris

**nanosgl** · 37 tokens · eos

Paris

### kv-cache · seed 123

**transformers** · 60 tokens · eos

KV caching stores previously computed key and value tensors for tokens in a transformer, allowing future attention computations to reuse them instead of recomputing from scratch.

**nanosgl** · 60 tokens · eos

KV caching stores previously computed key and value tensors for tokens in a transformer, allowing future attention computations to reuse them instead of recomputing from scratch.

### alice · seed 123

**transformers** · 261 tokens · eos

7

**nanosgl** · 261 tokens · eos

7

### mallard · seed 123

**transformers** · 59 tokens · eos

Yellow

**nanosgl** · 59 tokens · eos

Yellow

### border-collie · seed 123

**transformers** · 122 tokens · eos

TOWARD

**nanosgl** · 122 tokens · eos

TOWARD

### candy · seed 123

**transformers** · 121 tokens · eos

Turtle

**nanosgl** · 121 tokens · eos

Turtle

### france · seed 456

**transformers** · 139 tokens · eos

Paris

**nanosgl** · 139 tokens · eos

Paris

### kv-cache · seed 456

**transformers** · 55 tokens · eos

KV caching stores the attention keys and values computed for previous tokens so new tokens don’t have to recompute them, speeding up autoregressive text generation.

**nanosgl** · 55 tokens · eos

KV caching stores the attention keys and values computed for previous tokens so new tokens don’t have to recompute them, speeding up autoregressive text generation.

### alice · seed 456

**transformers** · 218 tokens · eos

7

**nanosgl** · 218 tokens · eos

7

### mallard · seed 456

**transformers** · 76 tokens · eos

Yellow

**nanosgl** · 76 tokens · eos

Yellow

### border-collie · seed 456

**transformers** · 89 tokens · eos

TOWARD

**nanosgl** · 89 tokens · eos

TOWARD

### candy · seed 456

**transformers** · 148 tokens · eos

Turtle

**nanosgl** · 148 tokens · eos

Turtle

### france · seed 789

**transformers** · 35 tokens · eos

Paris

**nanosgl** · 35 tokens · eos

Paris

### kv-cache · seed 789

**transformers** · 99 tokens · eos

KV caching stores previously computed key and value vectors for generated tokens so the model only computes attention for the new token instead of recomputing the entire sequence each step.

**nanosgl** · 99 tokens · eos

KV caching stores previously computed key and value vectors for generated tokens so the model only computes attention for the new token instead of recomputing the entire sequence each step.

### alice · seed 789

**transformers** · 201 tokens · eos

7

**nanosgl** · 201 tokens · eos

7

### mallard · seed 789

**transformers** · 64 tokens · eos

Yellow

**nanosgl** · 64 tokens · eos

Yellow

### border-collie · seed 789

**transformers** · 104 tokens · eos

TOWARD

**nanosgl** · 104 tokens · eos

TOWARD

### candy · seed 789

**transformers** · 138 tokens · eos

Turtle

**nanosgl** · 138 tokens · eos

Turtle

### france · seed 1024

**transformers** · 38 tokens · eos

Paris

**nanosgl** · 38 tokens · eos

Paris

### kv-cache · seed 1024

**transformers** · 103 tokens · eos

KV caching stores the key and value vectors already computed for previous tokens, so each new token only needs to compute attention with them instead of recomputing the entire context.

**nanosgl** · 103 tokens · eos

KV caching stores the key and value vectors already computed for previous tokens, so each new token only needs to compute attention with them instead of recomputing the entire context.

### alice · seed 1024

**transformers** · 251 tokens · eos

7

**nanosgl** · 251 tokens · eos

7

### mallard · seed 1024

**transformers** · 58 tokens · eos

Yellow

**nanosgl** · 58 tokens · eos

Yellow

### border-collie · seed 1024

**transformers** · 115 tokens · eos

TOWARD

**nanosgl** · 115 tokens · eos

TOWARD

### candy · seed 1024

**transformers** · 194 tokens · eos

Turtle

**nanosgl** · 194 tokens · eos

Turtle
