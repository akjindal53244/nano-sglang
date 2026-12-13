# Qwen/Qwen3.8-27B · sampling · xhigh

BF16 · 37561816e66b5b9153b1b64c10968c18c1e6f4a0 · Transformers vs nanosgl

Scores include EOS. Log-probability errors are absolute differences in nats.
Scores cover the generated tokens on Transformers histories. Answers come from independent samples.

| Input | Seed | Exact log-probabilities | Max prefill | Max decode | Exact top 5 | Same generated IDs | Same answer |
|---|---:|---:|---:|---:|---:|---|---|
| france | 42 | 200/200 | 0 | 0 | 200 | False | True |
| kv-cache | 42 | 63/63 | 0 | 0 | 63 | False | False |
| financial-report | 42 | 191/191 | 0 | 0 | 191 | False | True |
| mallard | 42 | 60/60 | 0 | 0 | 60 | False | True |
| PIA26811 | 42 | 398/398 | 0 | 0 | 398 | False | True |
| candy | 42 | 155/155 | 0 | 0 | 155 | False | True |
| france | 123 | 37/37 | 0 | 0 | 37 | False | True |
| kv-cache | 123 | 60/60 | 0 | 0 | 60 | False | False |
| financial-report | 123 | 187/187 | 0 | 0 | 187 | False | True |
| mallard | 123 | 59/59 | 0 | 0 | 59 | False | True |
| PIA26811 | 123 | 184/184 | 0 | 0 | 184 | False | True |
| candy | 123 | 121/121 | 0 | 0 | 121 | False | True |
| france | 456 | 139/139 | 0 | 0 | 139 | False | True |
| kv-cache | 456 | 55/55 | 0 | 0 | 55 | False | False |
| financial-report | 456 | 194/194 | 0 | 0 | 194 | False | True |
| mallard | 456 | 76/76 | 0 | 0 | 76 | False | True |
| PIA26811 | 456 | 710/710 | 0 | 0 | 710 | False | True |
| candy | 456 | 148/148 | 0 | 0 | 148 | False | True |
| france | 789 | 35/35 | 0 | 0 | 35 | False | True |
| kv-cache | 789 | 99/99 | 0 | 0 | 99 | False | False |
| financial-report | 789 | 171/171 | 0 | 0 | 171 | False | True |
| mallard | 789 | 64/64 | 0 | 0 | 64 | False | True |
| PIA26811 | 789 | 574/574 | 0 | 0 | 574 | False | True |
| candy | 789 | 138/138 | 0 | 0 | 138 | False | True |
| france | 1024 | 38/38 | 0 | 0 | 38 | False | True |
| kv-cache | 1024 | 103/103 | 0 | 0 | 103 | False | False |
| financial-report | 1024 | 188/188 | 0 | 0 | 188 | False | True |
| mallard | 1024 | 58/58 | 0 | 0 | 58 | False | True |
| PIA26811 | 1024 | 683/683 | 0 | 0 | 683 | False | True |
| candy | 1024 | 194/194 | 0 | 0 | 194 | False | True |

## Exact answers

The KV explanation is open ended and excluded from accuracy.
- transformers answered 25/25 correctly.
- nanosgl answered 25/25 correctly.

## Independent replies

### france · seed 42

**transformers** · 200 tokens · eos

Paris

**nanosgl** · 39 tokens · eos

Paris

### kv-cache · seed 42

**transformers** · 63 tokens · eos

KV caching stores the key and value tensors computed from earlier tokens so a transformer can reuse them instead of recomputing attention for all previous tokens.

**nanosgl** · 99 tokens · eos

KV caching stores the previously computed key and value vectors for earlier tokens during decoding, so the model doesn’t need to recompute them for each new token.

### financial-report · seed 42

**transformers** · 191 tokens · eos

108000

**nanosgl** · 215 tokens · eos

108000

### mallard · seed 42

**transformers** · 60 tokens · eos

Yellow

**nanosgl** · 77 tokens · eos

Yellow

### PIA26811 · seed 42

**transformers** · 398 tokens · eos

DOWN

**nanosgl** · 977 tokens · eos

DOWN

### candy · seed 42

**transformers** · 155 tokens · eos

Turtle

**nanosgl** · 162 tokens · eos

Turtle

### france · seed 123

**transformers** · 37 tokens · eos

Paris

**nanosgl** · 34 tokens · eos

Paris

### kv-cache · seed 123

**transformers** · 60 tokens · eos

KV caching stores previously computed key and value tensors for tokens in a transformer, allowing future attention computations to reuse them instead of recomputing from scratch.

**nanosgl** · 77 tokens · eos

KV caching stores the previously computed key and value tensors from attention layers, so when generating new tokens the model only computes attention for the new token instead of reprocessing the entire sequence.

### financial-report · seed 123

**transformers** · 187 tokens · eos

108000

**nanosgl** · 195 tokens · eos

108000

### mallard · seed 123

**transformers** · 59 tokens · eos

Yellow

**nanosgl** · 73 tokens · eos

Yellow

### PIA26811 · seed 123

**transformers** · 184 tokens · eos

DOWN

**nanosgl** · 552 tokens · eos

DOWN

### candy · seed 123

**transformers** · 121 tokens · eos

Turtle

**nanosgl** · 97 tokens · eos

Turtle

### france · seed 456

**transformers** · 139 tokens · eos

Paris

**nanosgl** · 185 tokens · eos

Paris

### kv-cache · seed 456

**transformers** · 55 tokens · eos

KV caching stores the attention keys and values computed for previous tokens so new tokens don’t have to recompute them, speeding up autoregressive text generation.

**nanosgl** · 61 tokens · eos

KV caching stores the previously computed key and value vectors for each token so that, when generating new tokens, the model doesn’t need to recompute them for the entire context.

### financial-report · seed 456

**transformers** · 194 tokens · eos

108000

**nanosgl** · 195 tokens · eos

108000

### mallard · seed 456

**transformers** · 76 tokens · eos

Yellow

**nanosgl** · 65 tokens · eos

Yellow

### PIA26811 · seed 456

**transformers** · 710 tokens · eos

DOWN

**nanosgl** · 1674 tokens · eos

DOWN

### candy · seed 456

**transformers** · 148 tokens · eos

Turtle

**nanosgl** · 93 tokens · eos

Turtle

### france · seed 789

**transformers** · 35 tokens · eos

Paris

**nanosgl** · 40 tokens · eos

Paris

### kv-cache · seed 789

**transformers** · 99 tokens · eos

KV caching stores previously computed key and value vectors for generated tokens so the model only computes attention for the new token instead of recomputing the entire sequence each step.

**nanosgl** · 55 tokens · eos

KV caching stores the attention keys and values from previous tokens so a large language model doesn’t need to recompute them when generating new tokens.

### financial-report · seed 789

**transformers** · 171 tokens · eos

108000

**nanosgl** · 138 tokens · eos

108000

### mallard · seed 789

**transformers** · 64 tokens · eos

Yellow

**nanosgl** · 94 tokens · eos

Yellow

### PIA26811 · seed 789

**transformers** · 574 tokens · eos

DOWN

**nanosgl** · 898 tokens · eos

DOWN

### candy · seed 789

**transformers** · 138 tokens · eos

Turtle

**nanosgl** · 140 tokens · eos

Turtle

### france · seed 1024

**transformers** · 38 tokens · eos

Paris

**nanosgl** · 160 tokens · eos

Paris

### kv-cache · seed 1024

**transformers** · 103 tokens · eos

KV caching stores the key and value vectors already computed for previous tokens, so each new token only needs to compute attention with them instead of recomputing the entire context.

**nanosgl** · 60 tokens · eos

KV caching stores previously computed key and value vectors during transformer decoding so new tokens only need to compute attention for the latest token, reducing repeated work and speeding up inference.

### financial-report · seed 1024

**transformers** · 188 tokens · eos

108000

**nanosgl** · 189 tokens · eos

108000

### mallard · seed 1024

**transformers** · 58 tokens · eos

Yellow

**nanosgl** · 77 tokens · eos

Yellow

### PIA26811 · seed 1024

**transformers** · 683 tokens · eos

DOWN

**nanosgl** · 454 tokens · eos

DOWN

### candy · seed 1024

**transformers** · 194 tokens · eos

Turtle

**nanosgl** · 172 tokens · eos

Turtle
