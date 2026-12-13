# Qwen/Qwen3.8-27B · greedy · xhigh

BF16 · 37561816e66b5b9153b1b64c10968c18c1e6f4a0 · Transformers vs nanosgl reference

Scores include EOS. Log-probability errors are absolute differences in nats.
When free replies differ, scores use a separate replay of the Transformers tokens.
Greedy scores cover the whole prompt after the first token and all generated tokens.

| Input | Seed | Exact log-probabilities | Max prefill | Max decode | Exact top 5 | Within historical score bounds | Same generated IDs | Same answer |
|---|---:|---:|---:|---:|---:|---|---|---|
| france | – | 111/111 | 0 | 0 | 111 | True | True | True |
| kv-cache | – | 115/115 | 0 | 0 | 115 | True | True | True |
| alice | – | 15364/15364 | 0 | 0 | 15364 | True | True | True |
| mallard | – | 931/931 | 0 | 0 | 931 | True | True | True |
| border-collie | – | 9057/9057 | 0 | 0 | 9057 | True | True | True |
| candy | – | 12030/12030 | 0 | 0 | 12030 | True | True | True |

## Full vocabulary

Exact rows require every vocabulary log probability to agree. KL is measured in nats.

| Input | Seed | Exact vocabulary rows | Mean KL | Max KL |
|---|---:|---:|---:|---:|
| france | – | 111/111 | 0 | 0 |
| kv-cache | – | 115/115 | 0 | 0 |
| alice | – | 15364/15364 | 0 | 0 |
| mallard | – | 931/931 | 0 | 0 |
| border-collie | – | 9057/9057 | 0 | 0 |
| candy | – | 12030/12030 | 0 | 0 |

## Exact answers

The KV explanation is open ended and excluded from accuracy.
- transformers answered 5/5 correctly.
- nanosgl answered 5/5 correctly.

## Independent replies

### france

**transformers** · 33 tokens · eos

Paris

**nanosgl** · 33 tokens · eos

Paris

### kv-cache

**transformers** · 56 tokens · eos

KV caching stores the previously computed key and value vectors for each token so a transformer can reuse them instead of recomputing them when generating new tokens.

**nanosgl** · 56 tokens · eos

KV caching stores the previously computed key and value vectors for each token so a transformer can reuse them instead of recomputing them when generating new tokens.

### alice

**transformers** · 203 tokens · eos

7

**nanosgl** · 203 tokens · eos

7

### mallard

**transformers** · 76 tokens · eos

Yellow

**nanosgl** · 76 tokens · eos

Yellow

### border-collie

**transformers** · 103 tokens · eos

TOWARD

**nanosgl** · 103 tokens · eos

TOWARD

### candy

**transformers** · 119 tokens · eos

Turtle

**nanosgl** · 119 tokens · eos

Turtle
