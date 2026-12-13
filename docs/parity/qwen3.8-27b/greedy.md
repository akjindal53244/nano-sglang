# Qwen/Qwen3.8-27B · greedy · xhigh

BF16 · 37561816e66b5b9153b1b64c10968c18c1e6f4a0 · Transformers vs nanosgl

Scores include EOS. Log-probability errors are absolute differences in nats.
Greedy scores cover the whole prompt after the first token and all generated tokens.

| Input | Seed | Exact log-probabilities | Max prefill | Max decode | Exact top 5 | Same generated IDs | Same answer |
|---|---:|---:|---:|---:|---:|---|---|
| france | – | 111/111 | 0 | 0 | 111 | True | True |
| kv-cache | – | 115/115 | 0 | 0 | 115 | True | True |
| financial-report | – | 10140/10140 | 0 | 0 | 10140 | True | True |
| mallard | – | 931/931 | 0 | 0 | 931 | True | True |
| PIA26811 | – | 10664/10664 | 0 | 0 | 10664 | True | True |
| candy | – | 12030/12030 | 0 | 0 | 12030 | True | True |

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

### financial-report

**transformers** · 189 tokens · eos

108000

**nanosgl** · 189 tokens · eos

108000

### mallard

**transformers** · 76 tokens · eos

Yellow

**nanosgl** · 76 tokens · eos

Yellow

### PIA26811

**transformers** · 1059 tokens · eos

DOWN

**nanosgl** · 1059 tokens · eos

DOWN

### candy

**transformers** · 119 tokens · eos

Turtle

**nanosgl** · 119 tokens · eos

Turtle
