# Qwen/Qwen3-0.6B · greedy · thinking

BF16 · c1899de289a04d12100db370d81485cdf75e47ca · Transformers vs nanosgl serving

Scores include EOS. Log-probability errors are absolute differences in nats.
When free replies differ, scores use a separate replay of the Transformers tokens.
Greedy scores cover the whole prompt after the first token and all generated tokens.

| Input | Seed | Exact log-probabilities | Max prefill | Max decode | Exact top 5 | Within historical score bounds | Same generated IDs | Same answer |
|---|---:|---:|---:|---:|---:|---|---|---|
| france | – | 2/104 | 0.5937462 | 0.1163831 | 0 | False | False | True |
| kv-cache | – | 3/246 | 0.625 | 0.1299691 | 0 | True | False | False |

## Full vocabulary

Exact rows require every vocabulary log probability to agree. KL is measured in nats.

| Input | Seed | Exact vocabulary rows | Mean KL | Max KL |
|---|---:|---:|---:|---:|
| france | – | 0/104 | 0.001769981 | 0.03030806 |
| kv-cache | – | 0/246 | 0.001070824 | 0.0127856 |

## Exact answers

The KV explanation is open ended and excluded from accuracy.
- transformers answered 1/1 correctly.
- nanosgl answered 1/1 correctly.

## Independent replies

### france

**transformers** · 66 tokens · eos

Paris

**nanosgl** · 76 tokens · eos

Paris

### kv-cache

**transformers** · 231 tokens · eos

KV caching is a technique that stores frequently accessed data in a cache to improve performance by reducing the number of requests to the server.

**nanosgl** · 190 tokens · eos

KV caching stores frequently accessed key-value pairs in a cache to reduce the number of requests to the database, improving performance by leveraging cached data.
