# Focused checks

Use the [root environment](../../README.md#run-it) and run from the repository root.
The tiny checkpoint in [conftest.py](../conftest.py) is built locally. No 27B
weights are needed for these commands.

| Change | Command |
|---|---|
| Checkpoint layout and tensor sharding | `python -m pytest -q tests/unit/test_model.py tests/unit/test_qwen_config.py` |
| [Inkling](../../README.md#install-inkling-support) routing, loop caches and image tokens | `python -m pytest -q tests/unit/test_inkling*.py` |
| Hybrid decoder logits across prompt chunks and decode | `python -m pytest -q tests/unit/test_qwen_model.py` |
| Delta rule, convolution history and padded graph slots | `python -m pytest -q tests/unit/test_gdn.py` |
| Cache eviction, overlap and cancellation | `python -m pytest -q tests/unit/test_kvcache.py tests/unit/test_scheduler.py tests/unit/test_traffic.py` |
| Memory sizing, attention and sampling | `python -m pytest -q tests/unit/test_engine.py` |
| Media and HTTP requests | `python -m pytest -q tests/unit/test_media.py tests/unit/test_server.py` |
| Score alignment, saved traces and report integrity | `python -m pytest -q tests/unit/test_parity.py tests/unit/test_parity_runner.py tests/unit/test_batch_parity.py` |

For the [processor comparison](../../docs/parity/README.md#check-the-inputs-without-loading-model-weights),
point `NANOSGL_QWEN_PATH` at your local Qwen snapshot. Gloo tests use two or
four CPU processes and need loopback sockets. The `-rs` flag prints skip reasons.

```bash
export NANOSGL_QWEN_PATH="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
python -m pytest -q -rs tests/unit/test_qwen_model.py tests/unit/test_media.py tests/unit/test_server.py
```

Once the focused checks pass, run the [GPU smoke and parity tests](../README.md).
