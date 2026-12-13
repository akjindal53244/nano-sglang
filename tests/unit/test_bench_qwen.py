"""Check the latency and token accounting without a GPU or a checkpoint."""

import pytest

from benchmark.offline import bench_qwen


@pytest.mark.parametrize("eos", [248046, 248044])
def test_remove_only_stopping_token_and_batch_padding(eos):
    assert bench_qwen.before_eos([10, 20, eos, 248044, 248044]) == [10, 20]
    assert bench_qwen.before_eos([eos]) == []
    assert bench_qwen.before_eos([10, 20]) == [10, 20]


def test_paired_decode_time_and_useful_tokens(monkeypatch):
    # First-token times [1, 11, 4], batch times [11, 12, 9]. The paired
    # differences have median 5 s, while subtracting the medians gives 7 s.
    clock = iter([0, 1, 1, 12, 12, 23, 23, 35, 35, 39, 39, 48])
    monkeypatch.setattr(bench_qwen.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(bench_qwen.time, "perf_counter", lambda: next(clock))
    budgets = []

    def generate(conversations, max_tokens):
        budgets.append(max_tokens)
        # Second row stops on its second step. Both APIs now omit stopping EOS.
        return [[10, 11, 12, 13][:max_tokens], [20]]

    result = bench_qwen.measure_batch(generate, [[], []], max_new_tokens=4, repeats=3)
    assert budgets == [4, 1, 4, 1, 4, 1, 4]  # Warm-up is outside the timer.
    assert result["one_token_ms"] == 4000
    assert result["elapsed_seconds"] == 11
    assert result["generated_tokens"] == 6
    assert result["tokens_per_second"] == 6 / 11
    assert result["decode_ms_per_step"] == 5000 / 3
    assert result["decode_tokens_per_second"] == 4 / 5
    assert result["decode_tokens_per_second_per_request"] == 2 / 5


def test_no_decode_rate_if_all_rows_stop_immediately(monkeypatch):
    monkeypatch.setattr(bench_qwen.torch.cuda, "synchronize", lambda: None)
    result = bench_qwen.measure_batch(lambda *_: [[]], [[]], max_new_tokens=4, repeats=1)
    assert result["generated_tokens"] == 1
    assert result["decode_ms_per_step"] is None
    assert result["decode_tokens_per_second"] is None


def test_reports_each_different_reply_even_for_equal_lengths():
    report = bench_qwen.compare_batches(
        {"token_ids": [[1], [1], [1]], "tokens_per_second": 120},
        {"token_ids": [[1], [2], [1, 2]], "tokens_per_second": 90},
    )
    assert report["matching_replies"] == 1
    assert report["mismatched_rows"] == [1, 2]
    assert report["throughput_ratio"] == 0.75


@pytest.mark.parametrize(("size", "tokens"), [(1, 4), (2, 3)])
def test_warmup_rejects_split_or_clipped_batches(size, tokens):
    from types import SimpleNamespace

    model = bench_qwen.torch.nn.Identity()
    request = SimpleNamespace(sampling_params=SimpleNamespace(max_tokens=tokens))
    batch = SimpleNamespace(size=size, requests=[request] * size)
    with pytest.raises(ValueError, match="Batch split or output clipped"):
        bench_qwen.measure_batch(lambda *_: model(batch), [[], []], 4, 1, model)
    # No observer remains on subsequent forwards.
    assert model(batch) is batch
