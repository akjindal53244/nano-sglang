"""CPU checks for token scoring, distribution comparisons and the generation hooks."""

import math
from types import SimpleNamespace

import pytest
import torch
from nanosgl import engine, model
from nanosgl.core import Batch, Request
from nanosgl.media import MediaPrompt

from tests import smoke
from tests.replay import runner, scores
from tests.replay.inputs import prepare_generation_request

TOKEN_IDS = [1, 2, 3, 4, 5]
LOGPROBS = [-1, -2, -3, -4, -5]


@pytest.mark.parametrize("nonfinite", [math.nan, math.inf, -math.inf])
def test_reject_nonfinite_logits_and_scores(nonfinite):
    """Even an unselected token contributes to the softmax denominator."""
    with pytest.raises(ValueError, match="Nonfinite raw logits"):
        scores.record_token_scores(
            torch.tensor([[*LOGPROBS, nonfinite]]), torch.tensor([1]), [], []
        )
    with pytest.raises(ValueError, match="Nonfinite"):
        scores.summarize_scores({"logprobs": [-1]}, {"logprobs": [nonfinite]}, prefill=1)


def test_prompt_scoring_in_tiles_keeps_all_targets(monkeypatch):
    """The last small tile still includes a target outside the top five."""
    logits = torch.arange(18).view(3, 6).bfloat16()
    targets = torch.tensor([5, 2, 0])
    monkeypatch.setattr(scores, "SCORE_TILE_ROWS", 2)
    actual, top_five = [], []
    scores.score_prompt_tokens(torch.nn.Identity(), logits, targets, actual, top_five)
    expected = logits.float().log_softmax(-1)
    assert actual == expected[range(3), targets].tolist()
    values, token_ids = expected.topk(5)
    assert top_five == list(zip(token_ids.tolist(), values.tolist(), strict=True))
    scores.validate_token_scores(targets.tolist(), actual, top_five)


@pytest.mark.parametrize(
    "target,score,token_ids,logprobs",
    [
        (1, -1, TOKEN_IDS[:-1], LOGPROBS[:-1]),
        (1, -1, [1, 2, 3, 3, 5], LOGPROBS),
        (1, -1, TOKEN_IDS, [-1, -3, -2, -4, -5]),
        (1, 0.5, TOKEN_IDS, [0.5, -2, -3, -4, -5]),
        (1, math.nan, TOKEN_IDS, LOGPROBS),
        (1, -1, TOKEN_IDS, [-1, -2, -3, -4, -math.inf]),
        (1, -2, TOKEN_IDS, LOGPROBS),
        (6, -4, TOKEN_IDS, LOGPROBS),
    ],
    ids=["short", "duplicate", "unsorted", "positive", "nan", "inf", "shifted", "unlisted"],
)
def test_reject_invalid_scores_and_misaligned_targets(target, score, token_ids, logprobs):
    with pytest.raises(ValueError):
        scores.validate_token_scores([target], [score], [(token_ids, logprobs)])


def test_require_one_score_and_one_top_five_row_per_target():
    row = (TOKEN_IDS, LOGPROBS)
    with pytest.raises(ValueError):
        scores.record_token_scores(torch.zeros(2, 5), torch.tensor([1]), [], [])
    reference = {"logprobs": [-1], "top5": [row]}
    with pytest.raises(ValueError):
        scores.summarize_scores(reference, {"logprobs": [-1, -2], "top5": [row]}, prefill=1)
    with pytest.raises(ValueError):
        scores.summarize_scores(reference, {"logprobs": [-1], "top5": []}, prefill=1)
    with pytest.raises(ValueError):
        scores.summarize_scores({"logprobs": [-1], "top5": []}, reference, prefill=1)


def test_flip_size_counts_both_sides_of_a_ranking_change():
    reference = ([2, 6, 7, 8, 9], [-1, -1.02, -3, -4, -5])
    near_tie = ([6, 2, 7, 8, 9], [-0.99, -1, -3, -4, -5])
    metrics = scores.compare_top_predictions([reference, reference], [near_tie, reference])
    assert metrics["same_top"] == 0.5
    assert metrics["flip_max"] == pytest.approx(0.01 + 0.02)
    # Token 99 scores at most -5 in the reference, so the flip costs at least 4.5.
    unlisted = ([99, 2, 6, 7, 8], [-0.5, -1, -2, -3, -4])
    assert scores.compare_top_predictions([reference], [unlisted])["flip_max"] == 4.5


def test_disjoint_top_five_has_no_error_estimate():
    tied = [-2.0] * 5
    metrics = scores.compare_top_predictions([(TOKEN_IDS, tied)], [([6, 7, 8, 9, 10], tied)])
    assert metrics["top5_shared"] == metrics["flip_max"] == 0
    assert metrics["top5_mean"] is metrics["top5_max"] is None


def compute_full_kl(reference, candidate):
    return sum(p * math.log(p / q) for p, q in zip(reference, candidate, strict=True))


@pytest.mark.parametrize(
    "reference,candidate",
    [
        (
            [0.4, 0.3, 0.1, 0.08, 0.06, 0.03, 0.02, 0.01],
            [0.5, 0.35, 0.06, 0.04, 0.02, 0.015, 0.01, 0.005],
        ),
        ([0.5, 0.001, *[0.499 / 39] * 39], [0.5, 0.4, *[0.1 / 39] * 39]),
        ([0.5, 0.4, *[0.1 / 39] * 39], [0.5, 0.001, *[0.499 / 39] * 39]),
        ([0.19] * 5 + [0.008] * 5 + [0.006, 0.004], [0.008] * 5 + [0.19] * 5 + [0.006, 0.004]),
        # An unlisted token is capped by its own engine's fifth probability.
        ([1 / 6] * 6, [1 / 7] * 5 + [2 / 7]),
    ],
    ids=["sharper", "candidate-only", "reference-only", "disjoint", "different-fifth"],
)
def test_top_five_kl_detects_changes_without_exceeding_full_kl(reference, candidate):
    """A missing token can still hold probability mass in the other engine."""

    def top_five(row):
        token_ids = sorted(range(len(row)), key=row.__getitem__, reverse=True)
        return {token: math.log(row[token]) for token in token_ids[:5]}

    exact = compute_full_kl(reference, candidate)
    bound = scores.estimate_kl_lower_bound(top_five(reference), top_five(candidate))
    assert 0.5 * exact < bound <= exact


def test_kl_handles_rounded_probabilities():
    """Rounding the five reported values can put their sum above one."""
    reference = [0.4, 0.25, 0.2, 0.1, 0.04, 0.01]
    candidate = [0.4, 0.25, 0.2, 0.1, 0.05 - 5e-7, 5e-7]
    rounded_reference, rounded_candidate = (
        {token: round(math.log(value), 5) for token, value in enumerate(row[:5])}
        for row in (reference, candidate)
    )
    assert sum(map(math.exp, rounded_candidate.values())) > 1
    exact = compute_full_kl(reference, candidate)
    bound = scores.estimate_kl_lower_bound(rounded_reference, rounded_candidate)
    assert 0.5 * exact < bound <= exact


@pytest.mark.parametrize("chunks", [[4], [2, 2], [3, 1]])
@pytest.mark.parametrize("visual", [True, False])
@pytest.mark.parametrize("mode", ["greedy", "eos", "replay"])
def test_nanosgl_scores_each_prediction_once(chunks, visual, mode, monkeypatch):
    """Chunk tails predict the next prompt token. Only the last predicts generated output."""
    prompt_ids = [2, 6, 6, 3]
    targets = [4, 1] if mode == "eos" else [4, 7, 5]
    next_tokens = prompt_ids[1:] + targets
    prompt = MediaPrompt(prompt_ids, torch.zeros(3, 4), 0, {}) if visual else prompt_ids
    # The sampler masks token 0, while the parity trace retains its raw score.
    logits = torch.zeros(len(next_tokens), 8)
    logits[:, 0] = 10
    logits[range(len(logits)), next_tokens] = torch.arange(1, len(next_tokens) + 1).float()
    if mode == "replay":
        logits[-1, 7] = 9  # The forced token must still be 5.
    sampling = engine.BatchSamplingArgs(None, excluded=torch.arange(8) == 0)

    decoder = SimpleNamespace(norm=torch.nn.Identity(), lm_head=torch.nn.Identity())
    monkeypatch.setattr(model, "add_and_normalize", lambda norm, x: (norm(x), x))

    def forward_batch(batch):
        # Graph decode replays logits without calling the Python model hook.
        chunk = batch.requests[0]
        rows = logits[chunk.cached_len : chunk.scheduled_len]
        if batch.is_prefill:
            rows, _ = model.add_and_normalize(decoder.norm, rows)
        return engine.sample(rows[-1:], sampling).item()

    def generate(prompts, params):
        assert list(prompts) == [prompt]
        emitted = []
        chunk = Request(0, prompt_ids, params)
        start = 0
        for width in chunks + [1] * (len(targets) - 1):
            chunk.cached_len, chunk.scheduled_len = start, start + width
            batch = Batch([chunk], "prefill" if start < len(prompt_ids) else "decode")
            batch.emits_token = [not chunk.is_intermediate_prefill]
            token = scheduler.engine.forward_batch(batch)
            start += width
            if not batch.emits_token[0]:
                continue
            if not params.ignore_eos and token == 1:
                # Overlap can launch one extra decode before EOS reaches the scheduler.
                engine.sample(logits[:1], sampling)
                break
            emitted.append(token)
        return [{"token_ids": emitted}]

    scheduler = SimpleNamespace(
        engine=SimpleNamespace(model=decoder, forward_batch=forward_batch), eos_token_ids={1}
    )
    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: 248069)
    llm = SimpleNamespace(generate=generate, scheduler=scheduler, tokenizer=tokenizer)
    request = prepare_generation_request("france", 3, None)
    (result,) = runner.generate_with_nanosgl(
        llm, [request], [prompt], [None], replay_ids=targets if mode == "replay" else None
    )
    assert result["generated_ids"] == targets
    if mode == "replay":
        assert result.keys() == {"generated_ids", "logprobs", "top5"}
    else:
        assert result["prompt_ids"] == prompt_ids
        assert result["stop_reason"] == ("eos" if mode == "eos" else "length")
    actual, top_rows = result["logprobs"], result["top5"]
    expected = logits.log_softmax(-1)[range(len(logits)), next_tokens]
    torch.testing.assert_close(torch.tensor(actual), expected)
    assert len(top_rows) == len(actual)
    assert all(tokens[0] == 0 for tokens, _ in top_rows)


def test_hybrid_smoke_compares_single_and_batched_logits(monkeypatch):
    """A batched request can keep its argmax even when a different token's logit changes."""

    def record_logits(_, prompts, sampling_params):
        return (
            [{"token_ids": [token]} for token in sampling_params],
            {(uid, 0): torch.tensor(row) for uid, row in enumerate(prompts)},
            len(prompts),
        )

    monkeypatch.setattr(smoke, "generate_and_record_logits", record_logits)
    monkeypatch.setattr(smoke, "check_idle", lambda scheduler: None)
    llm = SimpleNamespace(scheduler=None)
    prompts, sampling_params = [[1.0, 0.0], [0.0, 1.0]], [0, 1]
    batch = record_logits(llm, prompts, sampling_params)
    smoke.check_batch_invariance(llm, prompts, sampling_params, batch)
    batch[1][1, 0][0] += 1e-7
    smoke.assert_same_distribution(record_logits(llm, prompts, sampling_params), batch)
    with pytest.raises(AssertionError, match="uid=1"):
        smoke.check_batch_invariance(llm, prompts, sampling_params, batch)


def test_full_kl_detects_a_change_outside_the_top_five(tmp_path):
    import numpy as np

    reference, candidate = tmp_path / "reference", tmp_path / "candidate"
    probabilities = np.array([[0.32, 0.22, 0.17, 0.14, 0.10, 0.04, 0.01]], dtype=np.float32)
    np.log(probabilities).tofile(reference)
    # Overlap can append one unused row after EOS.
    np.log(np.repeat(probabilities, 2, axis=0)).tofile(candidate)
    row = scores.compare_full_distributions(reference, candidate, 1)
    assert row["exact_vocab_rows"] == 1 and row["full_kl_max"] == 0
    probabilities[:, [5, 6]] = probabilities[:, [6, 5]]
    np.log(probabilities).tofile(candidate)
    row = scores.compare_full_distributions(reference, candidate, 1)
    assert row["exact_vocab_rows"] == 0
    assert row["full_kl_max"] == pytest.approx(0.03 * math.log(4))
    candidate.write_bytes(b"")
    with pytest.raises(ValueError, match="trace length"):
        scores.compare_full_distributions(reference, candidate, 1)
