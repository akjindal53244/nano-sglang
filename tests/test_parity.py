"""The parity gate must fail on corruption, and the tables must match the reports."""

import copy
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

spec = importlib.util.spec_from_file_location("parity_helpers", Path(__file__).parent / "parity.py")
parity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parity)

OTHERS = [6, 7, 8, 9]  # Tokens that fill a top-5 row behind the forced token.


def row(target, score):
    """A top-5 row whose likeliest token is the forced one; the others are far behind."""
    return [target, *OTHERS], [score, -20.0, -21.0, -22.0, -23.0]


def set_scores(report, scores):
    """Give the single sequence these forced-token scores, with matching top-5 rows."""
    targets = (report["prompts"][0] + report["continuations"][0])[1:]
    rows = [row(target, score) for target, score in zip(targets, scores, strict=True)]
    report["logprobs"] = [list(scores)]
    report["top_ids"] = [[ids for ids, _ in rows]]
    report["top_logprobs"] = [[values for _, values in rows]]


@pytest.fixture
def reference():
    """A valid one-prompt reference: two prompt tokens, three forced ones, every score -1.0."""
    report = {
        "format_version": parity.FORMAT_VERSION,
        "engine": "sglang",
        "model": "same-model",
        "model_commit": "same-revision",
        "dtype": "bfloat16",
        "gpu": "Test GPU",
        "packages": {"sglang": "1.2.3"},
        "prompts": [[1, 2]],
        "tokenized": [[1, 2]],
        "continuations": [[3, 4, 5]],
        "greedy": [[3, 4, 5]],
        "natural": [[3, 4, 11]],
        "finish": [["stop", 2]],
    }
    set_scores(report, [-1.0] * 4)
    return report


def compare(tmp_path, reference, *candidates):
    """Write the reports to files and run the compare command on them. 0 means all passed."""
    paths = [tmp_path / f"{i}.json" for i in range(len(candidates) + 1)]
    for path, report in zip(paths, (reference, *candidates)):
        path.write_text(json.dumps(report))
    return parity.compare(list(map(str, paths)))


def test_identical_reports_pass_with_zero_everywhere(tmp_path, reference):
    """A report compared with itself passes, and every error metric is exactly zero."""
    measured = parity.metrics(copy.deepcopy(reference), reference)
    assert compare(tmp_path, reference, copy.deepcopy(reference)) == 0
    assert [measured[key] for key in ("median", "max", "decode_max", "top5_max", "kl_max")] == [
        0
    ] * 5
    assert measured["same_top"] == 1 and measured["greedy_identical"] == 1
    assert parity.cells(measured)[0] == "1/1" and len(parity.cells(measured)) == len(parity.COLUMNS)


def test_median_keeps_positions_where_only_one_engine_is_certain(tmp_path, reference):
    """The median counts a position that only one engine is sure of: a confidence gap fails."""
    # Below every maximum limit. With max(a, b) the filter drops all four positions
    # and the median is vacuously zero.
    candidate = copy.deepcopy(reference)
    set_scores(reference, [-0.15] * 4)
    set_scores(candidate, [-0.01] * 4)
    measured, beyond = parity.verdict(candidate, reference, "dense")
    assert measured["median"] == pytest.approx(0.14) and "median" in beyond
    assert "max" not in beyond and compare(tmp_path, reference, candidate) == 1


def test_decode_error_too_small_for_the_prefill_limit_still_fails(tmp_path, reference):
    """A decode error under the overall limit still fails: decode has a tighter limit of its own."""
    # Measured: a decode RoPE position off by one moved Qwen3-0.6B by only 0.287.
    candidate = copy.deepcopy(reference)
    set_scores(candidate, [-1.0, -1.0, -1.0, -1.25])
    beyond = parity.verdict(candidate, reference, "dense")[1]
    assert "decode_max" in beyond and "max" not in beyond


def test_decode_limit_skips_the_first_continuation_token(reference):
    """The first forced token is a prefill result, so its error is not held to the decode limit."""
    # forced[0] is scored by the last prefill position, under the prefill limit.
    candidate = copy.deepcopy(reference)
    set_scores(candidate, [-1.0, -1.25, -1.0, -1.0])
    assert parity.logprob_errors(candidate, reference)[2] == [0.0, 0.0]
    assert "decode_max" not in parity.verdict(candidate, reference, "dense")[1]


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("bad_side", ["reference", "candidate"])
@pytest.mark.parametrize("key", ["logprobs", "top_logprobs"])
def test_nonfinite_scores_fail_on_either_side(tmp_path, reference, bad_value, bad_side, key):
    """NaN or infinity in either report fails. Compared as numbers, NaN is under every limit."""
    candidate = copy.deepcopy(reference)
    rows = (reference if bad_side == "reference" else candidate)[key][0]
    if key == "logprobs":
        rows[-1] = bad_value
    else:
        rows[-1][-1] = bad_value
    assert compare(tmp_path, reference, candidate) == 1


def test_greedy_divergence_alone_does_not_fail_identical_scores(tmp_path, reference):
    """Earlier decoder runs still report greedy output separately from their calibrated limits."""
    candidate = copy.deepcopy(reference)
    candidate["greedy"] = [[9, 9, 9]]
    assert compare(tmp_path, reference, candidate) == 0
    assert parity.metrics(candidate, reference)["greedy_identical"] == 0


@pytest.mark.parametrize("field", ["logprobs", "top_logprobs", "top_ids", "greedy", "finish"])
def test_qwen_exact_comparison_cannot_be_relaxed(tmp_path, reference, field, capsys):
    """A tiny error, a different low-ranked token or a changed reply all count."""
    reference["model"] = parity.QWEN_MODELS["qwen3.8-27b"]["model"]
    candidate = copy.deepcopy(reference)
    if field == "logprobs":
        candidate[field][0][-1] -= 1e-6
        candidate["top_logprobs"][0][-1][0] -= 1e-6
    elif field == "top_logprobs":
        candidate[field][0][-1][-1] -= 1e-6
    elif field == "top_ids":
        candidate[field][0][-1][-1] = 99
    elif field == "greedy":
        candidate[field][0][-1] = 99
    else:
        candidate[field][0] = ["stop", 1]
    assert field in parity.verdict(candidate, reference, "moe")[1]
    assert compare(tmp_path, reference, candidate) == 1
    assert "exact saved values" in capsys.readouterr().out


def test_maximum_error_includes_mutually_certain_positions(reference):
    """The maximum covers every position, also those the median leaves out as certain."""
    candidate = copy.deepcopy(reference)
    set_scores(reference, [-0.001] * 4)
    set_scores(candidate, [-0.001, -0.001, -0.001, -0.02])
    measured = parity.metrics(candidate, reference)
    assert measured["median"] == 0 and measured["max"] == pytest.approx(0.019)


def test_the_median_covers_uncertain_positions_and_the_means_are_means(reference):
    """The median is over the uncertain positions only; the top-5 and KL means average all rows."""
    candidate = copy.deepcopy(reference)
    set_scores(reference, [-0.001, -0.001, -0.001, -1.0])
    set_scores(candidate, [-0.001, -0.001, -0.001, -1.1])
    measured = parity.metrics(candidate, reference)
    assert measured["median"] == pytest.approx(0.1)  # Over all four it would be 0.
    assert (
        measured["top5_mean"] == pytest.approx(0.025) and measured["kl_mean"] < measured["kl_max"]
    )


def test_cells_follow_the_column_order():
    """Each formatted cell lands under its own column heading."""
    measured = {
        "prompts": 7,
        "prompt_id_mismatches": 1,
        "median": 0.01,
        "max": 0.2,
        "decode_max": 0.1,
        "same_top": 0.5,
        "flip_max": 0.3,
        "top5_mean": 0.04,
        "top5_max": 0.5,
        "kl_mean": 1e-3,
        "kl_max": 2e-2,
        "greedy_identical": 5,
        "stop_mismatches": 2,
        "stops_by_token": 4,
    }
    assert dict(zip(parity.COLUMNS, parity.cells(measured), strict=True)) == {
        "Prompt IDs equal": "6/7",
        "Log-prob error: median / max / decode max": "0.010 / 0.200 / 0.100",
        "Same top token": "50.0% (largest flip 0.300)",
        "Top-5 log-prob difference: mean / max": "0.040 / 0.500",
        "KL: mean / max": "1.0e-03 / 2.0e-02",
        "Greedy identical": "5/7",
        "Stops agree": "5/7 (4 at a stop token)",
    }


def test_identical_all_certain_scores_have_a_defined_median(tmp_path, reference):
    """With no uncertain position at all, the median is zero and the comparison passes."""
    set_scores(reference, [0.0] * 4)
    assert compare(tmp_path, reference, copy.deepcopy(reference)) == 0


def test_a_flip_between_nearly_tied_tokens_passes_but_a_real_disagreement_fails(reference):
    """A changed top token passes when the two were nearly tied, and fails when they were not."""
    reference["top_logprobs"][0][0] = [-1.0, -1.02, -3.0, -4.0, -5.0]  # 2 leads 6 by 0.02.
    near_tie = copy.deepcopy(reference)
    near_tie["top_ids"][0][0] = [6, 2, 7, 8, 9]  # Here 6 leads the forced token 2 by 0.01.
    near_tie["top_logprobs"][0][0] = [-0.99, -1.0, -3.0, -4.0, -5.0]
    measured, beyond = parity.verdict(near_tie, reference, "dense")
    assert (measured["same_top"], beyond) == (0.75, [])
    assert measured["flip_max"] == pytest.approx(0.03)

    stranger = copy.deepcopy(reference)
    stranger["top_ids"][0][0] = [99, 2, 6, 7, 8]  # The reference never listed token 99:
    stranger["top_logprobs"][0][0] = [-0.5, -1.0, -2.0, -3.0, -4.0]  # it scores -5 or less.
    measured, beyond = parity.verdict(stranger, reference, "dense")
    assert "flip_max" in beyond and measured["flip_max"] == pytest.approx(0.5 + 4.0)


def test_a_flip_among_exactly_tied_tokens_is_no_disagreement(reference):
    """Which of several tied tokens is listed is chance: such a flip stays within the limit."""
    # Measured on Llama-3.2-1B: five digits tie at -2.277, so which five are listed is chance.
    reference["logprobs"][0][0] = -3.0  # The forced token 2 is not among them.
    reference["top_ids"][0][0] = [10, 11, 12, 13, 14]
    reference["top_logprobs"][0][0] = [-2.277] * 5
    candidate = copy.deepcopy(reference)
    candidate["top_ids"][0][0] = [15, 10, 11, 12, 13]  # Token 15 was sixth in the reference.
    candidate["top_logprobs"][0][0] = [-2.213, -2.338, -2.338, -2.338, -2.338]
    measured, beyond = parity.verdict(candidate, reference, "dense")
    assert beyond == [] and measured["flip_max"] == pytest.approx(0.125)


def one_position(report, probabilities, forced):
    """One scored position over tokens 10, 11, ...: the forced token's score and the top five."""
    top = sorted(range(len(probabilities)), key=lambda i: -probabilities[i])[: parity.TOP_K]
    report["prompts"] = report["tokenized"] = [[1]]
    report["continuations"] = report["greedy"] = [[forced]]
    report["logprobs"] = [[math.log(probabilities[forced - 10])]]
    report["top_ids"] = [[[10 + i for i in top]]]
    report["top_logprobs"] = [[[math.log(probabilities[i]) for i in top]]]


def test_kl_sees_a_sharper_distribution_and_never_exceeds_the_exact_value(reference):
    """The KL bound detects a lower temperature, and stays at or below the exact KL."""
    # One position over a vocabulary of eight tokens; the engines keep their own top five.
    p = [0.4, 0.3, 0.1, 0.08, 0.06, 0.03, 0.02, 0.01]
    q = [x**1.5 for x in p]
    q = [x / sum(q) for x in q]  # The same logits at a lower temperature.
    exact = sum(a * math.log(a / b) for a, b in zip(p, q))
    candidate = copy.deepcopy(reference)
    one_position(reference, p, forced=10), one_position(candidate, q, forced=10)
    measured = parity.metrics(candidate, reference)
    assert 0.5 * exact < measured["kl_max"] <= exact
    assert measured["top5_max"] == pytest.approx(abs(math.log(q[4] / p[4])))


@pytest.mark.parametrize(
    "p,q,forced",
    [
        (
            [0.5, 0.3, 0.1, 0.05, 0.03, 0.005, 0.005, 0.005, 0.004, 0.001],
            [0.5, 0.005, 0.005, 0.005, 0.004, 0.3, 0.1, 0.05, 0.03, 0.001],
            10,
        ),
        # Ours gives 0.4 to a token that the reference does not list. The reference
        # spreads that chance over many tokens, most of which it cannot list either.
        ([0.5, 0.001, *[0.499 / 39] * 39], [0.5, 0.4, *[0.1 / 39] * 39], 10),
        # The engines swapped: the reference gives 0.4 to a token that ours does not list.
        ([0.5, 0.4, *[0.1 / 39] * 39], [0.5, 0.001, *[0.499 / 39] * 39], 10),
        # Five-way ties, so the different top tokens are no flip. Token 20 is in neither row.
        ([0.19] * 5 + [0.008] * 5 + [0.006, 0.004], [0.008] * 5 + [0.19] * 5 + [0.006, 0.004], 20),
    ],
    ids=[
        "four-tokens-listed-alone",
        "one-token-only-ours-lists",
        "one-token-only-the-reference-lists",
        "no-shared-token",
    ],
)
def test_kl_sees_chance_on_tokens_that_only_one_engine_lists(reference, p, q, forced):
    """Chance moved onto tokens that only one engine lists fails the KL limits, and only those."""
    # The forced token scores the same and no top token flips: only the KL can fail these.
    # One bucket for every token that the rows do not share would measure 0.03 at most.
    exact = sum(a * math.log(a / b) for a, b in zip(p, q))
    candidate = copy.deepcopy(reference)
    one_position(reference, p, forced), one_position(candidate, q, forced)
    measured, beyond = parity.verdict(candidate, reference, "dense")
    assert beyond == ["kl_mean", "kl_max"] and 0.5 * exact < measured["kl_max"] <= exact


def test_kl_allows_for_the_five_decimals_that_reports_keep():
    """Rounding to five decimals must not turn a tiny probability into an impossible one."""
    # Ours leaves 5e-7 outside its top five. Rounded as in a report, its five add up to
    # more than one, as if the token that the reference gives 1% were impossible for us.
    p = [0.4, 0.25, 0.2, 0.1, 0.04, 0.01]
    q = [0.4, 0.25, 0.2, 0.1, 0.05 - 5e-7, 5e-7]
    exact = sum(a * math.log(a / b) for a, b in zip(p, q))
    theirs, ours = ({i: round(math.log(x), 5) for i, x in enumerate(row[:5])} for row in (p, q))
    assert sum(map(math.exp, ours.values())) > 1
    assert 0.5 * exact < parity.kl_lower_bound(theirs, ours) <= exact


def test_kl_caps_a_token_by_the_fifth_probability_of_the_engine_that_does_not_list_it():
    """A token that one engine does not list is capped by that engine's own fifth probability."""
    # The reference lists five of its six equal tokens, and ours lists the other five.
    # With the two engines' fifths exchanged, the result would be 0.059: above the exact KL.
    p, q = [1 / 6] * 6, [1 / 7] * 5 + [2 / 7]
    exact = sum(a * math.log(a / b) for a, b in zip(p, q))
    theirs, ours = {i: math.log(p[i]) for i in range(5)}, {i: math.log(q[i]) for i in range(1, 6)}
    assert 0.5 * exact < parity.kl_lower_bound(theirs, ours) <= exact + 1e-5


def test_kl_limits_see_probability_that_moved_between_other_tokens(reference):
    """Probability that moved between tokens other than the forced one fails the KL limits alone."""
    # The forced token scores the same and stays on top: only the KL can fail this.
    candidate = copy.deepcopy(reference)
    reference["top_logprobs"][0][0] = [-1.0, -1.2, -20.0, -21.0, -22.0]
    candidate["top_logprobs"][0][0] = [-1.0, -2.2, -20.0, -21.0, -22.0]
    assert parity.verdict(candidate, reference, "dense")[1] == ["kl_mean", "kl_max"]


def test_reports_that_share_no_top_token_show_no_top5_difference(reference):
    """With no shared top-5 token, the difference is reported as inf, never as a perfect 0."""
    candidate = copy.deepcopy(reference)  # The forced tokens score -1.0, below all five.
    candidate["top_ids"] = [[[10, 11, 12, 13, 14]] * 4]
    candidate["top_logprobs"] = [[[-0.5, -0.6, -0.7, -0.8, -0.9]] * 4]
    measured = parity.metrics(candidate, reference)  # A 0.000 would read as agreement.
    assert measured["top5_max"] == math.inf and parity.cells(measured)[3] == "inf / inf"

    reference["model"] = candidate["model"] = parity.QWEN_MODELS["qwen3.8-27b"]["model"]
    measured, failed = parity.verdict(candidate, reference)
    assert "top_ids" in failed and parity.cells(measured, exact=True)[3] == "No shared tokens"
    json.dumps(measured, allow_nan=False)


def test_top5_difference_skips_tokens_far_below_the_top_one(reference):
    """Tokens under 1% of the top token's chance are left out of the top-5 difference."""
    # Measured on the 30B MoE: beside a token at probability 1, the others sat at -18
    # in one engine and -24 in the other. Nobody samples them, and the KL ignores them.
    candidate = copy.deepcopy(reference)
    reference["top_logprobs"][0][0] = [-1.0, -1.5, -24.0, -25.0, -27.5]
    candidate["top_logprobs"][0][0] = [-1.0, -1.7, -18.0, -19.0, -19.5]
    measured = parity.metrics(candidate, reference)
    assert measured["top5_max"] == pytest.approx(0.2) and measured["kl_max"] < 0.01


def test_a_wrong_stop_or_a_wrong_prompt_id_fails(reference):
    """An early stop and a different tokenization each fail, under their own metric."""
    early = copy.deepcopy(reference)
    early["finish"] = [["stop", 1]]  # Stopped one token before the reference did.
    assert parity.verdict(early, reference, "dense")[1] == ["stop_mismatches"]
    retokenized = copy.deepcopy(reference)
    retokenized["tokenized"] = [[1, 1, 2]]  # For example, a doubled BOS token.
    assert parity.verdict(retokenized, reference, "dense")[1] == ["prompt_id_mismatches"]
    assert parity.cells(parity.metrics(retokenized, reference))[0] == "0/1"


@pytest.mark.parametrize(
    "key,value",
    [
        ("continuations", [[3, 4, 6]]),
        ("prompts", [[1, 7]]),
        ("dtype", "float16"),
        ("model", "other-model"),
        ("model_commit", "other-revision"),
        ("logprobs", [[-1.0] * 3]),
        ("logprobs", [[-1.0] * 5]),
        ("logprobs", [[]]),
        ("prompts", []),
        ("format_version", 2),
        ("top_ids", [[[2, 6, 7, 8, 9]] * 4]),  # Every row is the first position's row.
        ("top_logprobs", [[[-1.0, -2.0, -3.0, -4.0, -5.0]] * 3]),
        ("tokenized", []),
        ("finish", []),
    ],
)
def test_incomparable_or_incomplete_reports_fail(tmp_path, reference, key, value):
    """A candidate that scored something else, or that lacks rows, fails without being compared."""
    candidate = copy.deepcopy(reference)
    candidate[key] = value
    assert compare(tmp_path, reference, candidate) == 1


@pytest.mark.parametrize(
    "damage",
    ["positive", "unsorted", "fractional ID", "four tokens", "twin", "paused", "half a token"],
)
def test_each_malformed_row_is_rejected_by_its_own_check(reference, damage):
    """Every kind of malformed score, top-5 row, or finish entry is rejected by validation."""
    if damage in ("paused", "half a token"):  # Only "stop" or "length", and a whole count.
        reference["finish"] = [["paused", 2]] if damage == "paused" else [["stop", 2.5]]
    elif damage == "positive":
        set_scores(reference, [0.5, -1.0, -1.0, -1.0])
    elif damage == "unsorted":  # The forced token 2 is unlisted and below all five.
        reference["top_ids"][0][0] = [6, 7, 8, 9, 10]
        reference["top_logprobs"][0][0] = [-0.5, -0.4, -0.3, -0.2, -0.1]
    elif damage == "fractional ID":
        reference["greedy"] = [[3.0, 4, 5]]
    elif damage == "four tokens":
        reference["top_ids"][0] = [ids[:4] for ids in reference["top_ids"][0]]
    else:
        reference["top_ids"][0][0] = [2, 6, 6, 8, 9]
    with pytest.raises(ValueError):
        parity.validate_report(reference)


def test_a_forced_token_outside_the_top_five_must_score_below_all_of_them(reference):
    """A forced token missing from the top five must score below all five of them."""
    reference["top_ids"][0][0] = [6, 7, 8, 9, 10]  # The forced token 2 is not listed.
    reference["top_logprobs"][0][0] = [-0.1, -0.2, -0.3, -0.4, -0.5]
    parity.validate_report(reference)  # Its score, -1.0, is below the fifth entry.
    reference["logprobs"][0][0] = -0.45
    with pytest.raises(ValueError, match="line up"):
        parity.validate_report(reference)


def test_one_failing_candidate_fails_the_comparison_and_the_command(
    monkeypatch, tmp_path, reference, capsys
):
    """One failing candidate fails the comparison, and with it the command's exit status."""
    broken = copy.deepcopy(reference)
    set_scores(broken, [-1.0, -1.0, -1.0, -9.0])
    assert compare(tmp_path, reference, broken, copy.deepcopy(reference)) == 1
    assert "0.json, dense limits" in capsys.readouterr().out
    monkeypatch.setattr(
        sys, "argv", ["parity.py", "compare", *map(str, sorted(tmp_path.iterdir()))]
    )
    assert parity.main() == 1
    lines = capsys.readouterr().out.splitlines()
    assert "1.json: FAIL on max, decode_max" in lines[1] and "2.json: PASS" in lines[3]


def test_an_unreadable_candidate_fails_without_hiding_the_next_one(tmp_path, reference, capsys):
    """A malformed or missing candidate fails, and the candidates after it are still checked."""
    assert compare(tmp_path, reference, [1, 2], copy.deepcopy(reference)) == 1
    paths = [str(tmp_path / name) for name in ("0.json", "missing.json", "2.json")]
    assert parity.compare(paths) == 1
    assert capsys.readouterr().out.count("2.json: PASS") == 2


@pytest.mark.parametrize("downloaded", ["same-revision", "wrong-revision"])
def test_dump_pins_and_records_the_downloaded_snapshot_revision(
    monkeypatch, tmp_path, reference, downloaded
):
    """dump downloads the reference's revision, records it, and refuses any other snapshot."""
    reference_path, output = tmp_path / "reference.json", tmp_path / "output.json"
    reference_path.write_text(json.dumps(reference))
    calls = []

    def snapshot(model, **kwargs):
        """Stand in for the Hub download: note the requested revision, return a snapshot path."""
        calls.append((model, kwargs["revision"]))
        return f"/cache/snapshots/{downloaded}"

    def scored(model_path, dtype, given, **settings):
        """Stand in for the engine run: check its arguments, return the reference's own rows."""
        assert (model_path, dtype, settings) == (
            f"/cache/snapshots/{downloaded}",
            "bfloat16",
            {"fault": None},
        )
        measured = ("tokenized", "greedy", "logprobs", "top_ids", "top_logprobs", "finish")
        return {key: copy.deepcopy(given[key]) for key in measured}

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
    monkeypatch.setattr(parity, "dump_nanosgl", scored)
    monkeypatch.setattr("torch.cuda.get_device_name", lambda device: "Test GPU")
    args = SimpleNamespace(
        reference=str(reference_path),
        model="same-model",
        dtype="bfloat16",
        revision=None,
        engine="nanosgl",
        options="{}",
        fault=None,
        out=str(output),
    )
    if downloaded == "same-revision":
        parity.dump(args)
        report = json.loads(output.read_text())
        assert (report["model_commit"], report["gpu"]) == ("same-revision", "Test GPU")
        assert parity.verdict(report, reference, "dense")[1] == []
    else:
        with pytest.raises(ValueError, match="revision"):
            parity.dump(args)
        assert not output.exists()
    assert calls == [("same-model", "same-revision")]


def test_a_local_checkpoint_records_no_revision_and_cannot_stand_in_for_a_pinned_one(
    monkeypatch, tmp_path, reference
):
    """A local folder records no revision, so it cannot be scored against a pinned reference."""
    keys = ("tokenized", "greedy", "logprobs", "top_ids", "top_logprobs", "natural", "finish")
    measured = {key: reference[key] for key in keys}
    monkeypatch.setattr(parity, "dump_hf", lambda model_path, dtype: copy.deepcopy(measured))
    monkeypatch.setattr("torch.cuda.get_device_name", lambda device: "Test GPU")
    arguments = {"model": str(tmp_path), "dtype": "bfloat16", "revision": "some-revision"}
    arguments.update(options="{}", fault=None, out=str(tmp_path / "hf.json"))
    parity.dump(SimpleNamespace(engine="hf", reference=None, **arguments))
    assert json.loads((tmp_path / "hf.json").read_text())["model_commit"] is None

    reference["model"] = str(tmp_path)  # Its model_commit names a Hub revision.
    (tmp_path / "pinned.json").write_text(json.dumps(reference))
    with pytest.raises(ValueError, match="not the revision"):
        parity.dump(
            SimpleNamespace(engine="nanosgl", reference=str(tmp_path / "pinned.json"), **arguments)
        )


def test_dump_passes_the_rank_count_the_fault_and_the_reference_dtype_on(
    monkeypatch, tmp_path, reference
):
    """dump forwards the parallel size and the fault, and takes the dtype from the reference."""
    # A local directory: nothing is downloaded.
    reference.update(model=str(tmp_path), model_commit=None, dtype="float16")
    path, output = tmp_path / "reference.json", tmp_path / "output.json"
    path.write_text(json.dumps(reference))
    seen = []

    def ranks(model_path, dtype, given, kind, size, **settings):
        """Stand in for the multi-rank run: note its arguments, return the reference's own rows."""
        seen.append((model_path, dtype, kind, size, settings))
        measured = ("tokenized", "greedy", "logprobs", "top_ids", "top_logprobs", "finish")
        return {key: copy.deepcopy(given[key]) for key in measured}

    monkeypatch.setattr(parity, "dump_nanosgl_ranks", ranks)
    monkeypatch.setattr("torch.cuda.get_device_name", lambda device: "Test GPU")
    parity.dump(
        SimpleNamespace(
            reference=str(path),
            model=str(tmp_path),
            dtype="bfloat16",  # The reference's dtype and revision win over these two.
            revision="some-revision",
            engine="nanosgl",
            options='{"pp": 2}',
            fault="decode-rope-shift",
            out=str(output),
        )
    )
    assert seen == [(str(tmp_path), "float16", "pp", 2, {"fault": "decode-rope-shift"})]
    report = json.loads(output.read_text())
    assert (report["options"], report["fault"]) == ({"pp": 2}, "decode-rope-shift")
    assert report["dtype"] == "float16"


def test_dump_refuses_arguments_that_would_record_a_false_report(tmp_path, reference):
    """dump rejects argument combinations that would mislabel what a report measured."""
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(reference))
    for engine, given in (("nanosgl", None), ("sglang", str(path)), ("hf", str(path))):
        with pytest.raises(ValueError, match="needs --reference"):
            parity.dump(SimpleNamespace(engine=engine, reference=given))
    arguments = {"engine": "sglang", "reference": None, "model": "same-model"}
    for fault, options in (("decode-rope-shift", "{}"), (None, '{"tp": 2}')):
        with pytest.raises(ValueError, match="nanosgl only"):
            parity.dump(SimpleNamespace(**arguments, fault=fault, options=options))
    arguments.update(engine="nanosgl", reference=str(path), fault=None, options="{}")
    with pytest.raises(ValueError, match="of the same --model"):
        parity.dump(SimpleNamespace(**{**arguments, "model": "other-model"}))
    del reference["natural"]  # A nano-sglang report: it holds no free run to replay.
    path.write_text(json.dumps(reference))
    with pytest.raises(ValueError, match="must be an hf or sglang report"):
        parity.dump(SimpleNamespace(**arguments))
    path.write_text("{}")  # An empty file is a bad reference, not a missing one.
    with pytest.raises(ValueError, match="Unsupported report format"):
        parity.dump(SimpleNamespace(**arguments))


def test_worker_exit_does_not_hide_a_just_flushed_queue_result(monkeypatch):
    """A report that arrives just after the last worker exits is still returned."""
    import multiprocessing as mp
    import queue

    report = {"result": "last worker's flushed report"}
    results = Mock()
    results.get.side_effect = [queue.Empty, report]
    workers = [Mock(exitcode=0), Mock(exitcode=0)]
    for worker in workers:
        worker.is_alive.return_value = False
    context = SimpleNamespace(Queue=lambda: results, Process=Mock(side_effect=workers))
    monkeypatch.setattr(mp, "get_context", lambda method: context)
    assert parity.dump_nanosgl_ranks("unused", "float16", {}, "pp", 2, fault=None) == report
    assert context.Process.call_args.kwargs["args"][-1] == {"fault": None}
    results.close.assert_called_once()
    results.join_thread.assert_called_once()


def test_sglang_adapter_reads_prefill_and_decode_scores_from_one_request(monkeypatch):
    """The SGLang adapter joins one request's prefill and decode scores into a report."""
    prompt = [1, 2, 3]
    tokenizer = SimpleNamespace(chat_template=None, encode=lambda text: prompt)
    requests = []

    def scored(token, logprob):
        """An SGLang log-probability entry: (logprob, token ID, text)."""
        return (logprob, token, None)

    class Engine:
        """A fake sglang.Engine that returns canned scores and notes each request."""

        tokenizer_manager = SimpleNamespace(tokenizer=tokenizer)

        def __init__(self, **kwargs):
            """Check that the dtype is passed on."""
            assert kwargs["dtype"] == "float16"

        def generate(self, *, input_ids, sampling_params, **kwargs):
            """A scored 32-token request, or the free run when no score options are given."""
            requests.append((input_ids, sampling_params, kwargs))
            if not kwargs:  # The free run: one token, then a stop token.
                reason = {"type": "stop", "matched": 7}
                return {"output_ids": [5, 7], "meta_info": {"finish_reason": reason}}
            new = list(range(40, 40 + parity.MAX_NEW_TOKENS))
            top = [[scored(token, -1.0 - k) for k in range(parity.TOP_K)] for token in range(400)]
            meta = {
                "input_token_logprobs": [scored(1, None), scored(2, -0.2), scored(3, -0.3)],
                "output_token_logprobs": [scored(token, -token / 100) for token in new],
                "input_top_logprobs": [None, top[2], top[3]],
                "output_top_logprobs": [top[token] for token in new],
            }
            return {"output_ids": new, "meta_info": meta}

        def shutdown(self):
            """Note that the adapter shut the engine down."""
            requests.append("shutdown")

    monkeypatch.setitem(sys.modules, "sglang", SimpleNamespace(Engine=Engine))
    report = parity.dump_sglang("unused", "float16")
    count = len(parity.prompt_texts(tokenizer))
    assert report["tokenized"] == [prompt] * count and requests[-1] == "shutdown"
    assert requests[0][0] == prompt and requests[0][1]["ignore_eos"] is True
    assert requests[0][2] == {"return_logprob": True, "logprob_start_len": 0, "top_logprobs_num": 5}
    assert requests[1][:2] == (prompt, {"temperature": 0, "max_new_tokens": parity.STOP_BUDGET})
    assert report["greedy"][0] == list(range(40, 72))
    assert report["logprobs"][0] == [-0.2, -0.3] + [-token / 100 for token in range(40, 72)]
    assert report["top_ids"][0][:3] == [[2] * 5, [3] * 5, [40] * 5]
    assert report["top_logprobs"][0][-1] == [-1.0, -2.0, -3.0, -4.0, -5.0]
    assert (report["natural"], report["finish"]) == ([[5, 7]] * count, [["stop", 1]] * count)


def test_chat_prompts_are_added_only_with_a_template_and_as_plain_id_lists():
    """Chat prompts exist only with a chat template, and are tokenized to a plain list of IDs."""
    calls = []

    def apply_chat_template(messages, **kwargs):
        """Note the call and return two token IDs."""
        calls.append((messages, kwargs))
        return [7, 8]

    tokenizer = SimpleNamespace(chat_template="{{ x }}", apply_chat_template=apply_chat_template)
    texts = parity.prompt_texts(tokenizer)
    assert len(texts) == 7
    assert parity.prompt_texts(SimpleNamespace(chat_template=None)) == texts[:3]
    assert parity.tokenize(tokenizer, texts[-1]) == [7, 8]
    assert calls == [
        (
            [{"role": "user", "content": "List the planets of the solar system in order."}],
            {"tokenize": True, "add_generation_prompt": True, "return_dict": False},
        )
    ]


@pytest.fixture
def repository(monkeypatch, tmp_path, reference):
    """A scratch repository with one registered model and its reference report."""
    monkeypatch.setattr(parity, "ROOT", tmp_path)
    monkeypatch.setattr(parity, "REPORTS", tmp_path / "docs/parity")
    model = {"model": "same-model", "limits": "dense", "variants": {"tp2": {"tp": 2}}}
    monkeypatch.setattr(parity, "MODELS", {"toy": {**model, "faults": ["decode-rope-shift"]}})
    folder = tmp_path / "docs/parity/toy"
    folder.mkdir(parents=True)
    (folder / "sglang.json").write_text(json.dumps(reference))
    for path in (tmp_path / "README.md", tmp_path / "docs/parity/README.md"):
        path.write_text("Before.\n<!-- parity:start -->\nstale\n<!-- parity:end -->\nAfter.\n")
    return folder


def test_tables_show_each_report_and_demand_that_faults_are_caught(
    monkeypatch, repository, reference
):
    """Tables list every registered report; all is well only if runs pass and faults fail."""
    broken = copy.deepcopy(reference)
    set_scores(broken, [-1.0, -1.0, -1.0, -9.0])
    fault = repository / "broken-decode-rope-shift.json"
    for path, report in (("nanosgl", reference), ("nanosgl-tp2", reference), (fault.stem, broken)):
        (repository / f"{path}.json").write_text(json.dumps(report))
    (repository / "nanosgl-removed-variant.json").write_text("not in MODELS, so not read")
    summary, details, ok = parity.tables()
    assert ok and "| same-model | 1/1 | 0.000 / 0.000 / 0.000 |" in summary
    assert "| PASS: 2 of 2 runs, 1 of 1 faults caught |" in summary
    assert "SGLang 1.2.3, bfloat16, Test GPU" in summary
    rows = details.splitlines()[2:5]
    assert [row.split("|")[1].strip() for row in rows] == [
        "`toy/nanosgl.json`",
        "`toy/nanosgl-tp2.json`",
        "`toy/broken-decode-rope-shift.json`",
    ]
    assert rows[2].endswith("| FAIL, as intended (max, decode_max, kl_mean, kl_max) |")
    assert "Limits, dense: `median` ≤ 0.06" in details

    readme, guide = repository.parents[2] / "README.md", repository.parent / "README.md"
    readme.write_text(readme.read_text() + "A second <!-- parity:end --> in prose stays.\n")
    assert parity.write_tables() == 0 and parity.write_tables() == 0  # Rewriting changes nothing.
    start, end = "<!-- parity:start -->", "<!-- parity:end -->"
    after = f"After.\nA second {end} in prose stays.\n"
    assert readme.read_text() == f"Before.\n{start}\n{summary}\n{end}\n{after}"
    assert guide.read_text() == f"Before.\n{start}\n{details}\n{end}\nAfter.\n"
    readme.write_text("No markers here.\n")
    with pytest.raises(ValueError, match="README.md needs"):
        parity.write_tables()

    fault.write_text(json.dumps(reference))  # A fault that nothing caught.
    summary, details, ok = parity.tables()
    assert not ok and "NOT CAUGHT" in details
    assert "| FAIL: 2 of 2 runs, 0 of 1 faults caught |" in summary
    fault.write_text(json.dumps(broken))
    off = copy.deepcopy(reference)
    set_scores(off, [-1.0, -2.0, -1.0, -1.0])
    (repository / "nanosgl-tp2.json").write_text(json.dumps(off))  # A healthy run that fails.
    summary, details, ok = parity.tables()
    assert not ok and "| FAIL (max, kl_mean, kl_max) |" in details
    assert "| FAIL: 1 of 2 runs, 1 of 1 faults caught |" in summary
    monkeypatch.setitem(parity.LIMITS, "wide", {"max": 5.0})  # Each model names its limits.
    monkeypatch.setitem(parity.MODELS["toy"], "limits", "wide")
    assert parity.tables()[2] and "Limits, wide: `max` ≤ 5.0" in parity.tables()[1]
    (repository / "nanosgl.json").unlink()  # No row may be published without its report.
    with pytest.raises(ValueError, match="toy/nanosgl.json.*parity.py run toy"):
        parity.tables()


def test_run_reuses_a_committed_reference_and_records_every_configuration(
    monkeypatch, repository, reference
):
    """The active interpreter runs each Nano case against the saved SGLang report."""
    commands = []

    def record(command, **kwargs):
        """Stand in for subprocess.run: note the command and write a report where --out says."""
        assert kwargs["check"] is True  # A failed dump must stop the run.
        commands.append([str(part) for part in command])
        out = Path(commands[-1][commands[-1].index("--out") + 1])
        out.write_text(json.dumps(reference))

    monkeypatch.setattr(parity.subprocess, "run", record)
    monkeypatch.setattr(parity.os, "chdir", lambda path: None)
    assert parity.run(["toy"]) == 1  # The recorded "fault" equals the reference: not caught.
    script = str(Path(parity.__file__).resolve())
    nanosgl = [sys.executable, script, "dump", "--model", "same-model", "--engine", "nanosgl"]
    nanosgl += ["--reference", str(repository / "sglang.json")]
    assert commands == [
        [*nanosgl, "--out", str(repository / "nanosgl.json")],
        [*nanosgl, "--options", '{"tp": 2}', "--out", str(repository / "nanosgl-tp2.json")],
        [
            *nanosgl,
            "--fault",
            "decode-rope-shift",
            "--out",
            str(repository / "broken-decode-rope-shift.json"),
        ],
    ]

    with pytest.raises(ValueError, match="Not in MODELS: other"):
        parity.run(["other"])
    (repository / "sglang.json").unlink()
    commands.clear()
    with pytest.raises(SystemExit, match="dump --engine sglang"):
        parity.run(["toy"])
    assert not commands


def test_run_makes_a_tiny_checkpoint_and_records_its_transformers_reference(
    monkeypatch, repository
):
    """For a missing local checkpoint, run creates it and records a Transformers reference."""
    commands = []

    def record(command, **kwargs):
        """Stand in for subprocess.run: note the command."""
        assert kwargs["check"] is True
        commands.append([str(part) for part in command])

    monkeypatch.setattr(parity.subprocess, "run", record)
    monkeypatch.setattr(parity.os, "chdir", lambda path: None)
    monkeypatch.setattr(parity, "write_tables", lambda: 0)
    tiny = {"model": ".parity/absent/yarn", "reference": "hf", "dtype": "float16"}
    monkeypatch.setattr(parity, "MODELS", {"tiny": {**tiny, "limits": "dense"}})
    assert parity.run(["tiny"]) == 0
    script = Path(parity.__file__).resolve()
    dump = [sys.executable, str(script), "dump", "--model", ".parity/absent/yarn", "--engine"]
    folder = repository.parent / "tiny"
    assert commands == [
        [sys.executable, str(script.with_name("make_tiny_checkpoints.py")), ".parity/absent"],
        [*dump, "hf", "--out", str(folder / "hf.json"), "--dtype", "float16"],
        [
            *dump,
            "nanosgl",
            "--reference",
            str(folder / "hf.json"),
            "--out",
            str(folder / "nanosgl.json"),
        ],
    ]


def test_committed_reports_pass_and_the_published_tables_show_them():
    """The repository's own reports pass, and its published tables are exactly what they yield."""
    summary, details, ok = parity.tables()
    assert ok, details  # Every healthy run passes; every deliberate fault is caught.
    for path, body in (
        (parity.ROOT / "README.md", summary),
        (parity.REPORTS / "README.md", details),
    ):
        assert f"<!-- parity:start -->\n{body}\n<!-- parity:end -->" in path.read_text(), path
    for name, model in parity.MODELS.items():  # Nothing is missing, and nothing is stale.
        expected = {model.get("reference", "sglang"), *parity.candidates(model)}
        assert {path.stem for path in (parity.REPORTS / name).glob("*.json")} == expected, name
    folders = {path.name for path in parity.REPORTS.iterdir() if path.is_dir()}
    assert folders == set(parity.MODELS) | set(parity.QWEN_MODELS) | {"inputs"}
    # Pipeline stages only hand the hidden state on: PP=2 repeats the one-process numbers.
    for name, single in (("qwen3-0.6b", "nanosgl-graphs"), ("qwen3-30b-a3b", "nanosgl")):
        one, two = (
            json.loads((parity.REPORTS / name / f"{stem}.json").read_text())
            for stem in (single, "nanosgl-pp2")
        )
        assert all(one[key] == two[key] for key in ("logprobs", "top_logprobs", "greedy")), name


def test_published_qwen_summary():
    """Check every table while leaving its reproduction commands next to it."""
    tables = parity.qwen_summary().split("\n\n")
    for name, table in zip(("qwen", "stock", "precision", "modes"), tables, strict=True):
        folder = parity.ROOT if name in ("qwen", "stock") else parity.REPORTS
        readme = (folder / "README.md").read_text()
        assert f"<!-- {name}:start -->\n{table}\n<!-- {name}:end -->" in readme


@pytest.mark.parametrize("name", parity.QWEN_MODELS)
def test_published_qwen_replays(name):
    """Check each V0 pair on identical checkpoint, target and stop histories."""
    folder = parity.REPORTS / name
    reports = {path.stem: json.loads(path.read_text()) for path in folder.glob("*.json")}
    spec = parity.QWEN_MODELS[name]
    reference = reports["hf"]
    assert reference["engine"] == "hf"
    assert reference["format_version"] == parity.QWEN_FORMAT
    assert reference["model"] == spec["model"]
    assert reference["model_commit"] == spec.get("revision")
    combined = reports["nanosgl-combined"]
    assert combined["options"]["max_extend_tokens"] == spec["chunk"]
    assert combined["options"]["cuda_graph_bs"] and combined["options"]["overlap"]
    pairs = [("hf", "nanosgl"), ("hf", "nanosgl-combined"), ("nanosgl", "nanosgl-combined")]
    if name == "qwen3.8-27b":
        # Compare every Nano setting to whole-prompt Transformers. Keep the
        # chunked Transformers run as an additional diagnostic only.
        assert reports["hf-512"]["engine"] == "hf"
        assert reports["hf-512"]["manifest_sha256"] == reference["manifest_sha256"]
        assert reports["hf-512"]["options"]["chunk"] == 512
        assert reports["nanosgl-512"]["options"]["max_extend_tokens"] == 512
        assert reports["nanosgl-2048"]["options"] == {"max_extend_tokens": 2048, "overlap": True}
        pairs.append(("hf", "nanosgl-2048"))
        pairs.append(("hf", "nanosgl-512"))
        pairs.append(("hf-512", "nanosgl-512"))
        check_default_replays(reports)
        precise = reports.pop("fp32")
        assert precise["options"]["fp32_decoder"]
        gaps = list(parity.precision_gaps(reports["hf-long"], precise))
        assert [(length, steps) for length, steps, _, _ in gaps] == [(4096, 512), (8192, 512)]
        check_long_replays(reports, reference, spec["chunk"])
    assert set(reports) == {stem for pair in pairs for stem in pair}
    for src, dst in pairs:
        assert reports[dst]["engine"] == "nanosgl" and reports[dst]["fault"] is None
        metrics, errors = parity.verdict(reports[dst], reports[src], "dense")
        if name == "tiny-qwen3-5" or dst in ("nanosgl", "nanosgl-2048"):
            assert not errors, (src, dst, metrics, errors)


def check_default_replays(reports):
    """The primary comparison uses whole prompts in HF. Score zero belongs to prefill."""
    native = reports.pop("sglang-default")
    assert native["settings"] == {}
    assert native["sglang"] == "0.5.23"
    defaults, sglang = reports.pop("defaults"), reports.pop("sglang-decode")
    assert len(defaults["free"]) == 9
    assert sglang["settings"]["chunked_prefill_size"] == 2048
    assert defaults["dtype"] == "torch.bfloat16" and not defaults.get("nano_options")
    whole = reports.pop("nano-8192")
    assert whole["nano_options"] == {"max_extend_tokens": 8192}
    with pytest.raises(ValueError, match="unrounded"):
        parity.default_summary({"hf": whole["hf"], "hf-long": whole["hf-long"]})
    assert parity.default_summary(defaults)[1] == 0
    for r in defaults["scoring"]:
        assert r["top1"] == r["top5_exact"] == r["ranked"]
    for r in defaults["free"]:
        assert r["nanosgl"] == r["batched"] == r["hf"]
        assert r["nanosgl_stop"] == r["batched_stop"] == r["hf_stop"]
    for key in ("hf", "hf-long"):
        ref = reports[key]
        # The candidate changes its prefill budget. The reference must stay identical.
        assert whole[key]["manifest_sha256"] == ref["manifest_sha256"]
        assert whole[key]["nanosgl"] == whole[key]["hf"] == defaults[key]["hf"]
        rows = parity.continuation_scores(ref, defaults[key], sglang[key])
        for scores in rows:
            assert all(hf == nano for hf, nano, _ in scores)
    # The former dense mask gave -0.895382 at step 377. The reference is the
    # unmodified whole-prompt forward. Both 2K and 8K budgets must reproduce it.
    assert defaults["hf-long"]["hf"][1][377] == -2.416034
    assert defaults["hf-long"]["nanosgl"] == defaults["hf-long"]["hf"]


def test_default_scores_before_rounding():
    """The first continuation token belongs to prefill. Keep errors below six decimals."""
    hf = [-1.0] * 4
    nano = [-1.0, -1.5, -1.0, -1.0000001]
    top = [row(3, score) for score in hf]
    stats = parity.score_differences(hf, nano, top, top, 2)
    assert stats["prefill_max"] == 0.5
    assert stats["decode_max"] == pytest.approx(1e-7)
    assert stats["top1"] == stats["ranked"] == stats["top5_exact"] == 4
    other = copy.deepcopy(top)
    other[0][1][-1] -= 1e-7
    stats = parity.score_differences(hf, hf, top, other, 2)
    assert stats["top5_exact"] == 3
    assert stats["top5_max"] == pytest.approx(1e-7)
    with pytest.raises(ValueError, match="Nonfinite"):
        parity.score_differences(hf, [math.nan] * 4, top, top, 2)


def test_hybrid_smoke_compares_single_and_batched_logits(monkeypatch):
    """A batched request can keep its argmax even when a different token's logit changes."""
    import smoke
    import torch

    def run(_, prompts, settings):
        return (
            [{"token_ids": [token]} for token in settings],
            {(uid, 0): torch.tensor(row) for uid, row in enumerate(prompts)},
            len(prompts),
        )

    monkeypatch.setattr(smoke, "generate_recording_logits", run)
    monkeypatch.setattr(smoke, "check_idle", lambda scheduler: None)
    llm = SimpleNamespace(scheduler=None)
    prompts, settings = [[1.0, 0.0], [0.0, 1.0]], [0, 1]
    batch = run(llm, prompts, settings)
    smoke.check_batch_invariance(llm, prompts, settings, batch)
    batch[1][1, 0][0] += 1e-7
    smoke.assert_same_distribution(run(llm, prompts, settings), batch)  # Historical radix check.
    with pytest.raises(AssertionError, match="uid=1"):
        smoke.check_batch_invariance(llm, prompts, settings, batch)


def test_default_scores_reject_unaligned_replays():
    """Never publish a rounded score that contradicts the original measurement."""
    folder = parity.REPORTS / "qwen3.8-27b"
    defaults = json.loads((folder / "defaults.json").read_text())
    assert parity.default_summary(defaults)[1] == 0
    defaults["hf"]["nanosgl"][0][0] = -100
    with pytest.raises(ValueError, match="maxima"):
        parity.default_summary(defaults)
    defaults["hf"]["nanosgl"][0][0] = defaults["hf"]["hf"][0][0]
    defaults["hf-long"]["nanosgl"][1][377] = -0.895382  # Original 2K regression.
    defaults["scoring"][-1].update(decode_max=1.520652, nonzero=[1.520652])
    assert parity.default_summary(defaults)[1] == pytest.approx(1.520652)
    defaults["hf"]["nanosgl"][0].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        parity.default_summary(defaults)
    defaults["hf"]["manifest_sha256"] = "unrelated"
    with pytest.raises(ValueError, match="histories"):
        parity.default_summary(defaults)


def test_default_summary_restores_zero_errors_and_reports_disjoint_predictions():
    """Half zeros and half errors of two have median one, even in a sparse report."""
    folder = parity.REPORTS / "qwen3.8-27b"
    defaults = json.loads((folder / "defaults.json").read_text())
    stats = defaults["scoring"][-1]
    n = stats["prefill"] + stats["decode"]
    stats.update(prefill_max=2.0, nonzero=[2.0] * (n // 2), top5_shared=0, top5_exact=0, top1=0)
    lines, _ = parity.default_summary(defaults)
    assert "| Median absolute log-prob error | 0 | 0 | 1 | 0 |" in lines
    assert any("No shared tokens" in line for line in lines)


def test_sglang_native_comparison_stops_at_first_changed_token():
    """A rejoined suffix still has a different history. Ignore its scores."""
    folder = parity.REPORTS / "qwen3.8-27b"

    def read(key):
        return json.loads((folder / f"{key}.json").read_text())

    hf, nano, sg = read("hf"), read("nanosgl-2048"), read("sglang-default")
    before = list(parity.native_metrics(hf, nano, sg["hf"]))
    assert [row[0] for row in before] == [30, 31, 31, 16, 31, 31, 31]
    sg["hf"]["rows"][3]["scores"][-1] = -100
    assert list(parity.native_metrics(hf, nano, sg["hf"])) == before
    sg["hf"]["rows"][3]["scores"][len(hf["prompts"][3])] = -100
    assert list(parity.native_metrics(hf, nano, sg["hf"])) != before
    with pytest.raises(ValueError, match="engine defaults"):
        parity.native_summary(read("sglang-decode"), read)
    sg["hf"]["reference_manifest_sha256"] = "different"
    with pytest.raises(ValueError, match="SGLang reference"):
        list(parity.native_metrics(hf, nano, sg["hf"]))


def check_long_replays(reports, reference, chunk):
    """Require exact SDPA parity, while FA2 remains a measured experiment."""
    # Keep the original target IDs for the default, SGLang and FP32 comparisons.
    original = reports.pop("hf-long")
    assert original["options"]["chunk"] == chunk
    hf = reports.pop("hf-long-whole")
    assert hf["prompts"] == original["prompts"] and "chunk" not in hf["options"]
    assert hf["engine"] == "hf" and hf["long"]
    assert hf["model_commit"] == reference["model_commit"]
    assert hf["checkpoint_sha256"] == reference["checkpoint_sha256"]
    for name in ("nanosgl-long", "nanosgl-long-graphs"):
        run = reports.pop(name)
        assert run["engine"] == "nanosgl" and run["fault"] is None and run["long"]
        options = run["options"]
        assert options["overlap"] and options["max_extend_tokens"] == chunk
        assert bool(options.get("cuda_graph_bs")) == name.endswith("-graphs")
        metrics, errors = parity.verdict(run, hf, "dense")
        if name == "nanosgl-long":
            assert not errors, (metrics, errors)
        for a, b, ids in zip(run["logprobs"], hf["logprobs"], hf["prompts"], strict=True):
            assert a[: len(ids)] == b[: len(ids)]


def test_tiny_qwen3_5_roundtrip_and_cached_reference(tmp_path, monkeypatch):
    """An offline BF16 fixture must reload, tokenize, and preserve state at every seam."""
    import inspect

    import torch
    from make_tiny_checkpoints import make_qwen3_5
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, GenerationConfig, Qwen3_5ForConditionalGeneration
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

    # Use HF's CPU reference even in environments that also have FLA installed.
    for name in (
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
    ):
        monkeypatch.setattr(hf, name, inspect.unwrap(getattr(hf, name)))
    make_qwen3_5(tmp_path)
    with safe_open(tmp_path / "model.safetensors", framework="pt") as weights:
        assert any(key.startswith("model.visual.") for key in weights.keys())
        assert all(weights.get_slice(key).get_dtype() == "BF16" for key in weights.keys())
        first = "model.language_model.layers.0."
        assert weights.get_tensor(first + "linear_attn.A_log").shape == (12,)
        assert weights.get_tensor(first + "input_layernorm.weight").count_nonzero()
    tokenizer = AutoTokenizer.from_pretrained(tmp_path)
    assert len(tokenizer) == 512
    prompts = parity.prompt_texts(tokenizer)
    assert tokenizer.decode(tokenizer.encode(prompts[0])) == prompts[0]
    published = json.loads((parity.REPORTS / "tiny-qwen3-5/hf.json").read_text())
    for prompt, expected in zip(prompts, published["prompts"], strict=True):
        ids = parity.tokenize(tokenizer, prompt)
        assert ids == expected
        assert 0 < len(ids) <= 4096 - parity.STOP_BUDGET
        assert all(0 <= token <= 500 for token in ids)
    # Loading via the meta device while conftest replaces torch.tensor can leave
    # non-persistent RoPE buffers uninitialized. Build directly on the CPU here.
    config = hf.Qwen3_5Config.from_pretrained(tmp_path)
    model = Qwen3_5ForConditionalGeneration(config).eval()
    model.load_state_dict(load_file(tmp_path / "model.safetensors"))
    expected_freq = 1.0 / 10_000_000 ** (torch.arange(0, 16, 2).float() / 16)
    torch.testing.assert_close(model.model.language_model.rotary_emb.inv_freq, expected_freq)
    assert GenerationConfig.from_pretrained(tmp_path).eos_token_id == [3, 2]
    with torch.inference_mode():
        ids = torch.arange(20, 62)[None]
        expected = model(ids, use_cache=False).logits
        cache, chunks = None, []
        for chunk in ids.split([5, 17, 19, 1], dim=1):
            output = model(chunk, past_key_values=cache, use_cache=True)
            cache = output.past_key_values
            chunks.append(output.logits)
        torch.testing.assert_close(torch.cat(chunks, dim=1), expected, atol=1e-5, rtol=1e-5)

        # A five-token prompt and three fixed targets exercise four input
        # scores, one final prefill score and exactly two cached decode scores.
        monkeypatch.setattr(parity, "SCORE_TILE", 2)
        monkeypatch.setattr(parity, "MAX_NEW_TOKENS", 3)
        monkeypatch.setattr(parity, "QWEN_STOP_BUDGET", 3)
        prompt = ids[0, :5].tolist()
        excluded = parity.qwen_sampling_mask(model, tokenizer)
        row = parity.qwen_trace(model, prompt, excluded, [3, 2], unlikely=True)
        assert row["continuations"][-1] not in row["top_ids"][-1]
        sequence = torch.tensor(prompt + row["continuations"])
        logits = model(sequence[None, :-1], use_cache=False).logits[0]
        expected = logits.log_softmax(-1).gather(1, sequence[1:, None])[:, 0]
        torch.testing.assert_close(torch.tensor(row["logprobs"]), expected, atol=1e-5, rtol=1e-5)

    report = {key: [value] for key, value in row.items()}
    report.update(
        format_version=parity.QWEN_FORMAT,
        engine="hf",
        model="tiny",
        model_commit=None,
        dtype="bfloat16",
        prompts=[prompt],
        tokenized=[prompt],
        score_domain="raw_checkpoint",
        checkpoint_sha256=parity.checkpoint_digest(tmp_path),
        stop_histories=[row["natural"]],
        stop_budget=parity.QWEN_STOP_BUDGET,
    )
    report["manifest_sha256"] = parity.replay_digest(report)
    parity.validate_report(report)
    changed = copy.deepcopy(report)
    changed["prompts"][0][0] += 1
    with pytest.raises(ValueError, match="replay manifest"):
        parity.validate_report(changed)
    changed = copy.deepcopy(report)
    changed["greedy"][0].pop()
    with pytest.raises(ValueError, match="Incomplete cached continuation"):
        parity.validate_report(changed)
    changed = dict(report, long=True, stop_budget=parity.LONG_TARGETS)
    changed["manifest_sha256"] = parity.replay_digest(changed)
    with pytest.raises(ValueError, match="4K and 8K"):
        parity.validate_report(changed)
    changed = copy.deepcopy(report)
    changed["checkpoint_sha256"] = "another-checkpoint"
    changed["manifest_sha256"] = parity.replay_digest(changed)
    with pytest.raises(ValueError, match="Different manifest"):
        parity.metrics(changed, report)


def test_long_prompts_end_with_a_question_about_the_start():
    """Each question counts toward the budget, including its three padding markers."""
    for length, item in [(4096, 5), (8192, 17)]:
        text = parity.long_text(length)
        assert f"Item {item} has code {item * 7919 % 10007}." in text[:512]
        assert " X X X\nQuestion:" in text
        assert text.endswith(f"item {item}?\nAnswer: The code is")
    with pytest.raises(ValueError, match="tokenizer"):
        parity.long_prompts(SimpleNamespace(encode=list))


@pytest.mark.skipif(not os.getenv("NANOSGL_QWEN_PATH"), reason="requires local Qwen3.8 tokenizer")
def test_published_qwen_text_inputs():
    """Both the raw files and the rendered chats must recover every original prompt ID."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        os.environ["NANOSGL_QWEN_PATH"], local_files_only=True
    )
    prompts = parity.prompt_texts(tokenizer)
    standard = [parity.tokenize(tokenizer, p) for p in prompts]
    chats = json.loads((parity.TEXT_INPUTS / "chats.json").read_text())
    assert [tokenizer.encode(c["rendered"]) for c in chats] == standard[3:]
    long = [tokenizer.encode(p) for p in parity.long_prompts(tokenizer)]
    folder = parity.REPORTS / "qwen3.8-27b"
    for name, expected in [("hf", standard), ("hf-512", standard), ("hf-long", long)]:
        report = json.loads((folder / f"{name}.json").read_text())
        assert expected == report["tokenized"] == report["prompts"]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_qwen_rejects_invalid_logits_outside_the_scored_tokens(bad):
    """A hidden nonfinite tail token fails even if its own target was never requested."""
    import torch

    with pytest.raises(ValueError, match="Nonfinite raw logits"):
        parity.raw_scores(torch.tensor([[2.0, 0.0, -3.0, -5.0, -10.0, bad]]))


def test_qwen_fault_hooks_are_scoped_and_have_to_run(tmp_path, monkeypatch):
    """Each mutation changes just its intended operation and expires with the context."""
    import torch
    from make_tiny_checkpoints import make_qwen3_5
    from nanosgl.config import Config
    from nanosgl.model import GemmaRMSNorm, RotaryEmbedding

    make_qwen3_5(tmp_path)
    config = Config(str(tmp_path), cuda_graph_bs=[])
    model = torch.nn.Identity()
    model.rope = RotaryEmbedding(config.model_config, 5)
    pool = SimpleNamespace(conv=torch.ones(3, 4, 5, 3))
    engine = SimpleNamespace(
        config=config, device="cpu", max_seq_len=5, model=model, state_pool=pool
    )

    gate = torch.full((2, 6, 64), 2.0)
    original = gate.sigmoid()
    with parity.qwen_fault(engine, "silu-gate"):
        assert torch.equal(gate.sigmoid(), torch.nn.functional.silu(gate))
        assert torch.equal(gate[0].sigmoid(), original[0])
    assert torch.equal(gate.sigmoid(), original)
    norm = GemmaRMSNorm(64, 1e-6)
    norm.weight.data.zero_()
    with parity.qwen_fault(engine, "no-gemma-offset"):
        assert not norm(gate).count_nonzero()
    assert norm(gate).count_nonzero() == gate.numel()

    def width(rope, *args):
        """Observe only the table passed to the CUDA call."""
        return rope.cos_sin_cache.shape[1]

    monkeypatch.setattr(RotaryEmbedding, "forward", width)
    with parity.qwen_fault(engine, "full-rope"):
        assert model.rope.forward(None, None, None) == 64
    assert model.rope.forward(None, None, None) == 16
    metadata = SimpleNamespace(slots=torch.tensor([2, 0, -1]))
    batch = SimpleNamespace(size=2, linear_metadata=metadata, is_decode=True)
    with parity.qwen_fault(engine, "reset-conv"):
        model(batch)
    assert pool.conv[:, [1, 3]].eq(1).all() and pool.conv[:, [0, 2]].eq(0).all()
    pool.conv.fill_(1)
    model(batch)
    assert pool.conv.eq(1).all()
    with pytest.raises(ValueError, match="never executed"):
        with parity.qwen_fault(engine, "reset-conv"):
            pass


def test_qwen_run_stages_pinned_and_local_inputs_and_requires_numeric_faults(
    tmp_path, monkeypatch, reference
):
    """Run staged commands offline and prove a labelled yet undetected fault fails the run."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(parity, "ROOT", tmp_path)
    monkeypatch.setattr(parity, "MAX_NEW_TOKENS", 3)
    reference["continuations"][0][-1] = 100
    reference["logprobs"][0][-1] = -25
    reference.update(
        engine="hf",
        format_version=parity.QWEN_FORMAT,
        checkpoint_sha256="checkpoint",
        stop_histories=reference["natural"],
        stop_budget=parity.QWEN_STOP_BUDGET,
        score_domain="raw_checkpoint",
    )
    reference["manifest_sha256"] = parity.replay_digest(reference)
    commands = []
    perturb = True

    def record(command, **kwargs):
        """Simulate each engine and change only the unlikely token's log-probability."""
        assert kwargs["check"]
        args = list(map(str, command))
        commands.append(args)
        if "--qwen3-5" in args:
            return
        output = Path(args[args.index("--out") + 1])
        assert output.parent.parent == tmp_path / ".parity"
        report = copy.deepcopy(reference)
        report["engine"] = args[args.index("--engine") + 1]
        if "--fault" in args:
            report["fault"] = args[-3]
            if perturb:
                report["logprobs"][0][-1] -= 1.0
        output.write_text(json.dumps(report))

    monkeypatch.setattr(parity.subprocess, "run", record)
    assert parity.run(["tiny-qwen3-5"], faults=True) == 0
    assert commands[0][-1] == "--qwen3-5"
    assert sum("--fault" in command for command in commands) == len(parity.QWEN_FAULTS)
    for args in commands:
        if "--fault" in args:
            assert json.loads(args[args.index("--options") + 1]) == {
                "max_extend_tokens": max(map(len, reference["prompts"]))
            }
    perturb = False
    commands.clear()
    assert parity.run(["qwen3.8-27b"], faults=True) == 1
    assert commands[0][-2:] == ["--revision", parity.QWEN_MODELS["qwen3.8-27b"]["revision"]]
    assert not (tmp_path / "docs").exists()
