"""The six real requests share one reference, scoring and reuse path."""

import base64
import gzip
import json
import math
import os
import sys
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from tests import build_parity_report, parity
from tests.replay import runner, sglang
from tests.replay.inputs import (
    EXAMPLES,
    INKLING_MODEL,
    MODEL,
    prepare_generation_request,
    prepare_input_messages,
    thinking_config,
)
from tests.replay.scores import compare_with_transformers, exact_parity


@pytest.mark.parametrize("checkpoint,vocab_size", [(MODEL, 248320), (INKLING_MODEL, 200058)])
def test_published_html_matches_comparisons(tmp_path, checkpoint, vocab_size):
    model = checkpoint.split("/")[-1].lower()
    directory = build_parity_report.REPORT / model
    script = (directory / "evidence.js").read_text()
    encoded = script.split('"')[1]
    evidence = json.loads(gzip.decompress(base64.b64decode(encoded, validate=True)))
    # Replacing an input must never attach a previous conversation’s scores to it.
    measured = {row["example_name"] for row in evidence["comparisons"]["greedy"]}
    assert measured == EXAMPLES.keys()
    assert evidence["execution_mode"] == "reference"
    # Enforce the published Transformers result without loading the checkpoint in CI.
    for mode, seeds in (("greedy", [None]), ("sampling", parity.DEFAULT_SEEDS)):
        rows = evidence["comparisons"][mode]
        assert [(row["example_name"], row["seed"]) for row in rows] == [
            (name, seed) for seed in seeds for name in EXAMPLES
        ]
        for row in rows:
            assert exact_parity(row) and not row["replayed"]
            assert row["vocab_size"] == vocab_size and row["positions"] == row["exact_vocab_rows"]
            assert row["full_kl_mean"] == row["full_kl_max"] == 0
            if checkpoint == INKLING_MODEL:
                assert row["raw_logits"] == row["exact_logits"] == row["positions"] * vocab_size
                assert row["logit_max"] == 0
            # The bundle stores equal blocks once. Equal block indices therefore
            # compare the underlying raw traces without expanding the whole report.
            suffix = "greedy" if row["seed"] is None else f"sample-{row['seed']}"
            reference, candidate = (
                evidence["runs"][f"{row['example_name']}/{library}-{suffix}"]
                for library in ("transformers", "nanosgl")
            )
            if checkpoint == INKLING_MODEL:
                native = evidence["runs"][f"{row['example_name']}/sglang-{suffix}"]
                assert native["request"] == reference["request"]
                assert native.get("replay", native)["generated_ids"] == reference["generated_ids"]
                assert len(native["reply_kl"]) == row["transformers_tokens"]
                assert all(math.isfinite(kl) and kl >= 0 for kl in native["reply_kl"])
            for field in (
                "prompt_ids",
                "generated_ids",
                "logprobs",
                "top5",
                "answer",
                "stop_reason",
            ):
                assert candidate[field] == reference[field]
    for name in build_parity_report.COMPARISONS:
        assert evidence["comparisons"][name] == json.loads((directory / f"{name}.json").read_text())
    for trace in evidence["runs"].values():
        request = trace["request"]
        assert request["example_name"] in measured
        assert request == prepare_generation_request(
            request["example_name"], request["max_new_tokens"], request["seed"], model=checkpoint
        )
        if "video_frame_indices" in request:
            assert list(map(int, evidence["frames"])) == request["video_frame_indices"]
        for scores in [trace, trace["replay"]] if "replay" in trace else [trace]:
            lengths = [
                sum(len(evidence["chunks"][index]) for index in scores[key])
                for key in ("logprobs", "top5", "full_kl")
                if key in scores
            ]
            assert len(set(lengths)) == 1 and lengths[0] > 0

    output = tmp_path / "report.html"
    build_parity_report.write_standalone_report(script, output, model)
    html = output.read_text()
    assert script in html and "<script src=" not in html
    assert "data:video/mp4;base64," in html and "data:image/jpeg;base64," in html


def test_report_rejects_incomplete_or_outdated_conversations(tmp_path):
    rows = [{"example_name": name, "seed": None} for name in EXAMPLES]
    with pytest.raises(ValueError, match="all six inputs"):
        list(build_parity_report.load_runs(tmp_path, {"greedy": rows[:-1]}))

    directory = tmp_path / "france"
    directory.mkdir()
    trace = make_generation_result()
    trace["request"]["messages"][0]["content"] = "A previous system prompt"
    for library in parity.LIBRARIES:
        (directory / f"{library}-greedy.json").write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="Input or settings changed"):
        list(build_parity_report.load_runs(tmp_path, {"greedy": rows}))


def test_six_conversations(capsys):
    assert parity.main(["example", "list"]) == 0
    catalog = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in catalog] == [
        "france",
        "kv-cache",
        "alice",
        "mallard",
        "border-collie",
        "candy",
    ]
    assert thinking_config == {"enable_thinking": True, "reasoning_effort": "xhigh"}
    for example_name, example in EXAMPLES.items():
        input_messages = prepare_input_messages(example_name)
        roles = ["system", "user"] if example_name in ("france", "alice", "mallard") else ["user"]
        assert [message["role"] for message in input_messages] == roles
        assert input_messages[-1]["content"][-1]["text"] == example["question"]
    alice = EXAMPLES["alice"]
    assert "only ten inches high" in alice["question"]
    assert "exactly three inches high" in alice["question"]
    assert int(alice["expected_answer"]) == 10 - 3


@pytest.mark.skipif(not os.getenv("NANOSGL_QWEN_PATH"), reason="requires a local Qwen processor")
@pytest.mark.parametrize("example_name", EXAMPLES)
def test_prompt_ids_and_pixels_match_native_processor(example_name):
    from nanosgl.media import PromptEncoder
    from transformers import AutoConfig, AutoModelForMultimodalLM, AutoProcessor

    path = os.environ["NANOSGL_QWEN_PATH"]
    processor = AutoProcessor.from_pretrained(path)
    reference = processor.apply_chat_template(
        prepare_input_messages(example_name),
        **thinking_config,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    actual = PromptEncoder(path, processor.tokenizer).encode(
        prepare_input_messages(example_name), **thinking_config
    )
    if "media" in EXAMPLES[example_name]:
        for key, tensor in actual.inputs.items():
            assert reference[key].dtype == tensor.dtype
            assert torch.equal(reference[key], tensor)
        # Position IDs only require the configuration, so allocate no weights.
        config = AutoConfig.from_pretrained(path)
        with torch.device("meta"):
            model = AutoModelForMultimodalLM.from_config(config)
        positions, delta = model.model.get_rope_index(**reference)
        assert torch.equal(actual.rotary_positions, positions[:, 0])
        assert actual.rope_delta == delta.item()
        actual = actual.input_ids
    assert actual == reference.input_ids[0].tolist()


def test_transformers_keeps_native_generation_and_scores_hidden_prompt():
    model = Mock()
    model.device = "cpu"
    model.lm_head = torch.nn.Identity()
    model.generation_config.eos_token_id = 5  # Also accept a single configured stop ID.
    norm = model.model.language_model.norm = torch.nn.Identity()

    def generate(**kwargs):
        norm(torch.eye(6)[[2, 3]].unsqueeze(0))  # Prompt.
        norm(torch.eye(6)[[4]].unsqueeze(0))  # Decode must not replace the prompt.
        return SimpleNamespace(
            sequences=torch.tensor([[1, 2, 3, 4, 5]]),
            logits=[torch.eye(6)[[index]] for index in (3, 4, 5)],
        )

    model.generate.side_effect = generate
    from transformers import BatchEncoding

    processor = Mock()
    processor.apply_chat_template.return_value = BatchEncoding(
        {"input_ids": torch.tensor([[1, 2]])}
    )
    processor.tokenizer.convert_tokens_to_ids.return_value = 3
    processor.tokenizer.decode.return_value = "Paris"
    (result,) = runner.generate_with_transformers(
        model, processor, [prepare_generation_request("france", 8192, None)], [None]
    )
    assert model.generate.call_args.kwargs.keys() == {
        "input_ids",
        "do_sample",
        "max_new_tokens",
        "output_logits",
        "return_dict_in_generate",
    }
    assert model.generate.call_args.kwargs["do_sample"] is False
    assert result["generated_ids"] == [3, 4, 5]
    assert [ids[0] for ids, _ in result["top5"]] == [2, 3, 4, 5]


def make_generation_result(seed=None):
    targets = [2, 3, 248046] if seed is None else [3, 248046]
    return {
        "request": prepare_generation_request("france", 8192, seed),
        "prompt_ids": [1, 2],
        "generated_ids": [3, 248046],
        "answer": "Paris",
        "stop_reason": "eos",
        "logprobs": [-1.0 for _ in targets],
        "top5": [[[token, 10, 11, 12, 13], [-1.0, -2.0, -3.0, -4.0, -5.0]] for token in targets],
    }


def test_replacing_transformers_trace_invalidates_saved_full_kl():
    reference = make_generation_result()
    result = dict(reference, score_run="first", full_vocabulary={"full_kl_max": 0})
    assert "full_kl_max" not in compare_with_transformers(reference, dict(result, score_run=None))
    reference["score_run"] = "first"
    assert compare_with_transformers(reference, result)["full_kl_max"] == 0
    reference["score_run"] = "second"
    assert "full_kl_max" not in compare_with_transformers(reference, result)


def test_full_kl_requires_complete_vocabulary_evidence():
    trace = make_generation_result()
    row = compare_with_transformers(trace, deepcopy(trace))
    assert exact_parity(row, require_full_kl=False)
    assert not exact_parity(row)
    audit = {"vocab_size": 248320, "exact_vocab_rows": 3, "full_kl_mean": 0, "full_kl_max": 0}
    assert exact_parity(row | audit)
    for missing in audit:
        partial = {key: value for key, value in audit.items() if key != missing}
        assert not exact_parity(row | partial, require_full_kl=False)
    assert not exact_parity(row | dict(audit, exact_vocab_rows=2))
    assert not exact_parity(row | dict(audit, full_kl_mean=1e-9, full_kl_max=1e-9))


def test_exact_greedy_checks_every_position_and_eos():
    reference = make_generation_result()
    result = deepcopy(reference)
    row = compare_with_transformers(reference, result)
    assert row["scores_match"] and row["prefill"] == 2 and row["decode"] == 1
    for index in range(3):
        changed = deepcopy(reference)
        changed["logprobs"][index] -= 1e-7
        changed["top5"][index][1][0] -= 1e-7
        row = compare_with_transformers(reference, changed)
        assert not row["scores_match"]
        assert row["max"] == pytest.approx(1e-7)
        assert row["top5_max"] == pytest.approx(1e-7)
        assert row["top1"] == 3 and row["top5_exact"] == 2
    result["top5"][1][0][-1] = 1000
    assert not compare_with_transformers(reference, result)["scores_match"]
    result = make_generation_result()
    result["stop_reason"] = "length"
    with pytest.raises(ValueError, match="generation"):
        compare_with_transformers(reference, result)
    result = make_generation_result()
    result["generated_ids"][0] = 8
    row = compare_with_transformers(reference, result)
    assert not row["scores_match"] and not row["same_ids"]
    assert row["nanosgl_correct"] and row["transformers_correct"]


def test_sampled_replay_does_not_replace_free_answer(tmp_path):
    reference = make_generation_result(42)
    result = deepcopy(reference)
    result["generated_ids"][0] = 99
    result["top5"][0][0][0] = 99
    result["answer"] = "Lyon"
    result["replay"] = reference
    row = compare_with_transformers(reference, result)
    assert row["scores_match"] and not row["same_answer"] and not row["same_ids"]
    assert (
        parity.write_parity_report(
            [{"transformers": reference, "nanosgl": result}], tmp_path, "sampling"
        )
        == 1
    )
    assert row["nanosgl_answer"] == "Lyon"
    assert row["expected"] == "Paris"


def test_reuse_checks_generation_request_before_loading_weights(tmp_path, monkeypatch):
    output_dir = tmp_path / "france"
    output_dir.mkdir()
    command = [
        "example",
        "france",
        "--reuse",
        "transformers",
        "nanosgl",
        "--output-dir",
        str(tmp_path),
    ]
    with pytest.raises(SystemExit):
        parity.main(command)
    for library in ("transformers", "nanosgl"):
        (output_dir / f"{library}-greedy.json").write_text(json.dumps(make_generation_result()))
    assert parity.main(command) == 0
    assert json.loads((output_dir / "greedy.json").read_text())[0]["scores_match"]
    assert "Paris" in (output_dir / "greedy.md").read_text()
    monkeypatch.setitem(EXAMPLES["france"], "system", "Give a one-word answer.")
    with pytest.raises(SystemExit):
        parity.main(command)


def test_sglang_keeps_unavailable_visual_ids_out_of_score_comparison():
    from tests.replay.sglang import compare_with_sglang, extract_token_scores

    tokenizer = Mock()
    tokenizer.convert_tokens_to_ids.return_value = [21, 22]
    response = {
        "output_ids": [3, 248046],
        "meta_info": {
            "prompt_tokens": 4,
            "input_token_logprobs": [(None, 1, ""), (-1, 21, ""), (-42, 0, ""), (-1, 22, "")],
            "output_token_logprobs": [(-1, 3, ""), (-1, 248046, "")],
        },
    }
    result = extract_token_scores(response, tokenizer)
    assert result["logprobs"][1] == -42
    assert result["coverage"]["clipped_visual_prompt_positions"] == [2]
    assert result["coverage"]["scored"] == 4
    reference = make_generation_result()
    reference.update(
        request=prepare_generation_request("mallard", 8192, None), prompt_ids=[1, 21, 9, 22]
    )
    row = compare_with_sglang(reference, dict(reference, **result, version="1.0.0"))
    assert row["same_ids"] and not row["prompt_ids_match"]
    assert "positions" not in row


def test_compare_sglang_stops_at_first_different_token(tmp_path):
    output_dir = tmp_path / "france"
    output_dir.mkdir()
    reference = make_generation_result()
    result = deepcopy(reference)
    result.update(version="1.0.0", coverage={"clipped_visual_prompt_positions": []})
    result["generated_ids"] = [3, 7, 248046]
    # This prediction has identical history but a different target. Include
    # it in rank metrics only. Subsequent rows would have different histories.
    result["top5"][2] = [[7, 248046, 11, 12, 13], [-1.25, -1.5, -3.0, -4.0, -5.0]]
    result["logprobs"][2] = -1.25
    for library, trace in (("transformers", reference), ("nanosgl", reference), ("sglang", result)):
        (output_dir / f"{library}-greedy.json").write_text(json.dumps(trace))
    assert (
        parity.main(
            [
                "example",
                "france",
                "--reuse",
                "transformers",
                "nanosgl",
                "sglang",
                "--output-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert json.loads((output_dir / "sglang-greedy.json").read_text()) == result
    rows = json.loads((output_dir / "sglang-greedy-comparison.json").read_text())
    assert [row["reference"] for row in rows] == ["transformers", "nanosgl"]
    for row in rows:
        assert row["shared_generated_prefix"] == 1
        assert row["exact_logprobs"] == row["positions"] == 2
        assert row["distribution_positions"] == 3
        assert row["top1"] == row["top5_exact"] == 2
        assert row["flip_max"] == 4.25
        assert row["kl_max"] > 0
        assert not row["same_ids"]

    # Misaligned top-five scores in the shared history must fail the comparison.
    result["logprobs"][0] = -2.0
    with pytest.raises(ValueError, match="Target score"):
        sglang.compare_with_sglang(reference, result)


def test_sglang_resume_preserves_saved_draws_and_their_order(tmp_path, monkeypatch):
    runs = [
        (prepare_generation_request(name, 8192, 42), tmp_path / name)
        for name in ("france", "kv-cache", "mallard")
    ]
    saved = {runs[i][1]: make_generation_result(42) for i in (0, 2)}
    monkeypatch.setitem(
        sys.modules, "sglang", SimpleNamespace(Engine=MagicMock(), __version__="1.0.0")
    )
    monkeypatch.setattr("huggingface_hub.snapshot_download", Mock())
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", Mock())
    monkeypatch.setattr(
        sglang, "generate_with_sglang", Mock(return_value=make_generation_result(42))
    )
    sglang.run_sglang(runs, saved)
    assert [call.args[2] for call in sglang.generate_with_sglang.call_args_list] == [
        request for request, _ in runs[:2]
    ]
    assert list(tmp_path.iterdir()) == [tmp_path / "kv-cache"]
    result = json.loads((tmp_path / "kv-cache").read_text())
    assert result["example_order"] == ["france", "kv-cache", "mallard"]

    saved[tmp_path / "france"]["generated_ids"] = [42]
    with pytest.raises(ValueError, match="sample changed"):
        sglang.run_sglang(runs, saved)


def test_reasoning_counts_only_free_tokens_before_end_thinking(tmp_path):
    from tests.replay.scores import write_reasoning_report

    results = []
    for seed, ids in [(42, [248069, 9, 248046]), (123, [2, 3, 4, 248069, 5]), (456, [3, 4])]:
        result = make_generation_result(seed)
        result["generated_ids"] = ids
        result["replay"] = {"generated_ids": [3, 248069]}
        results.append({"nanosgl": result})
    write_reasoning_report(results, tmp_path)
    report = (tmp_path / "reasoning.md").read_text()
    assert "| 42 | 123 | 456 |" in report
    assert "| france | nanosgl | 0 | 3 | incomplete | 1.5 | 0–3 |" in report
    with pytest.raises(SystemExit):
        parity.main(["--temperature", "1", "--seeds", "42", "42"])


def test_sampled_reuse_only_scores_missing_reference(tmp_path, monkeypatch):
    output_dir = tmp_path / "france"
    output_dir.mkdir()
    reference = make_generation_result(42)
    sample = deepcopy(reference)
    sample["generated_ids"][0] = 99
    path = output_dir / "nanosgl-sample-42.json"
    path.write_text(json.dumps(sample))
    (output_dir / "transformers-sample-42.json").write_text(json.dumps(reference))
    collect = Mock()
    monkeypatch.setattr(parity, "run_nanosgl", collect)
    args = parity.parse_arguments(
        [
            "example",
            "france",
            "--temperature",
            "1",
            "--seeds",
            "42",
            "--resume",
            "--output-dir",
            str(tmp_path),
        ]
    )
    parity.run_models(args)
    collect.assert_called_once_with(
        [(reference["request"], path, sample, reference["generated_ids"])],
        reference=True,
        score_dir=None,
    )


def test_greedy_replay_measures_scores_without_hiding_a_wrong_reply(tmp_path):
    reference = make_generation_result()
    result = deepcopy(reference)
    result["execution_mode"] = "serving"
    result["generated_ids"][0] = 9
    result["answer"] = "Lyon"
    result["top5"][1][0][0] = 9
    result["replay"] = {key: reference[key] for key in ("generated_ids", "logprobs", "top5")}
    row = compare_with_transformers(reference, result)
    assert row["replayed"] and row["scores_match"] and row["positions"] == 3
    assert not row["same_ids"] and not row["same_answer"]
    assert (
        parity.write_parity_report(
            [{"transformers": reference, "nanosgl": result}], tmp_path, "greedy", serving=True
        )
        == 1
    )


def test_serving_traces_cannot_be_reused_as_reference(tmp_path):
    path = tmp_path / "france"
    path.mkdir()
    trace = dict(make_generation_result(), execution_mode="serving")
    (path / "nanosgl-greedy.json").write_text(json.dumps(trace))
    with pytest.raises(SystemExit, match="execution mode"):
        parity.main(
            [
                "example",
                "france",
                "--libraries",
                "nanosgl",
                "--reuse",
                "nanosgl",
                "--output-dir",
                str(tmp_path),
            ]
        )


@pytest.mark.parametrize("change", [False, True])
def test_live_suite_checks_real_trace_pairs_and_escapes_answers(tmp_path, change):
    from tests import run_parity

    traces = tmp_path / "prior" / "Qwen3.8-27B" / "france"
    traces.mkdir(parents=True)
    for library in ("transformers", "nanosgl"):
        result = make_generation_result()
        result["answer"] = "</script><em>answer</em>"
        if change and library == "nanosgl":
            result["top5"][1][0][-1] = 55
        (traces / f"{library}-greedy.json").write_text(json.dumps(result))
    args = [
        "--models",
        "Qwen/Qwen3.8-27B",
        "--examples",
        "france",
        "--temperatures",
        "0",
        "--libraries",
        "transformers",
        "nanosgl",
        "--reuse",
        "transformers",
        "nanosgl",
        "--reuse-from",
        str(tmp_path / "prior"),
        "--output-root",
        str(tmp_path / "runs"),
    ]
    assert run_parity.main(args) == int(change)
    (directory,) = (tmp_path / "runs").iterdir()
    report = json.loads((directory / "results.json").read_text())
    assert report["finished"]
    assert report["jobs"][0]["rows"][0]["status"] == ("Fail" if change else "Pass")
    page = (directory / "report.html").read_text()
    assert "</script><em>" not in page and "/* RUN_DATA */" not in page


def test_full_kl_requires_fresh_comparison():
    from tests import run_parity

    with pytest.raises(SystemExit):
        run_parity.parse_arguments(["--full-kl", "--libraries", "nanosgl"])


def test_full_kl_detects_a_change_below_the_top_five(tmp_path):
    import numpy as np

    from tests.replay.scores import compare_full_distributions

    # Swap two tail values. Neither the normalization constant nor any of the
    # top five probabilities changes, yet KL over the entire vocabulary is positive.
    reference = np.array([[8, 7, 6, 5, 4, 3, 2], [7, 6, 5, 4, 3, 2, 1]], dtype=np.float32)
    candidate = reference.copy()
    candidate[1, -2:] = reference[1, -2:][::-1]
    left, right = tmp_path / "left", tmp_path / "right"
    reference.tofile(left)
    candidate.tofile(right)
    result = compare_full_distributions(left, right, 2, raw=True)
    json.dumps(result, allow_nan=False)  # The full trace is exported verbatim.
    p = torch.tensor(reference[1], dtype=torch.float64).softmax(-1)
    assert result["full_kl"] == pytest.approx([0, (p[-2] - p[-1]).item()])
    assert (result["exact_logits"], result["raw_logits"], result["logit_max"]) == (12, 14, 1)
    with pytest.raises(ValueError, match="Unexpected full-vocabulary"):
        compare_full_distributions(left, right, 3, raw=True)
    np.array([30, -30], dtype=np.float32).tofile(left)
    np.array([30, -29], dtype=np.float32).tofile(right)
    tiny_kl = compare_full_distributions(left, right, 1, raw=True)["full_kl"][0]
    assert tiny_kl == pytest.approx(np.exp(-60) * (np.e - 2), abs=1e-36)
    reference.tofile(left)
    candidate[0, 0] = np.nan
    candidate.tofile(right)
    with pytest.raises(ValueError, match="Nonfinite"):
        compare_full_distributions(left, right, 2, raw=True)


def test_inkling_counts_only_reasoning_content():
    from tests.replay.scores import reasoning_token_count

    reply = {"request": {"model": INKLING_MODEL}, "generated_ids": [200001, 200008, 12, 13]}
    assert reasoning_token_count(reply) is None
    reply["generated_ids"] += [200010, 200001, 200004, 14, 200010, 200006]
    assert reasoning_token_count(reply) == 2


def test_inkling_reuses_the_six_inputs_and_replaces_only_the_video():
    from tests.replay.inputs import render_messages

    for name in EXAMPLES:
        request = prepare_generation_request(name, 8192, None, model=INKLING_MODEL)
        assert request["messages"] == prepare_input_messages(name, relative_paths=True)
        assert request["thinking_config"] == {"reasoning_effort": "xhigh"}
        content = render_messages(request)[-1]["content"]
        assert content[-1]["text"] == EXAMPLES[name]["question"]
        if name == "border-collie":
            assert len(content) == 9 and all(item["type"] == "image" for item in content[:-1])
            assert request["video_frame_indices"] == [0, 43, 85, 128, 171, 214, 256, 299]
        elif name == "candy":
            assert content[0]["image"].height > content[0]["image"].width
