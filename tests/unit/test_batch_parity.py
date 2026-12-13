"""Align native batched scores even when prompts and responses have different lengths."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from nanosgl import engine, model
from nanosgl.core import Batch, Request, SamplingParams
from transformers import AutoModelForMultimodalLM, AutoProcessor, BatchFeature

from tests import batch_parity, run_parity
from tests.replay import runner
from tests.replay.inputs import MODEL, MODELS, prepare_generation_request
from tests.replay.scores import exact_parity, record_token_scores


@pytest.mark.parametrize("seed", [None, 42])
def test_unpadded_prompt_scores_and_per_row_eos(tmp_path, monkeypatch, seed):
    """One batched generation. Left padding, EOS padding and one extra decode must disappear."""
    marker = MODELS[MODEL]["end_thinking_id"]
    eos, pad = MODELS[MODEL]["eos_ids"]
    prompts = [[1, 2], [3, 4, 5]]
    inputs = torch.tensor([[pad, 1, 2], [3, 4, 5]])
    replies = torch.tensor([[marker, 7, eos, pad], [8, marker, 9, pad]])
    vocab = 248320
    # A different next-token distribution at every row exposes an off-by-one.
    hidden = torch.zeros((2, 3, vocab))
    hidden.scatter_(2, inputs.roll(-1, dims=1).unsqueeze(-1), 12.0)
    logits = torch.zeros((4, 2, vocab))
    logits.scatter_(2, replies.T.unsqueeze(-1), 12.0)
    tokenizer = Mock()
    tokenizer.convert_tokens_to_ids.return_value = marker
    tokenizer.decode.return_value = "answer"
    norm = torch.nn.Identity()

    def generate(**kwargs):
        norm(hidden)  # Trigger the actual last-layer hook.
        return SimpleNamespace(sequences=torch.cat([inputs, replies], dim=1), logits=logits)

    processor = Mock(tokenizer=tokenizer)
    processor.apply_chat_template.return_value = BatchFeature(
        data={"input_ids": inputs, "attention_mask": inputs != pad}
    )
    reference = Mock(
        dtype=torch.bfloat16, device="cpu", generate=generate, lm_head=torch.nn.Identity()
    )
    reference.model.language_model.norm = reference.norm = norm
    reference.generation_config.eos_token_id = [eos, pad]
    monkeypatch.setattr(AutoProcessor, "from_pretrained", Mock(return_value=processor))
    monkeypatch.setattr(AutoModelForMultimodalLM, "from_pretrained", Mock(return_value=reference))
    monkeypatch.setattr("huggingface_hub.snapshot_download", Mock(return_value="checkpoint"))
    # Keep the fake models in this process, and exercise both runners and the report.
    monkeypatch.setattr(batch_parity, "run_transformers_isolated", runner.run_transformers)

    # Reproduce packed prefill, decode with a finished row, and overlap after EOS.
    def forward_batch(batch):
        if batch.is_prefill:
            first = batch.requests[0]
            chunk = hidden[:, first.cached_len : first.scheduled_len]
            model.add_and_normalize(norm, chunk.flatten(0, 1), None)
        engine.sample(next(steps), None)

    def generate_batch(encoded, params):
        assert list(encoded) == prompts
        rows = [Request(i, ids, SamplingParams()) for i, ids in enumerate(inputs.tolist())]
        rows[0].left_padding = 1
        # First chunk covers only padding in row 0 and a real token in row 1.
        for index in range(-1, 5):
            batch = Batch(rows, "prefill" if index <= 0 else "decode")
            for row in rows:
                row.scheduled_len = 1 if index < 0 else row.prompt_len + index
            batch.uniform = True
            batch.emits_token = [index >= 0] * 2
            runtime.forward_batch(batch)
            for row in rows:
                row.advance_after_forward()
        return [{"token_ids": [marker, 7]}, {"token_ids": [8, marker, 9]}]

    steps = iter([logits[0], *logits, logits[0]])
    runtime = SimpleNamespace(model=reference, forward_batch=forward_batch)
    llm = Mock(tokenizer=tokenizer, generate=generate_batch)
    llm.encoder.encode.side_effect = prompts
    llm.scheduler.engine = runtime
    llm.scheduler.config.model_config.vocab_size = vocab
    llm.scheduler.config.max_extend_tokens = 2048
    monkeypatch.setattr("nanosgl.llm.LLM", Mock(return_value=nullcontext(llm)))
    llm.scheduler.eos_token_ids = {eos, pad}
    monkeypatch.setattr(engine, "sample", lambda scores, _: scores.argmax(-1))
    monkeypatch.setattr(model, "add_and_normalize", lambda _, x, residual: (x, residual))
    args = ["--mixed", "--output-root", str(tmp_path)]
    if seed is not None:
        args.extend(["--temperatures", "1", "--seeds", str(seed)])
    assert run_parity.main(args) == 0
    (directory,) = tmp_path.iterdir()
    report = json.loads((directory / "results.json").read_text())
    (job,) = report["jobs"]
    assert job["status"] == "Pass" and len(job["rows"]) == 2
    assert report["libraries"] == ["transformers", "nanosgl"]
    assert (directory / "report.html").is_file()
    folder = directory / f"mixed-b2-{seed if seed is not None else 'greedy'}"
    for i, comparison in enumerate(job["rows"]):
        result = json.loads((folder / f"nanosgl-{i}.json").read_text())
        assert exact_parity(comparison)
        assert result["prompt_ids"] == prompts[i]
        assert result["generated_ids"] == replies[i, : 3 + i].tolist()
        assert result["reasoning_tokens"] == i
        assert comparison["positions"] == 3 + i + (1 + i if seed is None else 0)
        assert all(
            ids[0] == token
            for (ids, _), token in zip(
                result["top5"][-3 - i :], result["generated_ids"], strict=True
            )
        )


def test_first_sample_disagrees_but_its_full_kl_is_measured(tmp_path):
    request = prepare_generation_request("france", 2, 42)
    reference = runner.new_trace(request, [10, 20])
    candidate = runner.new_trace(request, [10, 20])
    paths = tmp_path / "reference", tmp_path / "candidate"
    for index, trace in enumerate((reference, candidate)):
        trace.update(generated_ids=[index, 2], answer="", stop_reason="length")
        scores = torch.tensor([[0.0, -1.0, -2.0, -3.0, -4.0, -5.0]] * 2)
        scores[:, 5] -= index
        with paths[index].open("wb") as output:
            record_token_scores(
                scores, torch.tensor([index, 2]), trace["logprobs"], trace["top5"], output
            )
    row = batch_parity.compare_row(reference, candidate, paths, 6)
    assert not exact_parity(row)
    assert row["positions"] == 0 and row["distribution_positions"] == 1
    assert row["full_kl_max"] > 0
    with pytest.raises(ValueError, match="Incomplete full-vocabulary scores"):
        batch_parity.compare_row(reference, candidate, paths, 6)


def test_live_batch_suite_exits_nonzero_on_either_temperature(tmp_path, monkeypatch):
    run_batches = Mock(side_effect=[[{"status": "Pass"}], [{"status": "Fail"}]])
    monkeypatch.setattr(batch_parity, "run_batches", run_batches)
    result = run_parity.main(
        ["--batch-sizes", "2", "4", "--temperatures", "0", "1", "--output-root", str(tmp_path)]
    )
    assert result == 1
    assert [call.args[2] for call in run_batches.call_args_list] == [0, 1]
    args, _, _ = run_batches.call_args.args
    assert args.batch_sizes == [2, 4] and args.full_kl


def test_batch_exception_is_visible_and_next_temperature_still_runs(tmp_path, monkeypatch):
    jobs = Mock(side_effect=[TypeError("unexpected option"), [{"status": "Pass"}]])
    monkeypatch.setattr(batch_parity, "run_batches", jobs)
    assert (
        run_parity.main(["--mixed", "--temperatures", "0", "1", "--output-root", str(tmp_path)])
        == 1
    )
    (directory,) = tmp_path.iterdir()
    report = json.loads((directory / "results.json").read_text())
    greedy, sampling = report["jobs"]
    assert report["finished"] and (greedy["status"], sampling["status"]) == ("Error", "Pass")
    assert "Traceback" in (directory / greedy["log"]).read_text()
    assert "TypeError: unexpected option" in (directory / "report.html").read_text()


def test_batch_options_preserve_shortcut_and_reject_unsupported_combinations():
    shortcut = run_parity.parse_arguments(["--temperature", "1.0"], batch=True)
    assert shortcut.batch_sizes == [2] and shortcut.temperatures == [1]
    assert shortcut.examples == ["france", "kv-cache"]
    assert run_parity.parse_arguments(["--mixed"]).batch
    for options in (
        ["--no-full-kl"],
        ["--serving"],
        ["--libraries", "sglang"],
        ["--batch-sizes", "0"],
    ):
        with pytest.raises(SystemExit):
            run_parity.parse_arguments(options, batch=True)
