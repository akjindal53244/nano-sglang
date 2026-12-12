"""A CPU check for the boundary between prompt scores and the first generated token."""

from types import SimpleNamespace

import multimodal
import nanosgl.engine as engine
import pytest
import torch


@pytest.mark.parametrize("chunks", [[4], [2, 2], [3, 1]])
def test_multimodal_replay_counts_each_prediction_once(chunks):
    """Even with one prompt token left, the intermediate sample must be discarded."""
    prompt = SimpleNamespace(input_ids=[2, 6, 6, 3])
    targets = [4, 1, 5]
    ids = prompt.input_ids + targets
    logits = torch.randn(len(ids) - 1, 8)

    class Decoder(torch.nn.Module):
        def forward(self, batch):
            """Expose deterministic logits as hidden states for an identity LM head."""
            return batch.rows

    decoder = Decoder()

    def generate(prompts, params):
        """Run the actual hooks without a GPU model or any checkpoint."""
        out = []
        start = 0
        for width in chunks + [1, 1]:
            end = start + width
            req = SimpleNamespace(
                input_ids=ids, cached_len=start, scheduled_len=end, is_prefill_chunk=end < 4
            )
            batch = SimpleNamespace(is_prefill=start < 4, reqs=[req], rows=logits[start:end])
            token = engine.sample(
                decoder(batch)[-1:], SimpleNamespace(excluded=None, temperatures=None)
            )
            if not req.is_prefill_chunk:
                out.append(token.item())
            start = end
        return [{"token_ids": out}]

    model = SimpleNamespace(model=decoder, lm_head=torch.nn.Identity())
    scheduler = SimpleNamespace(engine=SimpleNamespace(model=model))
    llm = SimpleNamespace(generate=generate, scheduler=scheduler)
    scores, tops = multimodal.replay(llm, prompt, targets)
    assert len(tops) == len(scores) == len(logits)
    expected = logits.log_softmax(-1)[torch.arange(len(logits)), ids[1:]]
    torch.testing.assert_close(torch.tensor(scores), expected)


def test_published_visual_replays():
    """The same tokens may describe different images. Keep pixels and the schedule explicit."""
    import json

    import parity

    folder = parity.REPORTS / "qwen3.8-27b" / "multimodal"

    def read(stem):
        return json.loads((folder / f"{stem}.json").read_text())

    whole = read("hf")
    assert whole["model_commit"] == multimodal.SPEC["revision"]
    assert whole["cases"] == [name for name, _, _ in multimodal.cases()]
    assert whole["prompts"][0] == whole["prompts"][1]
    assert whole["media"][0]["pixels_and_grids"] != whole["media"][1]["pixels_and_grids"]
    assert whole["greedy"][0] != whole["greedy"][1]
    assert [m["delta"] for m in whole["media"]] == [-60, -60, -120, -30, -90]
    assert sum(map(len, whole["logprobs"])) == 665
    for chunk, suffix in [(None, ""), (17, "-17")]:
        hf, nano = read("hf" + suffix), read("nanosgl" + suffix)
        assert hf["engine"] == "hf" and nano["engine"] == "nanosgl"
        assert hf["chunk"] == nano["chunk"] == chunk
        assert hf["media"] == whole["media"]
        assert hf["continuations"] == whole["continuations"]
        metrics, failed = parity.verdict(nano, hf, "dense")
        assert not failed and metrics["max"] == 0
        assert metrics["greedy_identical"] == 5
    different_pixels = {**whole, "media": whole["media"][::-1]}
    with pytest.raises(ValueError, match="Different media"):
        parity.verdict(different_pixels, whole, "dense")
