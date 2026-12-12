"""A CPU check for the boundary between prompt scores and the first generated token."""

import json
import os
from types import SimpleNamespace

import av
import multimodal
import nanosgl.engine as engine
import parity
import pytest
import torch
from nanosgl.distributed import DistributedInfo
from nanosgl.media import MediaPrompt


def test_hf_text_and_visual_selection_masks_holes_but_scores_raw_logits(monkeypatch):
    """Every invalid row beats the real EOS, whose ID is above the tokenizer's length."""
    config = SimpleNamespace(
        text_config=SimpleNamespace(vocab_size=10),
        image_token_id=2,
        video_token_id=3,
        vision_start_token_id=4,
        vision_end_token_id=5,
    )
    vocab = {"a": 0, "img": 2, "vid": 3, "start": 4, "end": 5, "<|vision_pad|>": 6, "eos": 8}
    tokenizer = SimpleNamespace(get_vocab=lambda: vocab)
    logits = torch.tensor([[0.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 9.0]])
    expected = logits.log_softmax(-1)
    hidden = SimpleNamespace(last_hidden_state=logits[None], past_key_values=None)
    model = SimpleNamespace(
        config=config, device="cpu", model=lambda *a, **kw: hidden, lm_head=torch.nn.Identity()
    )
    monkeypatch.setattr(parity, "MAX_NEW_TOKENS", 1)
    monkeypatch.setattr(multimodal, "STEPS", 1)
    monkeypatch.setattr(multimodal, "hf_prefill", lambda *a: hidden)
    excluded = parity.qwen_sampling_mask(model, tokenizer)
    assert (~excluded).nonzero().flatten().tolist() == [0, 8]
    text = parity.qwen_trace(model, [0], excluded, [8])
    scores, tops, generated = multimodal.hf_scores(model, None, excluded, None)
    assert text["greedy"] == generated == [8]
    assert text["finish"] == ["stop", 0]
    assert text["logprobs"] == scores == expected[:, 8].tolist()
    assert text["top_ids"][0] == tops[0][0] == [9, 1, 2, 3, 4]
    assert text["top_logprobs"][0] == tops[0][1] == expected.topk(5).values[0].tolist()
    forced, _, _ = multimodal.hf_scores(model, None, excluded, None, targets=[0])
    assert forced == expected[:, 0].tolist()


@pytest.mark.parametrize("chunks", [[4], [2, 2], [3, 1]])
@pytest.mark.parametrize("visual", [True, False])
@pytest.mark.parametrize("targets,ignore_eos", [([4, 1, 5], True), ([1], False), ([4], False)])
def test_nano_replay_counts_each_prediction_once(chunks, visual, targets, ignore_eos):
    """Even with one prompt token left, the intermediate sample must be discarded."""
    prompt = [2, 6, 6, 3]
    ids = prompt + targets
    if visual:
        prompt = MediaPrompt(prompt, torch.zeros(3, 4), 0, {})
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
        assert params.max_tokens == len(targets) and params.ignore_eos == ignore_eos
        for width in chunks + [1] * (len(targets) - 1):
            end = start + width
            req = SimpleNamespace(
                input_ids=ids, cached_len=start, scheduled_len=end, is_prefill_chunk=end < 4
            )
            batch = SimpleNamespace(is_prefill=start < 4, reqs=[req], rows=logits[start:end])
            # Captured decode replays logits without running the Python hook.
            rows = decoder(batch) if batch.is_prefill else batch.rows
            token = engine.sample(rows[-1:], SimpleNamespace(excluded=None, temperatures=None))
            if not req.is_prefill_chunk and (params.ignore_eos or token.item() != 1):
                out.append(token.item())
            start = end
        return [{"token_ids": out}]

    model = SimpleNamespace(model=decoder, lm_head=torch.nn.Identity())
    config = SimpleNamespace(world=DistributedInfo(0, 1))
    scheduler = SimpleNamespace(engine=SimpleNamespace(model=model, config=config))
    llm = SimpleNamespace(generate=generate, scheduler=scheduler)
    scores, tops, emitted = parity.replay_nanosgl(llm, prompt, targets, ignore_eos=ignore_eos)
    assert emitted == ([] if targets == [1] else targets)
    assert len(tops) == len(scores) == len(logits)
    expected = logits.log_softmax(-1)[torch.arange(len(logits)), ids[1:]]
    torch.testing.assert_close(torch.tensor(scores), expected)


def test_published_visual_replays():
    """The same tokens may describe different images. Keep pixels and the schedule explicit."""
    folder = parity.REPORTS / "qwen3.8-27b" / "multimodal"

    def read(stem):
        return json.loads((folder / f"{stem}.json").read_text())

    whole = read("hf")
    assert whole["model_commit"] == multimodal.SPEC["revision"]
    assert whole["cases"] == [name for name, _ in multimodal.cases()]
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
        metrics, failed = parity.verdict(nano, whole, "dense")
        if chunk is None:
            assert not failed, (metrics, failed)
        else:
            # Validate the chunked Transformer diagnostic without assuming a
            # specific numerical spread. The table reports the whole-prompt gap.
            parity.validate_report(hf)
    # The full MP4 crosses a 2,048-token chunk boundary.
    hf, nano = read("hf-natural"), read("nanosgl-natural")
    assert hf["model_commit"] == whole["model_commit"]
    assert hf["engine"] == "hf" and nano["engine"] == "nanosgl"
    assert hf["cases"] == nano["cases"] == [name for name, _ in multimodal.cases(True)]
    assert hf["chunk"] is None and nano["chunk"] == 2048
    assert list(map(len, hf["prompts"])) == [798, 2109]
    metrics, failed = parity.verdict(nano, hf, "dense")
    assert not failed, (metrics, failed)
    for field in ("greedy", "single_greedy"):
        changed = {**nano, field: list(reversed(nano[field]))}
        assert field in parity.verdict(changed, hf, "dense")[1]
    different_pixels = {**whole, "media": whole["media"][::-1]}
    with pytest.raises(ValueError, match="Different media"):
        parity.verdict(different_pixels, whole, "dense")


def test_playable_clip_has_the_four_exact_sampled_frames():
    """The playable RGB export can stand in for the original sequence of PNGs."""
    frames = dict(multimodal.cases())["video"][0]["content"][0]["video"]
    with av.open(str(multimodal.MEDIA / "frames.mp4")) as video:
        assert video.streams.video[0].average_rate == 24
        for actual, expected in zip(video.decode(video=0), frames, strict=True):
            assert actual.to_image().tobytes() == expected.tobytes()


@pytest.mark.skipif(not os.getenv("NANOSGL_QWEN_PATH"), reason="requires local Qwen3.8 processor")
def test_visual_files_match_published_inputs():
    """Recreate each pixel, grid, token and M-RoPE digest without loading any weights."""
    from nanosgl.media import MediaProcessor

    proc = MediaProcessor(os.environ["NANOSGL_QWEN_PATH"])
    folder = parity.REPORTS / "qwen3.8-27b" / "multimodal"
    for natural, name in [(False, "hf"), (True, "hf-natural")]:
        ref = json.loads((folder / f"{name}.json").read_text())
        for i, (case, chat) in enumerate(multimodal.cases(natural)):
            prompt = proc.prepare(chat, enable_thinking=False)
            assert case == ref["cases"][i]
            assert prompt.input_ids == ref["prompts"][i]
            assert (
                multimodal.signature(prompt.inputs, prompt.positions, prompt.delta)
                == ref["media"][i]
            )
