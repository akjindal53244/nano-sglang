"""The visual processor defines token counts, pixel order and rotary positions."""

import base64
from dataclasses import replace

import av
import pytest
import torch
from make_tiny_checkpoints import make_qwen3_5
from nanosgl.core import SamplingParams
from nanosgl.llm import LLM
from nanosgl.media import MediaProcessor, MediaPrompt, PromptEncoder
from PIL import Image


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    """No external tokenizer, network or GPU is needed."""
    path = tmp_path_factory.mktemp("vision")
    make_qwen3_5(path)
    return MediaProcessor(path)


def chat(*blocks):
    """A user message with structured content and some ordinary text."""
    return [{"role": "user", "content": [*blocks, {"type": "text", "text": "Describe."}]}]


def uri(mime, payload):
    """Represent the same file as an inline HTTP chat attachment."""
    kind = mime.split("/")[0] + "_url"
    url = f"data:{mime};base64," + base64.b64encode(payload).decode()
    return {"type": kind, kind: {"url": url}}


def test_grid_and_decode_offset(media):
    """A 64 by 96 image yields six tokens but advances the rotary clock by three."""
    image = Image.new("RGB", (96, 64), "red")
    messages = chat({"type": "image", "image": image})
    messages.insert(0, {"role": "system", "content": "Use few words."})
    prompt = media.prepare(messages)
    assert messages[1]["content"][0]["image"] is image
    assert prompt.inputs["image_grid_thw"].tolist() == [[1, 4, 6]]
    assert prompt.inputs["pixel_values"].shape == (24, 1536)
    start = prompt.input_ids.index(media.config.image_token_id)
    assert (prompt.positions[:, start : start + 6] - start).tolist() == [
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 1],
        [0, 1, 2, 0, 1, 2],
    ]
    assert prompt.delta == -3
    assert prompt.positions[:, -1].tolist() == [len(prompt) - 4] * 3


def test_offline_chat_prepares_the_whole_batch_before_submission(media):
    """Keep media paired with its IDs, including when a text request shares the batch."""
    from unittest.mock import Mock

    llm = object.__new__(LLM)
    llm.tokenizer = media.processor.tokenizer
    llm.encoder = PromptEncoder("unused", llm.tokenizer)
    llm.encoder.media = media
    llm.scheduler = Mock(idle=True)
    text = [{"role": "user", "content": "Hello"}]
    image = chat({"type": "image", "image": Image.new("RGB", (96, 64), "red")})
    params = SamplingParams(max_tokens=2)
    with pytest.raises(ValueError):
        llm.chat([text, chat({"type": "video", "video": []})], params)
    llm.scheduler.submit.assert_not_called()
    llm.chat([text, image], params, enable_thinking=False)
    first, second = llm.scheduler.submit.call_args_list
    assert isinstance(first.args[1], list)
    assert isinstance(second.args[1], MediaPrompt)
    assert second.args[1].delta == -3


def test_multiple_images_and_video_match_hf(media):
    """Image and video grids have independent row orders inside one chat."""
    red = Image.new("RGB", (96, 64), "red")
    blue = Image.new("RGB", (64, 96), "blue")
    messages = chat(
        {"type": "image", "image": red},
        {"type": "video", "video": [red] * 5},
        {"type": "image", "image": blue},
    )
    prompt = media.prepare(messages)
    reference = media.processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"do_sample_frames": False},
    )
    assert prompt.input_ids == reference.input_ids[0].tolist()
    assert prompt.inputs["image_grid_thw"].tolist() == [[1, 4, 6], [1, 6, 4]]
    assert prompt.inputs["video_grid_thw"].tolist() == [[3, 4, 6]]
    for key, tensor in prompt.inputs.items():
        assert torch.equal(tensor, reference[key]), key


def test_local_and_inline_files(media, tmp_path):
    """Exercise actual MP4 decoding, timestamps and PNG transport."""
    image = Image.new("RGB", (64, 64), "blue")
    png, mp4 = tmp_path / "img.png", tmp_path / "clip.mp4"
    image.save(png)
    with av.open(str(mp4), mode="w") as output:
        stream = output.add_stream("mpeg4", rate=4)
        stream.width = stream.height = 64
        for _ in range(8):
            output.mux(stream.encode(av.VideoFrame.from_image(image)))
        output.mux(stream.encode())
    local = media.prepare(chat({"type": "image", "image": png}, {"type": "video", "video": mp4}))
    inline = media.prepare(
        chat(uri("image/png", png.read_bytes()), uri("video/mp4", mp4.read_bytes()))
    )
    assert inline.input_ids == local.input_ids
    assert inline.inputs["video_grid_thw"].tolist() == [[2, 4, 4]]
    # Qwen samples the original frames [0, 2, 5, 7] at 4 fps, then pairs them.
    rendered = media.processor.decode(inline.input_ids)
    assert "<0.2 seconds>" in rendered and "<1.5 seconds>" in rendered
    for key, tensor in local.inputs.items():
        assert torch.equal(tensor, inline.inputs[key]), key


@pytest.mark.parametrize(
    "part",
    [
        {"type": "image_url", "image_url": {"url": "file:///tmp/no.png"}},
        {"type": "video_url", "video_url": "https://example.org/test.mp4"},
        {"type": "image_url", "image_url": "data:image/png;base64,??"},
        uri("image/png", b"bad"),
        uri("video/mp4", b"bad"),
        {"type": "video", "video": []},
        {"type": "audio", "audio": "file.ogg"},
        {"type": "text", "text": "<|vision_start|>"},
        {"type": "text", "text": "<|video_pad|>"},
    ],
)
def test_bad_content_rejected_before_scheduling(media, part):
    """Raw media markers and arbitrary URL fetches are not attachments."""
    image = {"type": "image", "image": Image.new("RGB", (64, 64))}
    with pytest.raises(ValueError):
        media.prepare(chat(image, part))


def test_malformed_processor_output(media):
    """The grid, number of patches, placeholder count and positions must agree."""
    prompt = media.prepare(chat({"type": "image", "image": Image.new("RGB", (64, 64))}))
    for key, value in [
        ("pixel_values", prompt.inputs["pixel_values"][:-1]),
        ("image_grid_thw", torch.tensor([[1, 3, 4]])),
        ("mm_token_type_ids", torch.zeros(1, len(prompt), dtype=torch.long)),
    ]:
        with pytest.raises(ValueError):
            replace(prompt, inputs={**prompt.inputs, key: value}).validate(media.config)
    with pytest.raises(ValueError):
        replace(prompt, delta=prompt.delta + 1).validate(media.config)
    with pytest.raises(ValueError):
        replace(prompt, positions=prompt.positions[:2]).validate(media.config)


def test_grid_order_and_shared_budget(media, monkeypatch):
    """Reject swapped grids even if their sum is right. Bound all media together."""
    images = [{"type": "image", "image": Image.new("RGB", size)} for size in [(64, 64), (96, 64)]]
    prompt = media.prepare(chat(*images))
    grid = prompt.inputs["image_grid_thw"]
    with pytest.raises(ValueError, match="placeholders"):
        replace(prompt, inputs={**prompt.inputs, "image_grid_thw": grid.flip(0)}).validate(
            media.config
        )
    monkeypatch.setattr("nanosgl.media.MAX_PATCHES", 32)
    with pytest.raises(ValueError, match="patches"):
        prompt.validate(media.config)
    assert len(media.prepare(chat(*images)).inputs["pixel_values"]) <= 32
    with pytest.raises(ValueError, match="eight"):
        media.prepare(chat(*images * 5))
