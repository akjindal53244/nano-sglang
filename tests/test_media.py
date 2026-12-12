"""The visual processor defines token counts, pixel order and rotary positions."""

import base64
import os
from dataclasses import replace
from fractions import Fraction
from io import BytesIO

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


def mp4_bytes(colors, rate):
    """Encode one solid-color frame per entry in the sample."""
    clip = BytesIO()
    with av.open(clip, "w", format="mp4") as output:
        stream = output.add_stream("mpeg4", rate=rate)
        stream.width = stream.height = 64
        for color in colors:
            image = Image.new("RGB", (64, 64), color)
            output.mux(stream.encode(av.VideoFrame.from_image(image)))
        output.mux(stream.encode())
    return clip.getvalue()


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
    llm.scheduler.config.hf_config = media.config
    with pytest.raises(ValueError):
        llm.generate([replace(second.args[1], inputs={})], params)
    assert llm.scheduler.submit.call_count == 2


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
    mp4.write_bytes(mp4_bytes(["blue"] * 8, rate=4))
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


def test_repeated_mp4_samples_keep_their_timestamps(media, monkeypatch):
    """Without an fps target, Qwen samples four frames from a two-frame clip."""
    monkeypatch.setattr(media.processor.video_processor, "fps", None)
    clip = mp4_bytes(["red", "blue"], rate=2)
    prompt = media.prepare(chat(uri("video/mp4", clip)))
    assert prompt.inputs["video_grid_thw"].tolist() == [[2, 4, 4]]
    rendered = media.processor.decode(prompt.input_ids)
    assert "<0.0 seconds>" in rendered and "<0.5 seconds>" in rendered
    # Each temporal patch contains the same image twice, once per sampled index.
    pixels = prompt.inputs["pixel_values_videos"].view(2, 16, 3, 2, 16, 16)
    assert torch.equal(pixels[:, :, :, 0], pixels[:, :, :, 1])
    assert not torch.equal(pixels[0], pixels[1])


def test_mp4_cannot_outgrow_its_pixel_budget(media, monkeypatch):
    """Motion JPEG allows successive frames to change the live stream dimensions."""
    clip = BytesIO()
    with av.open(clip, "w", format="mp4") as output:
        stream = output.add_stream("mjpeg", rate=2)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuvj420p"
        for i, side in enumerate([64, 64, 96, 96]):
            jpeg = BytesIO()
            Image.new("RGB", (side, side)).save(jpeg, "JPEG")
            packet = av.Packet(jpeg.getvalue())
            packet.stream = stream
            packet.time_base = Fraction(1, 2)
            packet.pts = packet.dts = i
            output.mux(packet)
    monkeypatch.setattr("nanosgl.media.MAX_PIXELS", 4 * 64 * 64)
    with pytest.raises(ValueError, match="dimensions changed"):
        media.prepare(chat(uri("video/mp4", clip.getvalue())))


@pytest.mark.parametrize("mode", ["L", "RGBA"])
def test_sampled_frames_are_converted_to_rgb(media, mode):
    """A sampled PIL sequence has the same RGB convention as decoded MP4 frames."""
    frame = Image.new(mode, (96, 64), "red")

    def pixels(image):
        prompt = media.prepare(chat({"type": "video", "video": [image, image]}))
        return prompt.inputs["pixel_values_videos"]

    assert torch.equal(pixels(frame), pixels(frame.convert("RGB")))
    assert frame.mode == mode


def test_each_clip_budgets_its_own_temporal_padding(media, monkeypatch):
    """Each video gets 128 patches. Seven frames end at 6/24 s even after padding."""
    monkeypatch.setattr("nanosgl.media.MAX_PATCHES", 256)
    frame = Image.new("RGB", (128, 128), "red")
    clips = [{"type": "video", "video": [frame] * n} for n in (5, 7)]
    prompt = media.prepare(chat(*clips))
    assert prompt.inputs["video_grid_thw"].tolist() == [[3, 6, 6], [4, 4, 4]]
    assert "<0.3 seconds>" not in media.processor.decode(prompt.input_ids)
    assert [len(clip["video"]) for clip in clips] == [5, 7]


@pytest.mark.skipif(not os.getenv("NANOSGL_QWEN_PATH"), reason="requires local Qwen3.8 processor")
def test_odd_clips_fit_the_same_grid_as_explicit_padding():
    """The checkpoint processor must count the last temporal patch before resizing."""
    processor = MediaProcessor(os.environ["NANOSGL_QWEN_PATH"])

    def grid(frame, count):
        prompt = processor.prepare(chat({"type": "video", "video": [frame] * count}))
        assert len(prompt.inputs["pixel_values_videos"]) <= 8192
        return prompt.inputs["video_grid_thw"].tolist()

    for width, height, count in [(1280, 720, 5), (1280, 720, 7), (1024, 1024, 5), (1056, 1056, 3)]:
        frame = Image.new("RGB", (width, height), "red")
        assert grid(frame, count) == grid(frame, count + 1)


@pytest.mark.parametrize(
    "part",
    [
        {"type": "image_url", "image_url": {"url": "file:///tmp/no.png"}},
        {"type": "video_url", "video_url": "https://example.org/test.mp4"},
        {"type": "image_url", "image_url": "data:image/png;base64,??"},
        {"type": "image_url", "image_url": {}},
        {"type": "video"},
        {"type": "text", "text": None},
        {},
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


def test_template_errors_are_invalid_input(media, monkeypatch):
    """A rejected chat turn is a request error, even when the template rejects it."""
    monkeypatch.setattr(media.processor, "chat_template", "{{ raise_exception('invalid turn') }}")
    with pytest.raises(ValueError, match="invalid turn"):
        media.prepare(chat({"type": "image", "image": Image.new("RGB", (64, 64))}))


@pytest.mark.parametrize("error", [RuntimeError, KeyError, TypeError, AttributeError])
def test_processor_failures_are_not_reported_as_bad_media(media, monkeypatch, error):
    """A broken processor contract must surface as an internal error."""
    from transformers import Qwen3_5Model

    def fail(*args, **kwargs):
        raise error("processor failed")

    monkeypatch.setattr(Qwen3_5Model, "get_rope_index", fail)
    with pytest.raises(error, match="processor failed"):
        media.prepare(chat({"type": "image", "image": Image.new("RGB", (64, 64))}))


def test_malformed_processor_output(media):
    """The grid, number of patches, placeholder count and positions must agree."""
    prompt = media.prepare(chat({"type": "image", "image": Image.new("RGB", (64, 64))}))
    for key, value in [
        ("pixel_values", prompt.inputs["pixel_values"][:-1]),
        ("image_grid_thw", torch.tensor([[1, 3, 4]])),
        ("image_grid_thw", torch.tensor([[1, 2**32, 2**32]])),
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
