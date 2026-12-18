"""The visual processor defines token counts, pixel order and rotary positions."""

import base64
import os
import weakref
from ctypes.util import find_library
from dataclasses import replace
from fractions import Fraction
from io import BytesIO
from types import SimpleNamespace

import av
import pytest
import torch
from nanosgl.core import SamplingParams
from nanosgl.llm import LLM
from nanosgl.media import MediaPrompt, PromptEncoder
from PIL import Image, ImageOps


@pytest.fixture(scope="module")
def media(tiny_qwen_path):
    return PromptEncoder(tiny_qwen_path)


def make_chat_messages(*blocks):
    """A user message with structured content and some ordinary text."""
    return [{"role": "user", "content": [*blocks, {"type": "text", "text": "Describe."}]}]


def check_sampled_chat(media, messages):
    """Give both processors the same sampled PIL frames and compare the full inputs."""
    # Qwen3.8's native template defaults to xhigh. Select it explicitly in nanosgl.
    prompt = media.encode(messages, reasoning_effort="xhigh")
    reference = media.processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"do_sample_frames": False},
    )
    assert prompt.input_ids == reference.input_ids[0].tolist()
    for key, tensor in prompt.inputs.items():
        assert torch.equal(tensor, reference[key]), key
    return prompt


def make_inline_attachment(mime_type, payload):
    """Represent the same file as an inline HTTP chat attachment."""
    block_type = mime_type.split("/")[0] + "_url"
    url = f"data:{mime_type};base64," + base64.b64encode(payload).decode()
    return {"type": block_type, block_type: {"url": url}}


def check_file_chat(media, path, mime_type):
    """Both a file path and its inline upload should match the native file processor."""
    media_type = mime_type.split("/")[0]
    reference = media.processor.apply_chat_template(
        make_chat_messages({"type": media_type, "url": str(path)}),
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    for block in (
        {"type": media_type, media_type: path},
        make_inline_attachment(mime_type, path.read_bytes()),
    ):
        prompt = media.encode(make_chat_messages(block))
        assert prompt.input_ids == reference.input_ids[0].tolist()
        for key, tensor in prompt.inputs.items():
            assert torch.equal(tensor, reference[key]), key


def encode_mp4(frames, frame_rate, rotation=0):
    """Encode PIL frames, optionally adding a phone-style display rotation."""
    clip = BytesIO()
    with av.open(clip, "w", format="mp4") as output:
        stream = output.add_stream("mpeg4", rate=frame_rate)
        stream.codec_context.width, stream.codec_context.height = frames[0].size
        if rotation:
            stream.set_display_rotation(rotation)
        for image in frames:
            output.mux(stream.encode(av.VideoFrame.from_image(image)))
        output.mux(stream.encode())
    return clip.getvalue()


def test_grid_and_decode_offset(media):
    """A 64 by 96 image yields six tokens but advances the rotary clock by three."""
    image = Image.new("RGB", (96, 64), "red")
    messages = make_chat_messages({"type": "image", "image": image})
    messages.insert(0, {"role": "system", "content": "Use few words."})
    prompt = media.encode(messages)
    assert messages[1]["content"][0]["image"] is image
    assert prompt.inputs["image_grid_thw"].tolist() == [[1, 4, 6]]
    assert prompt.inputs["pixel_values"].shape == (24, 1536)
    start = prompt.input_ids.index(media.config.image_token_id)
    assert (prompt.rotary_positions[:, start : start + 6] - start).tolist() == [
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 1],
        [0, 1, 2, 0, 1, 2],
    ]
    assert prompt.rope_delta == -3
    assert prompt.rotary_positions[:, -1].tolist() == [len(prompt) - 4] * 3


def test_offline_chat_prepares_the_whole_batch_before_submission(media):
    """Keep media paired with its IDs, including when a text request shares the batch."""
    from unittest.mock import Mock

    llm = object.__new__(LLM)
    llm.encoder, llm.tokenizer = media, media.tokenizer
    llm.scheduler = Mock(idle=True)
    llm.scheduler.config.hf_config = media.config
    text_chat = [{"role": "user", "content": "Hello"}]
    image_chat = make_chat_messages({"type": "image", "image": Image.new("RGB", (96, 64), "red")})
    sampling_params = SamplingParams(max_tokens=2)
    with pytest.raises(ValueError):
        llm.chat([text_chat, make_chat_messages({"type": "video", "video": []})], sampling_params)
    with pytest.raises(ValueError, match="one SamplingParams per prompt"):
        llm.chat([text_chat, image_chat], [sampling_params, None])
    llm.scheduler.submit.assert_not_called()
    llm.chat([text_chat, image_chat], sampling_params, enable_thinking=False)
    text_submission, image_submission = llm.scheduler.submit.call_args_list
    assert isinstance(text_submission.args[1], list)
    assert isinstance(image_submission.args[1], MediaPrompt)
    assert image_submission.args[1].rope_delta == -3
    llm.scheduler.config.hf_config = media.config
    with pytest.raises(ValueError):
        llm.generate([replace(image_submission.args[1], inputs={})], sampling_params)
    assert llm.scheduler.submit.call_count == 2


def test_offline_chat_releases_pixels_after_prefill(media):
    """The offline prompt list should not keep large pixel tensors through decode."""
    llm = object.__new__(LLM)
    llm.encoder, llm.tokenizer = media, media.tokenizer
    pixel_refs = []

    def submit(request_id, prompt, params):
        pixel_refs.append(weakref.ref(prompt.inputs["pixel_values"]))
        llm.scheduler.idle = False

    def step():
        assert len(pixel_refs) == 2 and all(ref() is None for ref in pixel_refs)
        llm.scheduler.idle = True
        return []

    llm.scheduler = SimpleNamespace(
        idle=True,
        submit=submit,
        step=step,
        plan_offline_batch=lambda: None,
        config=SimpleNamespace(hf_config=media.config),
    )
    chat = make_chat_messages({"type": "image", "image": Image.new("RGB", (64, 64))})
    llm.chat([chat, chat], SamplingParams())


def test_multiple_images_and_video_match_hf(media):
    """Image and video grids have independent row orders inside one chat."""
    red = Image.new("RGB", (96, 64), "red")
    blue = Image.new("RGB", (64, 96), "blue")
    messages = make_chat_messages(
        {"type": "image", "image": red},
        {"type": "video", "video": [red] * 5},
        {"type": "image", "image": blue},
    )
    prompt = check_sampled_chat(media, messages)
    assert prompt.inputs["image_grid_thw"].tolist() == [[1, 4, 6], [1, 6, 4]]
    assert prompt.inputs["video_grid_thw"].tolist() == [[3, 4, 6]]


def test_local_and_inline_files(media, tmp_path):
    """Exercise actual MP4 decoding, timestamps and PNG transport."""
    image = Image.new("RGB", (64, 64), "blue")
    image_path, video_path = tmp_path / "img.png", tmp_path / "clip.mp4"
    image.save(image_path)
    video_path.write_bytes(encode_mp4([image] * 8, frame_rate=4))
    local = media.encode(
        make_chat_messages(
            {"type": "image", "image": image_path}, {"type": "video", "video": video_path}
        )
    )
    inline = media.encode(
        make_chat_messages(
            make_inline_attachment("image/png", image_path.read_bytes()),
            make_inline_attachment("video/mp4", video_path.read_bytes()),
        )
    )
    assert inline.input_ids == local.input_ids
    assert inline.inputs["video_grid_thw"].tolist() == [[2, 4, 4]]
    # Qwen samples the original frames [0, 2, 5, 7] at 4 fps, then pairs them.
    rendered = media.processor.decode(inline.input_ids)
    assert "<0.2 seconds>" in rendered and "<1.5 seconds>" in rendered
    for key, tensor in local.inputs.items():
        assert torch.equal(tensor, inline.inputs[key]), key


def test_mp4_timestamps_use_presentation_duration(media):
    """The 300-frame clip spans 10.01 s. Qwen writes one timestamp per frame pair."""
    from tests.replay.inputs import EXAMPLES

    clip = EXAMPLES["border-collie"]["media"]
    local = media.encode(make_chat_messages({"type": "video", "video": clip}))
    inline = media.encode(
        make_chat_messages(make_inline_attachment("video/mp4", clip.read_bytes()))
    )
    assert local.input_ids == inline.input_ids
    rendered = media.processor.decode(local.input_ids)
    assert "<0.3 seconds>" in rendered and "<9.7 seconds>" in rendered


@pytest.mark.parametrize("orientation", [3, 6])  # 180° and 90° clockwise.
def test_jpeg_orientation_matches_transformers(media, tmp_path, orientation):
    """File and upload follow the installed processor. Offline PIL always honors EXIF."""
    path = tmp_path / "sideways.jpg"
    exif = Image.Exif()
    exif[274] = orientation
    image = Image.new("RGB", (96, 64), "red")
    image.paste("blue", (0, 0, 48, 64))  # A half turn changes pixels but preserves the grid.
    image.save(path, exif=exif)
    check_file_chat(media, path, "image/jpeg")
    with Image.open(path) as image:
        prompt = media.encode(make_chat_messages({"type": "image", "image": image}))
        reference = media.processor.image_processor(
            images=ImageOps.exif_transpose(image), return_tensors="pt"
        )
    assert torch.equal(prompt.inputs["pixel_values"], reference.pixel_values)
    assert torch.equal(prompt.inputs["image_grid_thw"], reference.image_grid_thw)


@pytest.mark.skipif(not find_library("avcodec"), reason="TorchCodec needs FFmpeg")
@pytest.mark.parametrize("rotation", [90, -90, 180])
def test_mp4_display_rotation_matches_transformers(media, tmp_path, rotation):
    """The grid detects a sideways clip. Two colors also catch an upside-down frame."""
    image = Image.new("RGB", (96, 64), "red")
    image.paste("blue", (0, 0, 48, 64))
    path = tmp_path / "phone.mp4"
    path.write_bytes(encode_mp4([image] * 4, frame_rate=2, rotation=rotation))
    check_file_chat(media, path, "video/mp4")


def test_repeated_mp4_samples_keep_their_timestamps(media, monkeypatch):
    """Without an fps target, Qwen samples four frames from a two-frame clip."""
    monkeypatch.setattr(media.processor.video_processor, "fps", None)
    frames = [Image.new("RGB", (64, 64), color) for color in ("red", "blue")]
    clip = encode_mp4(frames, frame_rate=2)
    prompt = media.encode(make_chat_messages(make_inline_attachment("video/mp4", clip)))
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
        stream.codec_context.width = stream.codec_context.height = 64
        stream.codec_context.pix_fmt = "yuvj420p"
        for frame_index, side in enumerate([64, 64, 96, 96]):
            jpeg = BytesIO()
            Image.new("RGB", (side, side)).save(jpeg, "JPEG")
            packet = av.Packet(jpeg.getvalue())
            packet.stream = stream
            packet.time_base = Fraction(1, 2)
            packet.pts = packet.dts = frame_index
            output.mux(packet)
    monkeypatch.setattr("nanosgl.media.MAX_PIXELS", 4 * 64 * 64)
    with pytest.raises(ValueError, match="dimensions changed"):
        media.encode(make_chat_messages(make_inline_attachment("video/mp4", clip.getvalue())))


@pytest.mark.parametrize("mode", ["L", "RGBA"])
def test_sampled_frames_are_converted_to_rgb(media, mode):
    """A sampled PIL sequence has the same RGB convention as decoded MP4 frames."""
    frame = Image.new(mode, (96, 64), "red")

    def get_video_pixels(image):
        prompt = media.encode(make_chat_messages({"type": "video", "video": [image, image]}))
        return prompt.inputs["pixel_values_videos"]

    assert torch.equal(get_video_pixels(frame), get_video_pixels(frame.convert("RGB")))
    assert frame.mode == mode


def test_sampled_frames_must_share_dimensions(media):
    frames = [Image.new("RGB", size) for size in ((96, 64), (64, 96))]
    with pytest.raises(ValueError, match="same dimensions"):
        media.encode(make_chat_messages({"type": "video", "video": frames}))


def test_processor_pads_video_after_resizing(media):
    """Five frames fit the checkpoint's size limit before padding to six."""
    frame = Image.new("RGB", (512, 512), "red")
    clips = [{"type": "video", "video": [frame] * frame_count} for frame_count in (5, 7)]
    prompt = check_sampled_chat(media, make_chat_messages(*clips))
    assert "<0.3 seconds>" not in media.processor.decode(prompt.input_ids)
    assert [len(clip["video"]) for clip in clips] == [5, 7]


@pytest.mark.skipif(not os.getenv("NANOSGL_QWEN_PATH"), reason="requires local Qwen3.8 processor")
def test_large_media_match_checkpoint_processor():
    """Large stills and odd-length videos use the checkpoint's normal grid."""
    processor = PromptEncoder(os.environ["NANOSGL_QWEN_PATH"])
    messages = make_chat_messages(
        {"type": "image", "image": Image.new("RGB", (1536, 1536), "red")},
        {"type": "video", "video": [Image.new("RGB", (1024, 1024), "blue")] * 5},
    )
    check_sampled_chat(processor, messages)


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
        make_inline_attachment("image/png", b"bad"),
        make_inline_attachment("video/mp4", b"bad"),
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
        media.encode(make_chat_messages(image, part))


def test_template_errors_are_invalid_input(media, monkeypatch):
    """A rejected chat turn is a request error, even when the template rejects it."""
    monkeypatch.setattr(media.processor, "chat_template", "{{ raise_exception('invalid turn') }}")
    with pytest.raises(ValueError, match="invalid turn"):
        media.encode(make_chat_messages({"type": "image", "image": Image.new("RGB", (64, 64))}))


@pytest.mark.parametrize("error", [RuntimeError, KeyError, TypeError, AttributeError])
def test_processor_failures_are_not_reported_as_bad_media(media, monkeypatch, error):
    """A broken processor contract must surface as an internal error."""
    from transformers import Qwen3_5Model

    def fail(*args, **kwargs):
        raise error("processor failed")

    monkeypatch.setattr(Qwen3_5Model, "get_rope_index", fail)
    with pytest.raises(error, match="processor failed"):
        media.encode(make_chat_messages({"type": "image", "image": Image.new("RGB", (64, 64))}))


def test_malformed_processor_output(media):
    """The grid, number of patches, placeholder count and positions must agree."""
    prompt = media.encode(
        make_chat_messages({"type": "image", "image": Image.new("RGB", (64, 64))})
    )
    for key, value in [
        ("pixel_values", prompt.inputs["pixel_values"][:-1]),
        ("image_grid_thw", torch.tensor([[1, 1, 16]])),  # Right area, no 2 × 2 groups.
        ("image_grid_thw", torch.tensor([[1, 2**32, 2**32]])),
        ("mm_token_type_ids", torch.zeros(1, len(prompt), dtype=torch.long)),
    ]:
        with pytest.raises(ValueError):
            replace(prompt, inputs={**prompt.inputs, key: value}).validate(media.config)
    with pytest.raises(ValueError):
        replace(prompt, rope_delta=prompt.rope_delta + 1).validate(media.config)
    with pytest.raises(ValueError):
        replace(prompt, rotary_positions=prompt.rotary_positions[:2]).validate(media.config)


def test_huge_video_grid_rejected_before_expanding_time_slices(media):
    frames = [Image.new("RGB", (64, 64))] * 2
    prompt = media.encode(make_chat_messages({"type": "video", "video": frames}))
    inputs = {**prompt.inputs, "video_grid_thw": torch.tensor([[2**62, 2, 2]])}
    with pytest.raises(ValueError, match="placeholders"):
        replace(prompt, inputs=inputs).validate(media.config)


def test_grid_order_and_shared_pixel_budget(media, monkeypatch):
    """Reject swapped grids even if their sum is right. Bound decoded pixels together."""
    images = [{"type": "image", "image": Image.new("RGB", size)} for size in [(64, 64), (96, 64)]]
    prompt = media.encode(make_chat_messages(*images))
    grid = prompt.inputs["image_grid_thw"]
    for invalid_grid in (grid.flip(0), grid[:1]):
        inputs = {**prompt.inputs, "image_grid_thw": invalid_grid}
        with pytest.raises(ValueError, match="placeholders"):
            replace(prompt, inputs=inputs).validate(media.config)
    with pytest.raises(ValueError, match="eight"):
        media.encode(make_chat_messages(*images * 5))
    monkeypatch.setattr("nanosgl.media.MAX_PIXELS", 64 * 96)
    with pytest.raises(ValueError, match="image pixels"):
        media.encode(make_chat_messages(*images))


def test_16bit_png_uses_the_processor_pixel_range():
    from nanosgl.media import _decode_image

    encoded = BytesIO()
    Image.new("I;16", (64, 64), 40000).save(encoded, format="PNG")
    pixels, remaining = _decode_image(encoded, 4096)
    assert remaining == 0
    assert pixels.dtype == torch.uint8 and pixels.shape == (3, 64, 64)
    assert torch.all(pixels == 40000 // 256)


def test_video_frame_budget_is_shared_across_attachments(media, monkeypatch):
    monkeypatch.setattr("nanosgl.media.MAX_VIDEO_FRAMES", 5)
    clip = {"type": "video", "video": [Image.new("RGB", (64, 64))] * 3}
    with pytest.raises(ValueError, match="Too many video frames"):
        media.encode(make_chat_messages(clip, clip))


def test_offline_pil_16bit_pixels_match_encoded_images_and_frames(media):
    from nanosgl.media import _decode_image

    image = Image.new("I;16", (64, 64), 40000)
    rgb = Image.new("RGB", image.size, (156,) * 3)
    assert _decode_image(image, 4096)[0].tobytes() == rgb.tobytes()
    video = make_chat_messages({"type": "video", "video": [image, image]})
    frames = media._decode_attachments(video)[2][0]
    assert all(frame.tobytes() == rgb.tobytes() for frame in frames)
    assert image.getpixel((0, 0)) == 40000


def test_mp4_decode_budget_counts_skipped_frames_across_clips(media, monkeypatch):
    pixels = 64 * 64
    data = encode_mp4([Image.new("RGB", (64, 64))] * 8, frame_rate=8)
    clip = make_inline_attachment("video/mp4", data)
    # Two sampled frames cost seven decoded frames. The eighth is never requested.
    monkeypatch.setattr(
        media.processor.video_processor, "sample_frames", lambda metadata: torch.tensor([0, 6])
    )
    monkeypatch.setattr("nanosgl.media.MAX_DECODE_PIXELS", 14 * pixels)
    media._decode_attachments(make_chat_messages(clip, clip))
    monkeypatch.setattr("nanosgl.media.MAX_DECODE_PIXELS", 14 * pixels - 1)
    with pytest.raises(ValueError, match="decoding pixel limit"):
        media._decode_attachments(make_chat_messages(clip, clip))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_pixels_are_rejected(media, value):
    prompt = media.encode(
        make_chat_messages({"type": "image", "image": Image.new("RGB", (64, 64))})
    )
    prompt.inputs["pixel_values"][1, 100] = value
    with pytest.raises(ValueError, match="Invalid image patches"):
        prompt.validate(media.config)
