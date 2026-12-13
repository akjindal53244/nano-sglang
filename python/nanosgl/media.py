"""Encode text and visual chats on CPU. The scheduler sends [3, T] rotary coordinates.
Pixels reach the GPU when the decoder embeds an admitted prompt.

One image placeholder in a conversation expands to many token IDs. Its pixels
are patches for the vision encoder. Its positions are coordinates for the
decoder. Keep both in the same order as the expanded placeholders.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import cached_property
from io import BytesIO
from pathlib import Path

import torch
from nanosgl.config import validate_reasoning_effort
from nanosgl.utils import load_tokenizer
from PIL import Image, ImageOps

MAX_ITEMS = 8
MAX_VIDEO_FRAMES = 3600  # Total frames the decoder might visit, including unsampled ones.
MAX_DECODE_PIXELS = 1 << 30  # MP4 decoding work across clips, including skipped frames.
MAX_BYTES = 32 << 20
MAX_PIXELS = 64 << 20  # Sampled pixels before the processor resizes them.
MEDIA_TOKENS = (
    "<|image_pad|>",
    "<|video_pad|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
)


@dataclass
class MediaPrompt:
    """A CPU prompt with input patches and the three M-RoPE axes [3, tokens]."""

    input_ids: list[int]
    rotary_positions: torch.Tensor  # [3, tokens] in time, row, column order.
    rope_delta: int  # First generated token's rotary position minus the prompt length.
    inputs: dict[str, torch.Tensor]

    def __len__(self):
        """Each expanded placeholder uses one slot in the KV pool."""
        return len(self.input_ids)

    def validate(self, config) -> None:
        """Check the processor/decoder contract before any GPU writes."""
        if getattr(config, "model_type", None) != "qwen3_5":
            raise ValueError("Visual prompts require a Qwen3.5 or Qwen3.8 checkpoint")
        vision = config.vision_config
        merge_size = vision.spatial_merge_size
        # Each row of [patches, values_per_patch] holds one flattened block.
        # Qwen3.8 uses 3 RGB channels × 2 frames × 16 × 16 pixels = 1,536 values.
        values_per_patch = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
        if any(
            not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
            for tensor in [self.rotary_positions, *self.inputs.values()]
        ):
            raise ValueError("Expected CPU tensors for media")
        # Two [tokens] masks give 0 for text, 1 for image and 2 for video.
        # [None] restores the processor's single-item batch axis [1, tokens].
        token_ids = torch.tensor(self.input_ids)
        processor_token_types = self.inputs.get("mm_token_type_ids")
        expected_token_types = (token_ids == config.image_token_id).long() + 2 * (
            token_ids == config.video_token_id
        )
        if (
            processor_token_types is None
            or processor_token_types.dtype != torch.long
            or not torch.equal(processor_token_types, expected_token_types[None])
        ):
            raise ValueError("Media types do not match placeholders")
        # Count consecutive placeholders per image or video time slice. Both
        # outputs have shape [runs]. For [0, 1, 1, 0, 1], the types are
        # [0, 1, 0, 1] and lengths are [1, 2, 1, 1]. The images stay separate.
        run_token_types, run_lengths = torch.unique_consecutive(
            expected_token_types, return_counts=True
        )
        media_count = 0
        for token_type, modality, pixel_key in (
            (1, "image", "pixel_values"),
            (2, "video", "pixel_values_videos"),
        ):
            # Each [items, 3] grid describes time, height and width in patches.
            grid = self.inputs.get(f"{modality}_grid_thw")
            patches = self.inputs.get(pixel_key)
            placeholder_counts = run_lengths[run_token_types == token_type].tolist()
            if grid is None and patches is None and not placeholder_counts:
                continue
            if grid is None or grid.dtype != torch.long or grid.shape[1:] != (3,) or not len(grid):
                raise ValueError(f"Invalid {modality} grid")
            media_count += len(grid)
            if media_count > MAX_ITEMS:
                raise ValueError("At most eight media items per request")
            # Each run of placeholders must describe one complete time slice.
            # Compare them in order so swapping two unequal images cannot pass.
            patch_count = sum(placeholder_counts) * merge_size**2
            remaining_slices = iter(placeholder_counts)
            for time_slices, patch_rows, patch_columns in grid.tolist():
                if (
                    min(time_slices, patch_rows, patch_columns) < 1
                    or patch_rows % merge_size
                    or patch_columns % merge_size
                    or (token_type == 1 and time_slices != 1)
                ):
                    raise ValueError(f"Invalid {modality} grid")
                # Each square of merge_size × merge_size patches gives one token.
                # Stop at the first missing run, even for a corrupt, enormous time axis.
                tokens_per_slice = patch_rows * patch_columns // merge_size**2
                for _ in range(time_slices):
                    if next(remaining_slices, None) != tokens_per_slice:
                        raise ValueError(f"Grid does not match {modality} placeholders")
            if next(remaining_slices, None) is not None:
                raise ValueError(f"Missing grid for {modality} placeholders")
            if (
                patches is None
                or patches.shape != (patch_count, values_per_patch)
                or patches.dtype != torch.float32
                # Both extrema propagate NaNs. Checking the two scalars avoids
                # several full-sized temporaries for tens of millions of pixels.
                or not torch.isfinite(torch.stack(torch.aminmax(patches))).all()
            ):
                raise ValueError(f"Invalid {modality} patches")
        # Decode resumes one past the largest coordinate on any axis. A merged
        # 2 × 3 grid uses six tokens but advances the position by three (delta = -3).
        if (
            not media_count
            or self.rotary_positions.shape != (3, len(self))
            or self.rotary_positions.dtype != torch.long
            or self.rotary_positions.min() < 0
            or self.rotary_positions.max() >= len(self)
            or self.rope_delta != int(self.rotary_positions.max()) + 1 - len(self)
        ):
            raise ValueError("Invalid multimodal positions or decode offset")


def _read_media_source(part, media_type):
    """Only offline blocks may name local files. URL blocks must carry the bytes."""
    if part["type"] == media_type:
        value = part.get(media_type)
        if isinstance(value, (str, Path)):
            path = Path(value)
            if not path.is_file() or path.stat().st_size > MAX_BYTES:
                raise ValueError("Expected a local media file up to 32 MiB")
            return BytesIO(path.read_bytes())
        if not isinstance(value, Image.Image if media_type == "image" else list):
            raise ValueError(f"Expected a local file or PIL input for {media_type}")
        return value

    url = part.get(part["type"])
    if isinstance(url, dict):
        url = url.get("url")
    if not isinstance(url, str):
        raise ValueError("Expected an inline data URL")
    data_header, _, encoded_data = url.partition(",")
    allowed_formats = ("png", "jpeg", "webp") if media_type == "image" else ("mp4",)
    if data_header not in [f"data:{media_type}/{subtype};base64" for subtype in allowed_formats]:
        raise ValueError("Expected a base64 PNG, JPEG, WebP or MP4 data URL up to 32 MiB")
    if len(encoded_data) > 4 * ((MAX_BYTES + 2) // 3):
        raise ValueError("Expected media up to 32 MiB")
    media_bytes = base64.b64decode(encoded_data, validate=True)
    if not media_bytes or len(media_bytes) > MAX_BYTES:
        raise ValueError("Expected nonempty media up to 32 MiB")
    return BytesIO(media_bytes)


def _pil_rgb(image):
    # PIL clips values above 255 on a direct I;16 -> RGB conversion.
    # Keep the high byte of each sample, as torchvision does for PNG files.
    if image.mode.startswith("I;16"):
        image = image.convert("I").point(lambda value: value / 256)
    return image if image.mode == "RGB" else image.convert("RGB")


def _decode_image(source, pixels_left):
    """Read the header and check the decoded pixel count before allocating RGB."""
    from torchvision.io import decode_image

    is_pil_image = isinstance(source, Image.Image)
    image = source if is_pil_image else Image.open(source, formats=["PNG", "JPEG", "WEBP"])
    pixels_left -= image.width * image.height
    if pixels_left < 0:
        raise ValueError("Too many image pixels")
    if is_pil_image:
        return _pil_rgb(ImageOps.exif_transpose(image)), pixels_left

    # View the compressed file as [bytes] without copying. The checkpoint's
    # loader decodes [3, height, width] in file order, ignoring EXIF rotation.
    encoded_bytes = torch.frombuffer(source.getbuffer(), dtype=torch.uint8)
    try:
        pixels = decode_image(encoded_bytes, mode="RGB")
        if pixels.dtype == torch.uint16:
            # The processor divides by 255. Scale all 16 bits before normalization.
            from torchvision.transforms.v2.functional import to_dtype

            pixels = to_dtype(pixels, torch.uint8, scale=True)
        return pixels, pixels_left
    except RuntimeError as error:
        raise ValueError("Unreadable image") from error


def _decode_video(source, video_processor, pixels_left, frames_left, decode_pixels_left):
    """Use Qwen's frame sampler, preserving original timestamps for the template."""
    import av
    from transformers.video_utils import VideoMetadata

    if isinstance(source, list):
        # A list already contains sampled frames. Keep them all, with HF's default fps.
        frame_count = len(source)
        if not 2 <= frame_count <= 768 or not all(
            isinstance(frame, Image.Image) for frame in source
        ):
            raise ValueError("A video needs 2 to 768 PIL frames")
        if frame_count > frames_left:
            raise ValueError("Too many video frames in one request")
        if any(frame.size != source[0].size for frame in source):
            raise ValueError("All sampled video frames must have the same dimensions")
        if frame_count * source[0].width * source[0].height > pixels_left:
            raise ValueError("Too many video pixels")
        frames = [_pil_rgb(frame) for frame in source]
        metadata = VideoMetadata(frame_count, fps=24, frames_indices=list(range(frame_count)))
        return frames, metadata, 0  # Already decoded.

    # Inspect the stream before allocating RGB frames. Opening an in-memory
    # MP4 explicitly prevents a playlist from resolving arbitrary URLs.
    with av.open(source, format="mp4") as container:
        if not container.streams.video:
            raise ValueError("MP4 has no video stream")
        stream = container.streams.video[0]
        # TorchCodec derives FPS from the presentation duration. PyAV's
        # average_rate can include extra decode time for reordered frames,
        # changing both which frames Qwen samples and the timestamps it writes.
        duration_seconds = float(stream.duration * stream.time_base) if stream.duration else 0
        fps = stream.frames / duration_seconds if duration_seconds > 0 else stream.average_rate
        if not fps or fps < 0 or not 2 <= stream.frames <= frames_left:
            raise ValueError("Expected a short MP4 with frame count and frame rate")
        metadata = VideoMetadata(total_num_frames=stream.frames, fps=float(fps))
        sampled_indices = video_processor.sample_frames(metadata=metadata).tolist()
        sample_count = len(sampled_indices)
        if not sample_count:
            raise ValueError("No video frames sampled")
        # PyAV updates the stream's dimensions as it decodes. Every frame
        # must match the dimensions used to reserve this clip's pixel budget.
        initial_width, initial_height = stream.codec_context.width, stream.codec_context.height
        # Sampling sparsely reduces RGB memory, but the decoder still visits
        # every frame up to the last requested index, including frame zero.
        frame_pixels = initial_width * initial_height
        decoded_pixels = (sampled_indices[-1] + 1) * frame_pixels
        if decoded_pixels > decode_pixels_left:
            raise ValueError("Video decoding pixel limit exceeded. Use a shorter or smaller clip.")
        if sample_count * frame_pixels > pixels_left:
            raise ValueError("Too many video pixels. Use a shorter or smaller clip.")
        # Frame threading decodes independent work in parallel while PyAV
        # yields frames in presentation order. Bound extra frames in flight
        # by the number already covered by the sampled pixel budget.
        stream.codec_context.thread_count = min(16, sample_count)
        stream.codec_context.thread_type = "AUTO"
        frames = []
        for frame_index, frame in enumerate(container.decode(stream)):
            if (frame.width, frame.height) != (initial_width, initial_height):
                raise ValueError("Video dimensions changed")
            if frame_index != sampled_indices[len(frames)]:
                continue
            # Short clips can sample one frame more than once. Decode it
            # once and keep one entry for each timestamp in the template.
            image = frame.to_image()
            # Phones often store portrait video sideways. TorchCodec applies
            # the nearest quarter turn before the processor builds the grid.
            if angle := frame.rotation:
                quarter_turns = (abs(angle) + 45) // 90
                image = image.rotate(quarter_turns * (90 if angle > 0 else -90), expand=True)
            while len(frames) < sample_count and sampled_indices[len(frames)] == frame_index:
                frames.append(image)
            if len(frames) == sample_count:
                break
        if len(frames) != sample_count:
            raise ValueError("Incomplete video")
        metadata.frames_indices = sampled_indices
        return frames, metadata, decoded_pixels


class PromptEncoder:
    """Prepare raw text and chats for offline generation, HTTP and the shell."""

    def __init__(self, model_path: str, tokenizer=None):
        self.model_path = model_path
        self.tokenizer = load_tokenizer(model_path) if tokenizer is None else tokenizer

    def resolve_chat_options(self, **options):
        """Keep explicit False. Qwen chats default to medium effort unless thinking is off."""
        from transformers import Qwen3_5Tokenizer

        options = {key: value for key, value in options.items() if value is not None}
        thinking = options.get("enable_thinking", True)
        if not isinstance(thinking, bool):
            raise ValueError("enable_thinking must be a boolean")
        if "preserve_thinking" in options and not isinstance(options["preserve_thinking"], bool):
            raise ValueError("preserve_thinking must be a boolean")
        validate_reasoning_effort(thinking, options.get("reasoning_effort"))
        if thinking and isinstance(self.tokenizer, Qwen3_5Tokenizer):
            options["enable_thinking"] = True
            options.setdefault("reasoning_effort", "medium")
        return options

    def encode(self, prompt: str | list[dict], **options) -> list[int] | MediaPrompt:
        """Only a chat gets a template. Only a visual chat needs the checkpoint processor."""
        if isinstance(prompt, str):
            if any(value is not None for value in options.values()):
                raise ValueError("Thinking options require chat messages")
            return self.tokenizer.encode(prompt)

        options = self.resolve_chat_options(**options)
        # Both HTTP response forms carry raw model text. When that reply is
        # sent back, Qwen expects reasoning and answer in separate fields.
        # Normalize the entire history before dispatching a mixed media chat.
        from transformers import Qwen3_5Tokenizer

        if isinstance(self.tokenizer, Qwen3_5Tokenizer):
            prompt = list(prompt)
            for index, turn in enumerate(prompt):
                if (
                    turn["role"] == "assistant"
                    and turn.get("reasoning_content") is None
                    and isinstance(turn["content"], str)
                    and "</think>" in turn["content"]
                ):
                    reasoning, _, answer = turn["content"].partition("</think>")
                    prompt[index] = {
                        **turn,
                        "reasoning_content": reasoning.removeprefix("<think>"),
                        "content": answer,
                    }
        text_messages = []
        for message in prompt:
            content = message["content"]
            if isinstance(content, list):
                if any(part["type"] != "text" for part in content):
                    return self._encode_media(prompt, **options)
                # Text-only checkpoints expect a string, even for a list of text blocks.
                message = {**message, "content": "".join(part["text"] for part in content)}
            text_messages.append(message)
        # The template already inserts special tokens. Encoding its output
        # again with add_special_tokens=True can duplicate BOS tokens.
        return list(
            self.tokenizer.apply_chat_template(
                text_messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
                **options,
            )
        )

    @cached_property
    def config(self):
        """The HF position function reads only this config, never decoder weights."""
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(self.model_path)
        if config.model_type != "qwen3_5":
            raise ValueError("Visual prompts require a Qwen3.5 or Qwen3.8 checkpoint")
        return config

    @cached_property
    def processor(self):
        """Text requests never load the image and video processors."""
        from transformers import AutoProcessor

        return AutoProcessor.from_pretrained(self.model_path, config=self.config)

    def _encode_media(self, messages, **template_options) -> MediaPrompt:
        """Delegate prompt expansion, patch extraction and position IDs to Transformers."""
        import av
        from jinja2 import TemplateError
        from transformers import Qwen3_5Model

        processor = self.processor
        try:
            conversation, images, videos, video_metadata = self._decode_attachments(messages)
        except (OSError, Image.DecompressionBombError, av.FFmpegError) as error:
            raise ValueError("Unreadable image or video") from error

        # Render and process separately. Otherwise a template that ignores the
        # thinking flags can make Transformers drop our sampled video timestamps.
        try:
            rendered_prompt = processor.tokenizer.apply_chat_template(
                conversation,
                chat_template=processor.chat_template,
                tokenize=False,
                add_generation_prompt=True,
                **template_options,
            )
        except TemplateError as error:
            raise ValueError(str(error)) from error
        inputs = processor(
            text=rendered_prompt,
            images=images or None,
            videos=videos or None,
            videos_kwargs={"do_sample_frames": False, "video_metadata": video_metadata},
            return_tensors="pt",
        )
        # Compute all three axes before chunking, as a chunk can start mid-image.
        # Transformers returns positions [3, batch, tokens] and offsets [batch, 1].
        # We encode one chat, so remove the batch axis from its IDs and positions.
        positions, rope_delta = Qwen3_5Model.get_rope_index(self, **inputs)
        input_ids = inputs.pop("input_ids")[0].tolist()
        inputs.pop("attention_mask", None)
        prompt = MediaPrompt(input_ids, positions[:, 0], int(rope_delta.item()), dict(inputs))
        prompt.validate(self.config)
        return prompt

    def get_vision_position_ids(self, *args, **kwargs):
        """The only helper HF get_rope_index needs beyond the checkpoint config."""
        from transformers import Qwen3_5Model

        return Qwen3_5Model.get_vision_position_ids(self, *args, **kwargs)

    def _decode_attachments(self, messages):
        """Separate text and media. Only placeholder types enter the template."""
        conversation, video_metadata = [], []
        images, videos = [], []
        pixels_left, frames_left = MAX_PIXELS, MAX_VIDEO_FRAMES
        decode_pixels_left = MAX_DECODE_PIXELS
        for message in messages:
            template_parts = []
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, (str, list)):
                raise ValueError("Expected text or a list of content blocks")
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            for part in content:
                if not isinstance(part, dict) or not isinstance(part.get("type"), str):
                    raise ValueError("Expected a typed content block")
                if part["type"] == "text":
                    if not isinstance(part.get("text"), str):
                        raise ValueError("Expected a string in a text block")
                    template_parts.append({"type": "text", "text": part["text"]})
                    continue
                media_type = part["type"].removesuffix("_url")
                if media_type not in ("image", "video") or message.get("role") != "user":
                    raise ValueError("Only user images and videos are supported")
                if len(images) + len(videos) >= MAX_ITEMS:
                    raise ValueError("At most eight media items per request")
                source = _read_media_source(part, media_type)
                if media_type == "image":
                    image, pixels_left = _decode_image(source, pixels_left)
                    images.append(image)
                else:
                    video_processor = self.processor.video_processor
                    frames, clip_metadata, decoded_pixels = _decode_video(
                        source, video_processor, pixels_left, frames_left, decode_pixels_left
                    )
                    decode_pixels_left -= decoded_pixels
                    frames_left -= clip_metadata.total_num_frames
                    pixels_left -= sum(frame.width * frame.height for frame in frames)
                    videos.append(frames)
                    video_metadata.append(clip_metadata)
                template_parts.append({"type": media_type})
            message_text = "".join(part.get("text", "") for part in template_parts) + (
                message.get("reasoning_content") or ""
            )
            if any(token in message_text for token in MEDIA_TOKENS):
                raise ValueError("Use media blocks instead of placeholder tokens")
            conversation.append({**message, "content": template_parts})
        return conversation, images, videos, video_metadata
