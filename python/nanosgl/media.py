"""Encode text and visual chats on CPU. The scheduler moves only admitted media to the GPU.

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
from PIL import Image, ImageOps

MAX_PATCHES = 8192  # 2 x 2 spatial merging gives at most 2,048 decoder tokens.
MAX_ITEMS = 8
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
    positions: torch.Tensor
    delta: int  # First generated token's rotary position minus the prompt length.
    inputs: dict[str, torch.Tensor]

    def __len__(self):
        """Each expanded placeholder uses one slot in the KV pool."""
        return len(self.input_ids)

    def validate(self, config) -> None:
        """Check the processor/decoder contract before any GPU writes."""
        if getattr(config, "model_type", None) != "qwen3_5":
            raise ValueError("Visual prompts require a Qwen3.5 or Qwen3.8 checkpoint")
        vision = config.vision_config
        merge = vision.spatial_merge_size
        width = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
        if any(
            not isinstance(t, torch.Tensor) or t.device.type != "cpu"
            for t in [self.positions, *self.inputs.values()]
        ):
            raise ValueError("Expected CPU tensors for media")
        ids = torch.tensor(self.input_ids)
        kinds = self.inputs.get("mm_token_type_ids")
        expected = (ids == config.image_token_id).long() + 2 * (ids == config.video_token_id)
        if kinds is None or kinds.dtype != torch.long or not torch.equal(kinds, expected[None]):
            raise ValueError("Media types do not match placeholders")
        # A video contributes one run of placeholders per temporal slice.
        # Matching only the total would miss swapping two different grids.
        groups, lengths = torch.unique_consecutive(expected, return_counts=True)
        total = items = 0
        for kind, name, pixel_key in (
            (1, "image", "pixel_values"),
            (2, "video", "pixel_values_videos"),
        ):
            grid = self.inputs.get(f"{name}_grid_thw")
            patches = self.inputs.get(pixel_key)
            if grid is None and patches is None and not (expected == kind).any():
                continue
            if grid is None or grid.dtype != torch.long or grid.shape[1:] != (3,) or not len(grid):
                raise ValueError(f"Invalid {name} grid")
            # At most eight grids. Count patches before expanding time slices
            # and use Python integers so even malformed dimensions cannot wrap.
            items += len(grid)
            if items > MAX_ITEMS:
                raise ValueError("At most eight media items per request")
            rows, runs = 0, []
            for t, h, w in grid.tolist():
                if min(t, h, w) < 1 or h % merge or w % merge or (kind == 1 and t != 1):
                    raise ValueError(f"Invalid {name} grid")
                rows += t * h * w
                if total + rows > MAX_PATCHES:
                    raise ValueError(
                        f"Reduce media resolution or duration to fit {MAX_PATCHES} patches"
                    )
                runs.extend([h * w // merge**2] * t)
            total += rows
            if (
                patches is None
                or patches.shape != (rows, width)
                or patches.dtype != torch.float32
                or not torch.isfinite(patches).all()
            ):
                raise ValueError(f"Invalid {name} patches")
            if runs != lengths[groups == kind].tolist():
                raise ValueError(f"Grid does not match {name} placeholders")
        if (
            not total
            or self.positions.shape != (3, len(self))
            or self.positions.dtype != torch.long
            or self.positions.min() < 0
            or self.positions.max() >= len(self)
            or self.delta != int(self.positions.max()) + 1 - len(self)
        ):
            raise ValueError("Invalid multimodal positions or decode offset")


def _source(part, kind):
    """Only offline blocks may name local files. URL blocks must carry the bytes."""
    if part["type"] == kind:
        value = part.get(kind)
        if isinstance(value, (str, Path)):
            path = Path(value)
            if not path.is_file() or path.stat().st_size > MAX_BYTES:
                raise ValueError("Expected a local media file up to 32 MiB")
            return BytesIO(path.read_bytes())
        if not isinstance(value, Image.Image if kind == "image" else list):
            raise ValueError(f"Expected a local file or PIL input for {kind}")
        return value

    url = part.get(part["type"])
    if isinstance(url, dict):
        url = url.get("url")
    if not isinstance(url, str):
        raise ValueError("Expected an inline data URL")
    prefix, _, encoded = url.partition(",")
    formats = ("png", "jpeg", "webp") if kind == "image" else ("mp4",)
    if prefix not in [f"data:{kind}/{fmt};base64" for fmt in formats]:
        raise ValueError("Expected a base64 PNG, JPEG, WebP or MP4 data URL up to 32 MiB")
    if len(encoded) > 4 * ((MAX_BYTES + 2) // 3):
        raise ValueError("Expected media up to 32 MiB")
    data = base64.b64decode(encoded, validate=True)
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Expected nonempty media up to 32 MiB")
    return BytesIO(data)


def _video(source, processor, remaining):
    """Use Qwen's frame sampler, preserving original timestamps for the template."""
    import av
    from transformers.video_utils import VideoMetadata

    if isinstance(source, list):
        # A list already contains sampled frames. Keep them all, with HF's default fps.
        count = len(source)
        if not 2 <= count <= 768 or not all(isinstance(f, Image.Image) for f in source):
            raise ValueError("A video needs 2 to 768 PIL frames")
        if sum(f.width * f.height for f in source) > remaining:
            raise ValueError("Too many video pixels")
        frames = [f if f.mode == "RGB" else f.convert("RGB") for f in source]
        return frames, VideoMetadata(count, fps=24, frames_indices=list(range(count)))

    # Inspect the stream before allocating RGB frames. Opening an in-memory
    # MP4 explicitly prevents a playlist from resolving arbitrary URLs.
    with av.open(source, format="mp4") as container:
        if not container.streams.video:
            raise ValueError("MP4 has no video stream")
        stream = container.streams.video[0]
        if not stream.average_rate or not 2 <= stream.frames <= 3600:
            raise ValueError("Expected a short MP4 with frame count and frame rate")
        info = VideoMetadata(total_num_frames=stream.frames, fps=float(stream.average_rate))
        indices = processor.sample_frames(metadata=info).tolist()
        if not indices:
            raise ValueError("No video frames sampled")
        # PyAV updates the stream's dimensions as it decodes. Every frame
        # must match the dimensions used to reserve this clip's pixel budget.
        width, height = stream.width, stream.height
        if len(indices) * height * width > remaining:
            raise ValueError("Too many video pixels. Use a shorter or smaller clip.")
        frames = []
        cursor = 0
        for i, frame in enumerate(container.decode(stream)):
            if (frame.width, frame.height) != (width, height):
                raise ValueError("Video dimensions changed")
            if i != indices[cursor]:
                continue
            # Short clips can sample one frame more than once. Decode it
            # once and keep one entry for each timestamp in the template.
            image = frame.to_image()
            while cursor < len(indices) and indices[cursor] == i:
                frames.append(image)
                cursor += 1
            if cursor == len(indices):
                break
        if cursor != len(indices):
            raise ValueError("Incomplete video")
        info.frames_indices = indices
        return frames, info


class MediaProcessor:
    """Reuse the checkpoint's processor and position math without loading its decoder."""

    def __init__(self, model_path):
        """Load small configuration and tokenizer files from the same snapshot as the weights."""
        from transformers import AutoConfig, AutoProcessor

        self.config = AutoConfig.from_pretrained(model_path)
        if self.config.model_type != "qwen3_5":
            raise ValueError("Visual prompts require a Qwen3.5 or Qwen3.8 checkpoint")
        self.processor = AutoProcessor.from_pretrained(model_path)

    def prepare(self, messages, **options) -> MediaPrompt:
        """Render a new conversation without modifying the caller's chat history."""
        import av

        options = _chat_options(**options)
        try:
            conversation, images, videos, metadata = self._unpack(messages)
        except (OSError, Image.DecompressionBombError, av.FFmpegError) as error:
            raise ValueError("Unreadable image or video") from error
        prompt = self._prepare(conversation, images, videos, metadata, options)
        prompt.validate(self.config)
        return prompt

    def _unpack(self, messages):
        """Separate text and media. Only placeholder types enter the template."""
        conversation, metadata = [], []
        images, videos = [], []
        remaining = MAX_PIXELS
        for message in messages:
            parts = []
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
                    parts.append({"type": "text", "text": part["text"]})
                    continue
                kind = part["type"].removesuffix("_url")
                if kind not in ("image", "video") or message.get("role") != "user":
                    raise ValueError("Only user images and videos are supported")
                if len(images) + len(videos) >= MAX_ITEMS:
                    raise ValueError("At most eight media items per request")
                source = _source(part, kind)
                if kind == "image":
                    image = (
                        source
                        if isinstance(source, Image.Image)
                        else Image.open(source, formats=["PNG", "JPEG", "WEBP"])
                    )
                    remaining -= image.width * image.height
                    if remaining < 0:
                        raise ValueError("Too many image pixels")
                    images.append(ImageOps.exif_transpose(image).convert("RGB"))
                else:
                    processor = self.processor.video_processor
                    data, info = _video(source, processor, remaining)
                    remaining -= sum(frame.width * frame.height for frame in data)
                    # HF normally repeats the last frame after resizing. Pad
                    # first so the resize budget counts every temporal patch.
                    # Repeating its index keeps the original timestamp.
                    pad = -len(data) % processor.temporal_patch_size
                    data.extend([data[-1]] * pad)
                    indices = info.frames_indices
                    indices.extend([indices[-1]] * pad)
                    videos.append(data)
                    metadata.append(info)
                parts.append({"type": kind})
            text = "".join(p.get("text", "") for p in parts) + (
                message.get("reasoning_content") or ""
            )
            if any(token in text for token in MEDIA_TOKENS):
                raise ValueError("Use media blocks instead of placeholder tokens")
            conversation.append({**message, "content": parts})
        if not images and not videos:
            raise ValueError("A visual prompt requires an image or video")
        return conversation, images, videos, metadata

    def _prepare(self, conversation, images, videos, metadata, options):
        """Delegate prompt expansion, patch extraction and position IDs to Transformers."""
        from jinja2 import TemplateError
        from transformers import Qwen3_5Model

        # Divide the patch budget among the media items. The HF processor
        # chooses a patch-aligned size while preserving the aspect ratio.
        count = len(images) + len(videos)
        kwargs = {}
        for kind in ("image", "video"):
            processor = getattr(self.processor, f"{kind}_processor")
            pixels = (MAX_PATCHES // count) * processor.patch_size**2
            if kind == "video":
                pixels *= processor.temporal_patch_size
            size = dict(processor.size)
            size["longest_edge"] = min(size["longest_edge"], pixels)
            kwargs[f"{kind}s_kwargs"] = {"size": size}
        if metadata:
            kwargs.update(do_sample_frames=False, video_metadata=metadata)
        # Keep Jinja options separate from processor options. In particular,
        # passing frames directly to the processor avoids a second sampling pass.
        try:
            rendered = self.processor.tokenizer.apply_chat_template(
                conversation,
                chat_template=self.processor.chat_template,
                tokenize=False,
                add_generation_prompt=True,
                **options,
            )
        except TemplateError as error:
            raise ValueError(str(error)) from error
        inputs = self.processor(
            text=rendered,
            images=images or None,
            videos=videos or None,
            return_tensors="pt",
            **kwargs,
        )
        # Compute the grid once for the entire prompt. A prefill chunk may
        # start inside an image and a generated token uses only the offset.
        positions, delta = Qwen3_5Model.get_rope_index(self, **inputs)
        ids = inputs.pop("input_ids")[0].tolist()
        inputs.pop("attention_mask", None)
        return MediaPrompt(ids, positions[:, 0], int(delta.item()), dict(inputs))

    def get_vision_position_ids(self, *args, **kwargs):
        """The only helper HF get_rope_index needs beyond the checkpoint config."""
        from transformers import Qwen3_5Model

        return Qwen3_5Model.get_vision_position_ids(self, *args, **kwargs)


def _chat_options(**options):
    """Qwen distinguishes omitted options from None and explicit False."""
    options = {k: v for k, v in options.items() if v is not None}
    if options.get("enable_thinking") is False and "reasoning_effort" in options:
        raise ValueError("Cannot set reasoning_effort with thinking disabled")
    return options


def tokenize(
    tokenizer,
    prompt: str | list[dict[str, str]],
    *,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    preserve_thinking: bool | None = None,
) -> list[int]:
    """Encode raw text as given. Let the chat template supply all omitted defaults."""
    options = _chat_options(
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        preserve_thinking=preserve_thinking,
    )
    if isinstance(prompt, str):
        if options:
            raise ValueError("Thinking options require chat messages")
        return tokenizer.encode(prompt)
    # Chat templates already insert special tokens. Tokenizing the rendered
    # string again with add_special_tokens=True can duplicate BOS tokens.
    return list(
        tokenizer.apply_chat_template(
            prompt, tokenize=True, add_generation_prompt=True, return_dict=False, **options
        )
    )


class PromptEncoder:
    """Prepare one conversation the same way for offline generation, HTTP and the shell."""

    def __init__(self, model_path: str, tokenizer):
        """Use the same local snapshot for the tokenizer and its optional processor."""
        self.model_path, self.tokenizer = model_path, tokenizer

    @cached_property
    def media(self):
        """Text-only conversations never need to load the image and video processors."""
        return MediaProcessor(self.model_path)

    def encode(self, prompt: str | list[dict], **options) -> list[int] | MediaPrompt:
        """Only the processor can expand a media block into the right number of tokens."""
        if isinstance(prompt, str):
            return tokenize(self.tokenizer, prompt, **options)
        messages = []
        for message in prompt:
            content = message["content"]
            if isinstance(content, list):
                if any(part["type"] != "text" for part in content):
                    return self.media.prepare(prompt, **options)
                # A list of text blocks is also valid on a plain text checkpoint.
                message = {**message, "content": "".join(part["text"] for part in content)}
            messages.append(message)
        return tokenize(self.tokenizer, messages, **options)
