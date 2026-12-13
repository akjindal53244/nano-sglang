"""Six real conversations, three with a system instruction."""

from pathlib import Path

MODEL = "Qwen/Qwen3.8-27B"
REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
INKLING_MODEL = "thinkingmachines/Inkling-2-Mini"
INKLING_REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "docs/parity/inputs"

thinking_config = {"enable_thinking": True, "reasoning_effort": "xhigh"}
SAMPLING_PARAMETERS = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}

EXAMPLES = {
    "france": {
        "system": "You are a geography tutor. Give concise answers in English.",
        "question": "What is the capital of France? Answer with the city name only.",
        "expected_answer": "Paris",
    },
    "kv-cache": {
        "question": "Explain KV caching in one sentence.",
        "expected_answer": None,  # Many one-sentence explanations are valid.
    },
    "financial-report": {
        "system": "You are a financial analyst. Use only the report supplied by the user.",
        "question": (INPUTS / "financial-report.txt").read_text(encoding="utf-8")
        + "\n\nAccording to the report, by how many jobs did the average monthly pace of job gains "
        "decrease from the first quarter of 2024 to the remainder of 2024? "
        "Return only the integer, without commas or units.",
        "expected_answer": "108000",
    },
    "mallard": {
        "system": "Describe only what is visible in the photograph. Do not infer colors from the species.",
        "media": INPUTS / "media/mallard.jpg",
        "question": "What is the predominant color of the duck's bill? Answer with one word.",
        "expected_answer": "Yellow",
    },
    "PIA26811": {
        "media": INPUTS / "media/PIA26811.mp4",
        "question": "Relative to the bright circular disk, does the dark silhouette travel upward "
        "or downward? Answer only UP or DOWN.",
        "expected_answer": "DOWN",
    },
    "candy": {
        "media": INPUTS / "media/candy.JPG",
        "question": "What animal is drawn on the teal candy? Answer with one word.",
        "expected_answer": "Turtle",
    },
}


def prepare_input_messages(example_name, *, relative_paths=False):
    """Build the chat turns, using relative media paths in saved requests."""
    example = EXAMPLES[example_name]
    user_content = []
    if "media" in example:
        media_path = example["media"]
        if relative_paths:
            media_path = media_path.relative_to(ROOT)
        media_type = "video" if media_path.suffix == ".mp4" else "image"
        user_content.append({"type": media_type, media_type: str(media_path)})
    user_content.append({"type": "text", "text": example["question"]})

    input_messages = []
    if "system" in example:
        input_messages.append({"role": "system", "content": example["system"]})
    input_messages.append({"role": "user", "content": user_content})
    return input_messages


def render_messages(request):
    """Expand the same local assets for every library. Inkling accepts still images."""
    messages = prepare_input_messages(request["example_name"])
    if "video_frame_indices" in request:
        import av

        content = messages[-1]["content"]
        indices = request["video_frame_indices"]
        with av.open(content[0]["video"]) as video:
            frames = [
                {"type": "image", "image": frame.to_image()}
                for index, frame in enumerate(video.decode(video=0))
                if index in indices
            ]
        if len(frames) != len(indices):
            raise ValueError("Incomplete PIA26811 clip")
        content[:1] = frames
    elif request["model"] == INKLING_MODEL and "media" in EXAMPLES[request["example_name"]]:
        from PIL import Image, ImageOps

        # candy.JPG stores its rotation in EXIF. Hand each processor the
        # same upright pixels, even if its path loader ignores EXIF.
        photo = messages[-1]["content"][0]
        with Image.open(photo["image"]) as image:
            photo["image"] = ImageOps.exif_transpose(image).convert("RGB")
    return messages


def prepare_generation_request(example_name, max_new_tokens, seed, model=MODEL):
    """Describe the exact conversation and decoding parameters for this run."""
    inkling = model == INKLING_MODEL
    request = {
        "model": model,
        "revision": INKLING_REVISION if inkling else REVISION,
        "example_name": example_name,
        "thinking_config": {"reasoning_effort": "xhigh"} if inkling else thinking_config,
        "messages": prepare_input_messages(example_name, relative_paths=True),
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "sampling": SAMPLING_PARAMETERS if seed is not None else {"temperature": 0},
    }
    if inkling and example_name == "PIA26811":
        # Eight frames in chronological order from the 861-frame source.
        request["video_frame_indices"] = [round(i * 860 / 7) for i in range(8)]
    return request
