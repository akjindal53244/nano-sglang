"""Shared prompts and the checkpoint-specific template and stopping tokens."""

from pathlib import Path

MODEL = "Qwen/Qwen3.8-27B"
REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
INKLING_MODEL = "thinkingmachines/Inkling-2-Mini"
INKLING_REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "docs/parity/inputs"

thinking_config = {"enable_thinking": True, "reasoning_effort": "xhigh"}
MODELS = {
    MODEL: {
        "revision": REVISION,
        "thinking": thinking_config,
        "eos_ids": (248046, 248044),
        "end_thinking_id": 248069,
    },
    INKLING_MODEL: {
        "revision": INKLING_REVISION,
        "thinking": {"reasoning_effort": "xhigh"},
        "eos_ids": (200006,),
    },
}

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
    "alice": {
        "system": "Use only the supplied chapters to answer the question.",
        "question": (INPUTS / "alice.txt").read_text(encoding="utf-8")
        + "\nHow many inches taller was Alice just after finishing the “DRINK ME” bottle in "
        "Chapter I than the upright Caterpillar in Chapter V? Answer with the integer only.",
        "expected_answer": "7",
    },
    "mallard": {
        "system": "Describe only what is visible in the photograph. Do not infer colors from the species.",
        "media": INPUTS / "media/mallard.jpg",
        "question": "What is the predominant color of the duck's bill? Answer with one word.",
        "expected_answer": "Yellow",
    },
    "border-collie": {
        "media": INPUTS / "media/border_collie_running.mp4",
        "question": "Does the dog run toward the camera or away from it? Answer only TOWARD or AWAY.",
        "expected_answer": "TOWARD",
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
            raise ValueError("Incomplete border collie clip")
        content[:1] = frames
    elif request["model"] == INKLING_MODEL and "media" in EXAMPLES[request["example_name"]]:
        from PIL import Image, ImageOps

        # candy.JPG stores its rotation in EXIF. Hand each processor the
        # same upright pixels, even if its path loader ignores EXIF.
        photo = messages[-1]["content"][0]
        with Image.open(photo["image"]) as image:
            photo["image"] = ImageOps.exif_transpose(image).convert("RGB")
    return messages


def trace_path(example_name: str, library: str, seed: int | None) -> Path:
    """Path relative to a model's output directory, shared by generation, reuse and reporting."""
    mode = "greedy" if seed is None else f"sample-{seed}"
    return Path(example_name) / f"{library}-{mode}.json"


def prepare_generation_request(example_name, max_new_tokens, seed, *, model=MODEL):
    """Describe the exact conversation and decoding parameters for this run."""
    request = {
        "model": model,
        "revision": MODELS[model]["revision"],
        "example_name": example_name,
        "thinking_config": MODELS[model]["thinking"],
        "messages": prepare_input_messages(example_name, relative_paths=True),
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "sampling": SAMPLING_PARAMETERS if seed is not None else {"temperature": 0},
    }
    if model == INKLING_MODEL and example_name == "border-collie":
        # Inkling accepts still images. Include both endpoints of the 300-frame clip.
        request["video_frame_indices"] = [round(i * 299 / 7) for i in range(8)]
    return request
