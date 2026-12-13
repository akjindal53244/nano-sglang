"""Shared prompts and the checkpoint-specific template and stopping tokens."""

from pathlib import Path

MODEL = "Qwen/Qwen3.8-27B"
REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "docs/parity/inputs"

thinking_config = {"enable_thinking": True, "reasoning_effort": "xhigh"}
MODELS = {
    MODEL: {
        "revision": REVISION,
        "thinking": thinking_config,
        "media": True,
        "eos_ids": (248046, 248044),
        "end_thinking_id": 248069,
    },
    "Qwen/Qwen3-0.6B": {
        "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
        "thinking": {"enable_thinking": True},
        "media": False,
        "eos_ids": (151645, 151643),
        "end_thinking_id": 151668,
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


def prepare_input_messages(example_name, *, model=MODEL, relative_paths=False):
    """Build the chat turns, using relative media paths in saved requests."""
    example = EXAMPLES[example_name]
    user_content = []
    if "media" in example and not MODELS[model]["media"]:
        raise ValueError(f"{model} does not accept {example_name}")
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
    input_messages.append(
        {"role": "user", "content": user_content if MODELS[model]["media"] else example["question"]}
    )
    return input_messages


def trace_path(example_name: str, library: str, seed: int | None) -> Path:
    """Path relative to a model's output directory, shared by generation, reuse and reporting."""
    mode = "greedy" if seed is None else f"sample-{seed}"
    return Path(example_name) / f"{library}-{mode}.json"


def prepare_generation_request(example_name, max_new_tokens, seed, *, model=MODEL):
    """Describe the exact conversation and decoding parameters for this run."""
    return {
        "model": model,
        "revision": MODELS[model]["revision"],
        "example_name": example_name,
        "thinking_config": MODELS[model]["thinking"],
        "messages": prepare_input_messages(example_name, model=model, relative_paths=True),
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "sampling": SAMPLING_PARAMETERS if seed is not None else {"temperature": 0},
    }
