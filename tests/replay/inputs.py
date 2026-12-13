"""Six Qwen3.8 conversations, three with a system instruction."""

from pathlib import Path

MODEL = "Qwen/Qwen3.8-27B"
REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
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


def prepare_generation_request(example_name, max_new_tokens, seed):
    """Describe the exact conversation and decoding parameters for this run."""
    return {
        "model": MODEL,
        "revision": REVISION,
        "example_name": example_name,
        "thinking_config": thinking_config,
        "messages": prepare_input_messages(example_name, relative_paths=True),
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "sampling": SAMPLING_PARAMETERS if seed is not None else {"temperature": 0},
    }
