"""Replay visual prompts and cached continuations against Qwen3.8-27B.

    python tests/multimodal.py hf --out /tmp/hf.json
    python tests/multimodal.py nano --reference /tmp/hf.json --out /tmp/eager.json
    python tests/multimodal.py hf --reference /tmp/hf.json --chunk 17 --out /tmp/hf-chunks.json
    python tests/multimodal.py nano --reference /tmp/hf-chunks.json --chunk 17 --out /tmp/chunks.json

Each run starts a new process so only one copy of the weights needs to fit.
The third command saves the split reference before comparing against unsplit HF.
That diagnostic exits 1 on the pinned checkpoint. Use the saved file for step four.
"""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
from unittest.mock import patch

import parity
import torch
from PIL import Image

SPEC = parity.QWEN_MODELS["qwen3.8-27b"]
MEDIA = parity.REPORTS / "inputs" / "media"
STEPS = 16


def cases(natural=False):
    """Load the published inputs. A frame list preserves the exact sampled RGB values."""

    if natural:
        for chat in json.loads((MEDIA / "natural.json").read_text()):
            part = chat[0]["content"][0]
            kind = part["type"]
            path = MEDIA / part[kind]
            part[kind] = str(path)
            yield path.stem, chat
        return

    def image(path):
        with Image.open(MEDIA / path) as source:
            return source.convert("RGB")

    for name, case in json.loads((MEDIA / "cases.json").read_text()).items():
        items = [
            [image(frame) for frame in item] if isinstance(item, list) else image(item)
            for item in case["attachments"]
        ]
        yield name, messages(items, case["text"])


def messages(items, question):
    """Use the same content blocks for both processors."""
    parts = [
        {"type": "video", "video": x} if isinstance(x, list) else {"type": "image", "image": x}
        for x in items
    ]
    return [{"role": "user", "content": parts + [{"type": "text", "text": question}]}]


def signature(inputs, positions, delta):
    """Token IDs alone cannot distinguish the red and blue images."""
    digest = hashlib.sha256()
    for key in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"):
        if key in inputs:
            digest.update(inputs[key].cpu().numpy().tobytes())
    return {
        "pixels_and_grids": digest.hexdigest(),
        "positions": hashlib.sha256(positions.long().cpu().numpy().tobytes()).hexdigest(),
        "delta": int(delta),
    }


def trace(ids, scores, tops, greedy, finish, features):
    """Keep the existing dense metrics and their checks on all prompt and decode rows."""
    return {
        "tokenized": ids,
        "logprobs": scores,
        "top_ids": [i for i, _ in tops[-parity.TOP_WINDOW :]],
        "top_logprobs": [s for _, s in tops[-parity.TOP_WINDOW :]],
        "greedy": greedy,
        "finish": finish,
        "media": features,
    }


def hf_prefill(model, inputs, chunk):
    """Optionally split the decoder *after* HF merges vision features and builds M-RoPE."""
    if not chunk:
        return model.model(**inputs, use_cache=True)
    text = model.model.language_model
    forward = text.forward

    def split(*, inputs_embeds, position_ids, **kwargs):
        """Each test is one unpadded prompt. Carry HF's cache across the slices."""
        cache, parts = None, []
        for x, pos in zip(
            inputs_embeds.split(chunk, dim=1), position_ids.split(chunk, dim=-1), strict=True
        ):
            out = forward(inputs_embeds=x, position_ids=pos, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            parts.append(out.last_hidden_state)
        out.last_hidden_state = torch.cat(parts, dim=1)
        return out

    with patch.object(text, "forward", split):
        return model.model(**inputs, use_cache=True)


def hf_scores(model, inputs, vocab_size, chunk, targets=None):
    """Free-run or force one continuation. Score even the last row before each seam."""
    outputs = hf_prefill(model, inputs, chunk)
    scores, tops, generated = [], [], []
    hidden = outputs.last_hidden_state[0]
    width = chunk or len(hidden)
    for start in range(0, len(hidden) - 1, width):
        end = min(start + width, len(hidden) - 1)
        ids = inputs.input_ids[0, start + 1 : end + 1]
        parity.score_prompt(model.lm_head, hidden[start:end], ids, scores, tops)
    logits = model.lm_head(hidden[-1:])
    for step in range(STEPS):
        if targets is None:
            token = logits[:, :vocab_size].argmax(-1)
        else:
            token = torch.tensor([targets[step]], device=logits.device)
        parity.score_rows(parity.raw_scores(logits), token, scores, tops)
        generated.append(token.item())
        if step + 1 < STEPS:
            outputs = model(token[:, None], past_key_values=outputs.past_key_values, use_cache=True)
            logits = outputs.logits[0]
    return scores, tops, generated


def hf_inputs(proc, chat):
    """Use HF's own video loader and the same pixel budget as the server."""
    from transformers.video_utils import load_video

    kwargs = {}
    for part in chat[0]["content"]:
        if part["type"] != "video":
            continue
        video = part["video"]
        if isinstance(video, list):
            meta = {"total_num_frames": 4, "fps": 24, "frames_indices": [0, 1, 2, 3]}
        else:
            # This case has one MP4. Use explicit PyAV to avoid torchvision's
            # legacy video decoder, and sample once at the original frame rate.
            vp = proc.video_processor
            part["video"], meta = load_video(
                video, backend="pyav", sample_indices_fn=vp.sample_frames
            )
            size = dict(vp.size, longest_edge=8192 * vp.patch_size**2 * vp.temporal_patch_size)
            kwargs["videos_kwargs"] = {"size": size}
        kwargs.update(do_sample_frames=False, video_metadata=[meta])
    return proc.apply_chat_template(
        chat,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs=kwargs,
    )


def hf(path, chats, reference, chunk):
    """Let Transformers render and encode the whole prompt, then advance its cache one step at a time."""
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    proc = AutoProcessor.from_pretrained(path)
    model = (
        Qwen3_5ForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .cuda()
    )
    for i, (name, chat) in enumerate(chats.items()):
        inputs = hf_inputs(proc, chat)
        positions, delta = model.model.get_rope_index(**inputs)
        features = signature(inputs, positions[:, 0], delta)
        ids = inputs.input_ids[0].tolist()
        if reference and (features != reference["media"][i] or ids != reference["prompts"][i]):
            raise ValueError("HF input changed between whole and chunked prefill")
        inputs = inputs.to("cuda")
        scores, tops, greedy = hf_scores(model, inputs, len(proc.tokenizer), chunk)
        # A split can change a greedy choice. Keep that result for the stopping
        # test but compare probabilities on the original, identical history.
        if reference and greedy != reference["continuations"][i]:
            scores, tops, _ = hf_scores(
                model, inputs, len(proc.tokenizer), chunk, reference["continuations"][i]
            )
        finish = ["length", STEPS]
        for step, token in enumerate(greedy):
            if token in model.generation_config.eos_token_id:
                finish = ["stop", step]
                break
        print(
            name, features["delta"], len(ids), finish, proc.decode(greedy[: finish[1]]), flush=True
        )
        yield trace(ids, scores, tops, greedy, finish, features)


def replay(llm, prompt, targets):
    """Score each prompt row at its real chunk boundary. Then force the reference's IDs."""
    import nanosgl.engine as engine
    from nanosgl.core import SamplingParams

    scores, tops = [], []
    model = llm.scheduler.engine.model
    prompt_len = len(prompt.input_ids)
    unfinished = False

    def score_chunk(_module, inputs, hidden):
        """The last row of an unfinished chunk predicts the first ID of the next."""
        nonlocal unfinished
        batch = inputs[0]
        unfinished = batch.is_prefill and batch.reqs[0].is_prefill_chunk
        if batch.is_prefill:
            req = batch.reqs[0]
            ids = req.input_ids[req.cached_len + 1 : min(req.scheduled_len + 1, prompt_len)]
            parity.score_prompt(
                model.lm_head,
                hidden[: len(ids)],
                torch.tensor(ids, device=hidden.device),
                scores,
                tops,
            )

    def force(logits, args):
        """The scheduler discards samples while a prompt is incomplete."""
        if unfinished:
            return original(logits, args)
        index = len(scores) - (prompt_len - 1)
        token = torch.tensor([targets[index]], device=logits.device)
        parity.score_rows(parity.raw_scores(logits), token, scores, tops)
        return token

    original = engine.sample
    with model.model.register_forward_hook(score_chunk), patch.object(engine, "sample", force):
        (output,) = llm.generate([prompt], SamplingParams(max_tokens=STEPS, ignore_eos=True))
    if output["token_ids"] != targets:
        raise ValueError("The engine did not consume the complete forced continuation")
    return scores, tops


def nano(path, chats, reference, chunk):
    """First let the requests run freely together. Then compare on identical histories."""
    from nanosgl.core import SamplingParams
    from nanosgl.llm import LLM
    from nanosgl.media import MediaProcessor

    proc = MediaProcessor(path)
    prompts = [proc.prepare(chat, enable_thinking=False) for chat in chats.values()]
    features = [signature(p.inputs, p.positions, p.delta) for p in prompts]
    if features != reference["media"] or [p.input_ids for p in prompts] != reference["prompts"]:
        raise ValueError("Processor mismatch in pixels, grids, positions, deltas or token IDs")
    with LLM(
        path,
        max_running_req=8,
        num_page_override=4096,
        max_seq_len_override=4096,
        max_extend_tokens=chunk or 4096,
        cuda_graph_bs=[],
        overlap=bool(chunk),
    ) as llm:
        results = llm.generate(prompts, SamplingParams(max_tokens=STEPS))
        for p, features_i, result, targets in zip(
            prompts, features, results, reference["continuations"], strict=True
        ):
            scores, tops = replay(llm, p, targets)
            greedy = result["token_ids"]
            finish = ["stop" if len(greedy) < STEPS else "length", len(greedy)]
            yield trace(p.input_ids, scores, tops, greedy, finish, features_i)


def report(rows, chats, reference, chunk, engine):
    """Record the actual model, inputs and scores. Reuse the dense comparison limits."""
    data = {
        "model": SPEC["model"],
        "model_commit": SPEC["revision"],
        "engine": engine,
        "format_version": parity.FORMAT_VERSION,
        "gpu": torch.cuda.get_device_name(),
        "dtype": "bfloat16",
        "packages": {
            n: importlib.metadata.version(n)
            for n in ("torch", "transformers", "torchvision", "fla-core")
        },
        "chunk": chunk,
        "cases": list(chats),
    }
    for row in rows:
        for key, value in row.items():
            data.setdefault(key, []).append(value)
    data["prompts"] = data["tokenized"]
    data["continuations"] = reference["continuations"] if reference else data["greedy"]
    if engine == "hf":
        data["greedy"] = [
            ids[:n] for ids, (_, n) in zip(data["greedy"], data["finish"], strict=True)
        ]
    parity.validate_report(data)
    return data


@torch.inference_mode()
def main():
    """Record one side of the comparison, returning nonzero for a failed gate."""
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["hf", "nano"])
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--chunk", type=int)
    parser.add_argument(
        "--natural", action="store_true", help="Use the mallard photo and Mars rover MP4"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.chunk is not None and args.chunk < 1:
        parser.error("--chunk must be positive")
    if args.engine == "nano" and not args.reference:
        parser.error("Nano requires --reference")
    if args.engine == "hf" and args.reference and not args.chunk:
        parser.error("Use --chunk with an existing HF reference")
    chats = dict(cases(args.natural))
    reference = None
    if args.reference:
        if args.reference.resolve() == args.out.resolve():
            parser.error("Choose a separate output file to preserve the HF reference")
        reference = json.loads(args.reference.read_text())
        parity.validate_report(reference)
        expected_chunk = args.chunk if args.engine == "nano" else None
        if (
            reference["engine"] != "hf"
            or reference["model"] != SPEC["model"]
            or reference["model_commit"] != SPEC["revision"]
            or reference.get("cases") != list(chats)
            or reference["chunk"] not in (None, expected_chunk)
        ):
            parser.error("--reference must be this experiment's HF report")
    path = snapshot_download(
        SPEC["model"],
        revision=SPEC["revision"],
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.model", "*.txt", "*.tiktoken"],
    )
    run, engine = (hf, "hf") if args.engine == "hf" else (nano, "nanosgl")
    rows = run(path, chats, reference, args.chunk)
    data = report(rows, chats, reference, args.chunk, engine)
    args.out.write_text(json.dumps(data, allow_nan=False) + "\n")
    if args.reference:
        return parity.compare([str(args.reference), str(args.out)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
