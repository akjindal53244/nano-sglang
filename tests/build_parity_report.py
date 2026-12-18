"""Build an offline parity report from the saved comparisons and token scores. No inference."""

import argparse
import base64
import gzip
import io
import json
import mimetypes
import os
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.replay.inputs import (
    EXAMPLES,
    INKLING_MODEL,
    MODEL,
    prepare_generation_request,
    render_messages,
    trace_path,
)
from tests.replay.scores import compare_with_transformers, reasoning_token_count
from tests.replay.sglang import compare_with_sglang

REPORT = Path(__file__).resolve().parents[1] / "docs/parity"
COMPARISONS = ("greedy", "sampling", "sglang-greedy-comparison", "sglang-sampling-comparison")


def load_runs(results, comparisons, model=MODEL, *, require_all_inputs=True):
    """Recompute every row before bundling it, so stale summaries cannot hide a changed trace."""
    for mode in ("greedy", "sampling"):
        if mode not in comparisons:
            continue
        rows = comparisons[mode]
        sglang_comparison = comparisons.pop(f"sglang-{mode}-comparison", [])
        sglang_inputs = {(row["example_name"], row["seed"]) for row in sglang_comparison}
        seeds = [None] if mode == "greedy" else list(dict.fromkeys(row["seed"] for row in rows))
        if mode == "sampling" and (not seeds or None in seeds):
            raise ValueError("Expected at least one sampling seed")
        inputs = (
            list(EXAMPLES)
            if require_all_inputs
            else list(dict.fromkeys(row["example_name"] for row in rows))
        )
        expected = [(name, seed) for seed in seeds for name in inputs]
        if not rows or [(row["example_name"], row["seed"]) for row in rows] != expected:
            raise ValueError(f"Expected all six inputs in order for each seed in {mode}.json")
        if sglang_inputs - set(expected) or (
            require_all_inputs and sglang_inputs and sglang_inputs != set(expected)
        ):
            raise ValueError(f"Different SGLang inputs or seeds in {mode} comparisons")
        # Rows identify the inputs and seeds. Derive every value from the
        # actual traces, including any newly collected reference replays.
        comparisons[mode] = []
        sglang_rows = []
        for example, seed in expected:
            directory = results.parent if results.name == example else results
            libraries = ["transformers", "nanosgl"]
            if (example, seed) in sglang_inputs:
                libraries.append("sglang")
            paths = {library: trace_path(example, library, seed) for library in libraries}
            traces = {
                key: json.loads((directory / path).read_text()) for key, path in paths.items()
            }
            request = traces["transformers"]["request"]
            if request != prepare_generation_request(
                example, request["max_new_tokens"], seed, model=model
            ):
                raise ValueError(f"Input or settings changed since {paths['transformers']}")
            comparisons[mode].append(
                compare_with_transformers(traces["transformers"], traces["nanosgl"])
            )
            if "sglang" in traces:
                sglang = traces["sglang"]
                if seed is not None and sglang["example_order"] != inputs:
                    raise ValueError(f"Different SGLang sample order in {paths['sglang']}")
                for library in ("transformers", "nanosgl"):
                    sglang_rows.append(
                        {
                            "reference": library,
                            **compare_with_sglang(traces[library], sglang, library),
                        }
                    )
            for library, trace in traces.items():
                yield paths[library].with_suffix("").as_posix(), trace
        if sglang_rows:
            comparisons[f"sglang-{mode}-comparison"] = sglang_rows


def collect_evidence(results: Path, model=MODEL, *, require_all_inputs=True):
    from tokenizers import Tokenizer

    comparisons = {}
    for name in COMPARISONS:
        path = results / f"{name}.json"
        if path.exists():
            comparisons[name] = json.loads(path.read_text())
    if not comparisons:
        raise ValueError(f"No saved comparisons in {results}")
    for mode in ("greedy", "sampling"):
        if mode not in comparisons and f"sglang-{mode}-comparison" in comparisons:
            raise ValueError(f"Missing Transformers vs nanosgl comparison in {mode}.json")
    runs, token_ids, frames = {}, set(), {}
    chunks, chunk_indices = [], {}

    # The same prompt and scores recur across seeds and engines. Store each block
    # once, retaining every original number and the order of every trace.
    def store_blocks(values):
        for start in range(0, len(values), 256):
            block = values[start : start + 256]
            key = json.dumps(block, separators=(",", ":"))
            if key not in chunk_indices:
                chunk_indices[key] = len(chunks)
                chunks.append(block)
            yield chunk_indices[key]

    for name, run in load_runs(results, comparisons, model, require_all_inputs=require_all_inputs):
        runs[name] = run
        if model == INKLING_MODEL:
            run["reasoning_tokens"] = reasoning_token_count(run)
        # Build previews from the exact decoded frames used for inference.
        # Browser video seeking can silently land on a neighboring frame.
        request = run["request"]
        if "video_frame_indices" in request and not frames:
            images = render_messages(request)[-1]["content"][:-1]
            for index, item in zip(request["video_frame_indices"], images, strict=True):
                preview = io.BytesIO()
                item["image"].thumbnail((360, 640))
                item["image"].save(preview, format="WEBP", quality=85)
                frames[index] = (
                    "data:image/webp;base64," + base64.b64encode(preview.getvalue()).decode()
                )
        token_ids.update(run["prompt_ids"])
        for scores in [run, run["replay"]] if "replay" in run else [run]:
            token_ids.update(scores["generated_ids"])
            for predictions in scores["top5"]:
                if predictions:
                    token_ids.update(predictions[0])
            for field in ("prompt_ids", "generated_ids", "logprobs", "top5", "full_kl"):
                if field in scores:
                    scores[field] = list(store_blocks(scores[field]))

    revision = next(iter(runs.values()))["request"]["revision"]
    snapshot = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + model.replace("/", "--"))
        / "snapshots"
        / revision
    )
    override = "NANOSGL_INKLING_PATH" if model == INKLING_MODEL else "NANOSGL_QWEN_PATH"
    tokenizer = Tokenizer.from_file(str(Path(os.getenv(override, snapshot)) / "tokenizer.json"))
    tokens = {}
    for token_id in sorted(token_ids):
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        # Some top-five candidates are only a fragment of a UTF-8 character.
        # Padded vocabulary IDs can have logits but no tokenizer entry.
        tokens[token_id] = (
            tokenizer.id_to_token(token_id) if "�" in text else text
        ) or f"[ID {token_id}]"
    modes = {
        trace.get("execution_mode", "reference")
        for name, trace in runs.items()
        if "/nanosgl-" in name
    }
    if len(modes) != 1:
        raise ValueError("Cannot combine serving and reference results in one report")
    return {
        "execution_mode": modes.pop(),
        "runs": runs,
        "comparisons": comparisons,
        "tokens": tokens,
        "chunks": chunks,
        "frames": frames,
    }


def write_standalone_report(script, output, model="qwen3.8-27b"):
    # The checkout shares the original input files. The portable copy embeds them.
    media = {}
    for example in EXAMPLES.values():
        if "media" not in example:
            continue
        path = example["media"]
        mime_type = mimetypes.guess_type(path)[0]
        media[path.name] = (
            f"data:{mime_type};base64," + base64.b64encode(path.read_bytes()).decode()
        )
    html = (REPORT / ("inkling.html" if model == "inkling-2-mini" else "report.html")).read_text()
    html = html.replace(
        '<link rel="stylesheet" href="report.css">',
        f"<style>{(REPORT / 'report.css').read_text()}</style>",
    )
    html = html.replace(
        f'<script src="{model}/evidence.js"></script>',
        f"<script>{script}window.parityMedia = {json.dumps(media)};</script>",
    )
    html = html.replace(
        '<script src="report.js"></script>',
        f"<script>{(REPORT / 'report.js').read_text()}</script>",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html)
    print(f"Saved the offline report in {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["qwen3.8-27b", "inkling-2-mini"], default="qwen3.8-27b")
    parser.add_argument("--output-dir", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--from-published",
        action="store_true",
        help="Use the checked-in runs without a model cache",
    )
    source.add_argument(
        "--publish", action="store_true", help="Also update the repository's evidence.js"
    )
    args = parser.parse_args()
    inkling = args.model == "inkling-2-mini"
    output_dir = args.output_dir or Path(".parity/inkling" if inkling else ".parity/qwen38")
    published = REPORT / args.model / "evidence.js"
    if args.from_published:
        script = published.read_text()
    else:
        evidence = collect_evidence(
            output_dir, INKLING_MODEL if inkling else MODEL, require_all_inputs=args.publish
        )
        raw = json.dumps(evidence, separators=(",", ":"), allow_nan=False).encode()
        encoded = base64.b64encode(gzip.compress(raw, mtime=0)).decode()
        script = f'window.parityData = "{encoded}";\n'
        if args.publish:
            if set(evidence["comparisons"]) != set(COMPARISONS):
                raise ValueError("Publish both modes with all three libraries")
            for name, rows in evidence["comparisons"].items():
                if rows != json.loads((published.parent / f"{name}.json").read_text()):
                    raise ValueError(f"Update {name}.json before publishing this report")
            published.write_text(script)
    write_standalone_report(script, output_dir / "report.html", args.model)


if __name__ == "__main__":
    main()
