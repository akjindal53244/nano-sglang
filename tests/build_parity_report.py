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
)
from tests.replay.scores import compare_generation_results, reasoning_token_count
from tests.replay.sglang import compare_with_sglang

REPORT = Path(__file__).resolve().parents[1] / "docs/parity"
COMPARISONS = ("greedy", "sampling", "sglang-greedy-comparison", "sglang-sampling-comparison")


def load_runs(results, comparisons, model=MODEL, *, require_all_inputs=True):
    """Recompute every row before bundling it, so stale summaries cannot hide a changed trace."""
    for mode in ("greedy", "sampling"):
        if mode not in comparisons:
            continue
        rows = comparisons[mode]
        sglang_comparison = comparisons.get(f"sglang-{mode}-comparison", [])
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
        sglang_rows = []
        for row in rows:
            seed = row["seed"]
            suffix = "greedy" if seed is None else f"sample-{seed}"
            example = row["example_name"]
            directory = results if results.name == example else results / example
            libraries = ["transformers", "nanosgl"]
            if (example, seed) in sglang_inputs:
                libraries.append("sglang")
            traces = {
                library: json.loads((directory / f"{library}-{suffix}.json").read_text())
                for library in libraries
            }
            request = traces["transformers"]["request"]
            if request != prepare_generation_request(
                example, request["max_new_tokens"], seed, model
            ):
                raise ValueError(f"Input or settings changed since {example}/transformers-{suffix}")
            if compare_generation_results(traces["transformers"], traces["nanosgl"]) != row:
                raise ValueError(f"Rebuild {mode}.json before exporting {example}/{suffix}")
            if "sglang" in traces:
                sglang = traces["sglang"]
                if seed is not None and sglang["example_order"] != inputs:
                    raise ValueError(f"Different SGLang sample order in {example}/sglang-{suffix}")
                for library in ("transformers", "nanosgl"):
                    sglang_rows.append(
                        {"reference": library, **compare_with_sglang(traces[library], sglang)}
                    )
            for library, trace in traces.items():
                yield f"{example}/{library}-{suffix}", trace
        if sglang_rows != sglang_comparison:
            raise ValueError(f"Rebuild sglang-{mode}-comparison.json before exporting")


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
        # Show the exact chronological frames fed to the still-image model.
        # Browser video seeking can silently land on a neighboring frame.
        request = run["request"]
        if "video_frame_indices" in request and not frames:
            images = render_messages(request)[-1]["content"][:-1]
            for index, item in zip(request["video_frame_indices"], images, strict=True):
                png = io.BytesIO()
                item["image"].save(png, format="PNG")
                frames[index] = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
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
    return {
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
        if not args.publish:
            evidence["local"] = True  # Saved traces don't identify the GPU or CUDA build.
        raw = json.dumps(evidence, separators=(",", ":"), allow_nan=False).encode()
        encoded = base64.b64encode(gzip.compress(raw, mtime=0)).decode()
        script = f'window.parityData = "{encoded}";\n'
        if args.publish:
            if not inkling and set(evidence["comparisons"]) != set(COMPARISONS):
                raise ValueError("Publish both Qwen modes with all three libraries")
            for name, rows in evidence["comparisons"].items():
                if rows != json.loads((published.parent / f"{name}.json").read_text()):
                    raise ValueError(f"Update {name}.json before publishing this report")
            published.write_text(script)
    write_standalone_report(script, output_dir / "report.html", args.model)


if __name__ == "__main__":
    main()
