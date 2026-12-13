"""Build the offline Qwen report from both complete three-library runs. No inference."""

import argparse
import base64
import gzip
import json
import mimetypes
import os
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.replay.inputs import EXAMPLES, REVISION, prepare_generation_request
from tests.replay.scores import compare_with_transformers
from tests.replay.sglang import compare_with_sglang

REPORT = Path(__file__).resolve().parents[1] / "docs/parity"
COMPARISONS = ("greedy", "sampling", "sglang-greedy-comparison", "sglang-sampling-comparison")


def load_runs(results, comparisons):
    """Recompute every row before bundling it, so stale summaries cannot hide a changed trace."""
    for mode in ("greedy", "sampling"):
        rows = comparisons[mode]
        seeds = [None] if mode == "greedy" else list(dict.fromkeys(row["seed"] for row in rows))
        if mode == "sampling" and (not seeds or None in seeds):
            raise ValueError("Expected at least one sampling seed")
        expected = [(name, seed) for seed in seeds for name in EXAMPLES]
        if [(row["example_name"], row["seed"]) for row in rows] != expected:
            raise ValueError(f"Expected all six inputs in order for each seed in {mode}.json")
        sglang_rows = []
        comparisons[mode] = []
        for row in rows:
            seed = row["seed"]
            suffix = "greedy" if seed is None else f"sample-{seed}"
            names = [
                f"{row['example_name']}/{library}-{suffix}"
                for library in ("transformers", "nanosgl", "sglang")
            ]
            traces = [json.loads((results / f"{name}.json").read_text()) for name in names]
            transformers, nanosgl, sglang = traces
            request = prepare_generation_request(
                row["example_name"], transformers["request"]["max_new_tokens"], seed
            )
            if transformers["request"] != request:
                raise ValueError(f"Input or settings changed since {names[0]}")
            if seed is not None and sglang["example_order"] != list(EXAMPLES):
                raise ValueError(f"Different SGLang sample order in {names[2]}")
            comparisons[mode].append(compare_with_transformers(transformers, nanosgl))
            for library, reference in (("transformers", transformers), ("nanosgl", nanosgl)):
                sglang_rows.append({"reference": library, **compare_with_sglang(reference, sglang)})
            yield from zip(names, traces, strict=True)
        comparisons[f"sglang-{mode}-comparison"] = sglang_rows


def collect_evidence(results: Path):
    from tokenizers import Tokenizer

    comparisons = {name: json.loads((results / f"{name}.json").read_text()) for name in COMPARISONS}
    runs, token_ids = {}, set()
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

    for name, run in load_runs(results, comparisons):
        runs[name] = run
        token_ids.update(run["prompt_ids"])
        for scores in [run, run["replay"]] if "replay" in run else [run]:
            token_ids.update(scores["generated_ids"])
            for predictions in scores["top5"]:
                if predictions:
                    token_ids.update(predictions[0])
            for field in ("prompt_ids", "generated_ids", "logprobs", "top5"):
                if field in scores:
                    scores[field] = list(store_blocks(scores[field]))

    snapshot = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots" / REVISION
    tokenizer = Tokenizer.from_file(
        str(Path(os.getenv("NANOSGL_QWEN_PATH", snapshot)) / "tokenizer.json")
    )
    tokens = {}
    for token_id in sorted(token_ids):
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        # Some top-five candidates are only a fragment of a UTF-8 character.
        tokens[token_id] = tokenizer.id_to_token(token_id) if "�" in text else text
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
    }


def write_standalone_report(script, output):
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
    html = (REPORT / "report.html").read_text()
    html = html.replace(
        '<link rel="stylesheet" href="report.css">',
        f"<style>{(REPORT / 'report.css').read_text()}</style>",
    )
    html = html.replace(
        '<script src="qwen3.8-27b/evidence.js"></script>',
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
    parser.add_argument("--output-dir", type=Path, default=Path(".parity/qwen38"))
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
    published = REPORT / "qwen3.8-27b/evidence.js"
    if args.from_published:
        script = published.read_text()
    else:
        evidence = collect_evidence(args.output_dir)
        if not args.publish:
            evidence["local"] = True
        raw = json.dumps(evidence, separators=(",", ":"), allow_nan=False).encode()
        encoded = base64.b64encode(gzip.compress(raw, mtime=0)).decode()
        script = f'window.parityData = "{encoded}";\n'
        if args.publish:
            for name, rows in evidence["comparisons"].items():
                if rows != json.loads((published.parent / f"{name}.json").read_text()):
                    raise ValueError(f"Update {name}.json before publishing this report")
            published.write_text(script)
    write_standalone_report(script, args.output_dir / "report.html")


if __name__ == "__main__":
    main()
