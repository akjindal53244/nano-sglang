"""Compare a configured checkpoint on one or more conversations.

Default: greedy Transformers vs stock nanosgl. Use --serving for experimental batched Qwen3.8 decode.
Use --temperature 1 for one draw per seed. See tests/README.md for report files.

python tests/parity.py
python tests/parity.py example list
python tests/parity.py example candy --libraries transformers
python tests/parity.py example candy --libraries nanosgl --reuse transformers
python tests/parity.py --temperature 1 --seeds 42 123 456 789 1024
"""

import argparse
import json
import sys
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.replay.inputs import (
    EXAMPLES,
    INKLING_MODEL,
    MODEL,
    MODELS,
    prepare_generation_request,
    trace_path,
)
from tests.replay.runner import run_nanosgl, run_transformers
from tests.replay.scores import (
    INKLING_VOCAB_SIZE,
    compare_full_distributions,
    write_parity_report,
    write_reasoning_report,
)
from tests.replay.sglang import measure_inkling_reply_kl, run_sglang, write_sglang_report

LIBRARIES = ("transformers", "nanosgl", "sglang")
DEFAULT_SEEDS = [42, 123, 456, 789, 1024]


def parse_arguments(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", nargs="?", choices=["example"])
    parser.add_argument("example_name", nargs="?", choices=["list", *EXAMPLES])
    parser.add_argument("--model", choices=MODELS, default=MODEL)
    parser.add_argument("--examples", nargs="+", choices=EXAMPLES)
    parser.add_argument("--libraries", nargs="+", choices=LIBRARIES, default=LIBRARIES[:2])
    saved = parser.add_mutually_exclusive_group()
    saved.add_argument(
        "--reuse",
        nargs="+",
        choices=LIBRARIES,
        default=(),
        help="Require existing traces for these libraries and include them in the comparison.",
    )
    saved.add_argument(
        "--resume",
        action="store_true",
        help="Run only missing requests for the selected libraries.",
    )
    parser.add_argument("--temperature", type=float, choices=[0, 1], default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=8192,
        help="Token budget per reply, including reasoning. Defaults to %(default)s.",
    )
    parser.add_argument(
        "--serving",
        action="store_true",
        help="Opt in to batched projections and paged FlashInfer decode for Qwen3.8",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--full-kl",
        action="store_true",
        help="Compare full distributions. For Inkling with SGLang, also score the Transformers reply over the entire vocabulary. Allow 55 GiB scratch for Qwen3.8 greedy.",
    )
    args = parser.parse_args(argv)
    if args.model == INKLING_MODEL and args.serving:
        parser.error("--serving is only available for Qwen3.8")
    if args.output_dir is None:
        folder = (
            "inkling"
            if args.model == INKLING_MODEL
            else "qwen38-serving"
            if args.serving
            else "qwen38"
        )
        args.output_dir = Path(".parity") / folder
    if args.command and not args.example_name:
        parser.error("Choose an example or list")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide distinct seeds for independent samples")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    if args.examples and args.example_name:
        parser.error("Choose either example NAME or --examples")
    args.example_names = (
        [args.example_name]
        if args.example_name and args.example_name != "list"
        else args.examples or list(EXAMPLES)
    )
    if len(set(args.example_names)) != len(args.example_names):
        parser.error("Choose each example only once")
    if not args.temperature:
        args.seeds = [None]  # Greedy generation runs once, without a random seed.

    if (
        args.model != INKLING_MODEL
        and args.full_kl
        and (
            args.resume or not {"transformers", "nanosgl"} <= set(args.libraries) - set(args.reuse)
        )
    ):
        parser.error("--full-kl needs fresh transformers and nanosgl runs")
    args.libraries = set(args.libraries) | set(args.reuse)
    return args


def prepare_runs(args):
    """Pair requests with their output paths and check references before loading weights."""
    runs, saved_results = [], {}
    for seed, example_name in product(args.seeds, args.example_names):
        request = prepare_generation_request(
            example_name, args.max_new_tokens, seed, model=args.model
        )
        output_paths = {}
        for library in args.libraries:
            path = args.output_dir / trace_path(example_name, library, seed)
            output_paths[library] = path
            if not args.resume and library not in args.reuse:
                continue
            if not path.exists():
                if library in args.reuse:
                    raise SystemExit(f"Missing reference {path}")
                continue
            result = json.loads(path.read_text())
            if library == "nanosgl" and result.get("execution_mode", "reference") != (
                "serving" if args.serving else "reference"
            ):
                raise SystemExit(f"Different nanosgl execution mode in {path}")
            if result.get("request") != request:
                raise SystemExit(f"Different request in {path}")
            if args.model == INKLING_MODEL and library != "sglang":
                raw = path.with_suffix(".f32")
                expected = len(result["logprobs"]) * INKLING_VOCAB_SIZE * 4
                if not raw.exists() or raw.stat().st_size != expected:
                    raise SystemExit(
                        f"Missing or incomplete {raw}. Rerun {library} without --reuse."
                    )
            if library == "sglang" and seed is not None:
                if result["example_order"] != args.example_names:
                    raise SystemExit(f"Different SGLang sample order in {path}")
            print(f"Reusing {path}\n{result['answer']}", flush=True)
            saved_results[path] = result
        runs.append((request, output_paths))
    return runs, saved_results


def run_transformers_isolated(batches, score_dir):
    # Even a small cuBLAS workspace can keep the entire 51 GiB weight allocation
    # reserved. Exiting the process releases both before loading the next engine.
    worker = get_context("spawn").Process(target=run_transformers, args=(batches, score_dir))
    worker.start()
    worker.join()
    if worker.exitcode:
        raise RuntimeError(f"Transformers exited with code {worker.exitcode}")


def run_models(args, score_dir=None):
    """Load one model at a time. Every library saves its own free reply."""
    runs, saved_results = prepare_runs(args)
    if "transformers" in args.libraries:
        batches = [
            [(request, output_paths["transformers"])]
            for request, output_paths in runs
            if output_paths["transformers"] not in saved_results
        ]
        if batches and len(args.libraries) > 1:
            run_transformers_isolated(batches, score_dir)
        elif batches:
            run_transformers(batches)

    if "nanosgl" in args.libraries:
        nanosgl_runs = []
        for request, output_paths in runs:
            output_path = output_paths["nanosgl"]
            saved_reply = saved_results.get(output_path)
            # A free reply may diverge. Score identical histories on a separate pass.
            reference_token_ids = None
            if "transformers" in output_paths:
                path = output_paths["transformers"]
                reference = saved_results.get(path) or json.loads(path.read_text())
                reference_token_ids = reference["generated_ids"]
            if saved_reply and reference_token_ids in (
                None,
                saved_reply["generated_ids"],
                saved_reply.get("replay", {}).get("generated_ids"),
            ):
                continue
            nanosgl_runs.append((request, output_path, saved_reply, reference_token_ids))
        if nanosgl_runs:
            run_nanosgl(nanosgl_runs, reference=not args.serving, score_dir=score_dir)

    if "sglang" in args.libraries:
        for _, paths in runs:
            if "transformers" in paths and paths["transformers"] not in saved_results:
                saved_results[paths["transformers"]] = json.loads(paths["transformers"].read_text())
        for seed in args.seeds:
            runs_for_seed = [
                (request, output_paths["sglang"])
                for request, output_paths in runs
                if request["seed"] == seed
            ]
            run_sglang(runs_for_seed, saved_results)
    result_paths = [paths for _, paths in runs]
    if (
        args.full_kl
        and args.model == INKLING_MODEL
        and {"transformers", "sglang"} <= args.libraries
    ):
        measure_inkling_reply_kl(result_paths)
    return result_paths


def write_reports(args, result_paths):
    if not args.temperature and len(args.libraries) == 1:
        return 0
    output_dir = args.output_dir / args.example_name if args.example_name else args.output_dir
    mode = "sampling" if args.temperature else "greedy"
    results = [
        {library: json.loads(path.read_text()) for library, path in output_paths.items()}
        for output_paths in result_paths
    ]
    if args.model == INKLING_MODEL and {"transformers", "nanosgl"} <= args.libraries:
        for run, paths in zip(results, result_paths, strict=True):
            reference, result = run["transformers"], run["nanosgl"]
            if reference["prompt_ids"] != result["prompt_ids"]:
                continue
            replay = reference["generated_ids"] != result["generated_ids"]
            if not replay:
                result.pop("replay", None)
            trace = result["replay"] if replay else result
            if trace["generated_ids"] != reference["generated_ids"]:
                raise ValueError("Full-vocabulary KL needs identical histories")
            trace.update(
                compare_full_distributions(
                    paths["transformers"].with_suffix(".f32"),
                    paths["nanosgl"].with_suffix(".replay.f32" if replay else ".f32"),
                    len(reference["logprobs"]),
                    raw=True,
                )
            )
            paths["nanosgl"].write_text(
                json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n"
            )
    if args.temperature:
        write_reasoning_report(results, output_dir)
    if "sglang" in args.libraries and len(args.libraries) > 1:
        write_sglang_report(results, output_dir, mode)
    if {"transformers", "nanosgl"} <= args.libraries:
        return write_parity_report(
            results, output_dir, mode, serving=args.serving, require_full_kl=args.full_kl
        )
    return 0


def main(argv=None):
    args = parse_arguments(argv)
    if args.example_name == "list":
        for example_name in args.example_names:
            example = EXAMPLES[example_name]
            print(f"{example_name:18} {example['question'].splitlines()[-1]}")
        return 0

    print(
        f"{args.model} · {MODELS[args.model]['thinking']} · temperature {args.temperature} · "
        f"{args.output_dir.resolve()}",
        flush=True,
    )
    if "nanosgl" in args.libraries:
        print("nanosgl mode:", "serving" if args.serving else "reference", flush=True)
    if args.full_kl and args.model != INKLING_MODEL:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir) as scratch:
            result_paths = run_models(args, Path(scratch))
    else:
        result_paths = run_models(args)
    return write_reports(args, result_paths)


if __name__ == "__main__":
    raise SystemExit(main())
