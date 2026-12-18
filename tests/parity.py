"""Compare Qwen3.8-27B or Inkling-2-Mini with xhigh thinking on six fixed conversations.

The default run compares greedy Transformers and nanosgl replies in .parity/qwen38.
Use --temperature 1 for one draw per seed. See tests/README.md for report files.

python tests/parity.py
python tests/parity.py --model inkling-2-mini
python tests/parity.py example list
python tests/parity.py example candy --libraries transformers
python tests/parity.py example candy --libraries nanosgl --reuse transformers
python tests/parity.py --temperature 1 --seeds 42 123 456 789 1024
"""

import argparse
import json
import sys
from itertools import product
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.replay.inputs import (
    EXAMPLES,
    INKLING_MODEL,
    MODEL,
    prepare_generation_request,
    thinking_config,
)
from tests.replay.runner import run_nanosgl, run_transformers
from tests.replay.scores import (
    INKLING_VOCAB_SIZE,
    compare_full_vocabulary,
    write_parity_report,
    write_reasoning_report,
)
from tests.replay.sglang import run_sglang, write_sglang_report

LIBRARIES = ("transformers", "nanosgl", "sglang")


def parse_arguments(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", nargs="?", choices=["example"])
    parser.add_argument("example_name", nargs="?", choices=["list", *EXAMPLES])
    parser.add_argument("--model", choices=("qwen3.8-27b", "inkling-2-mini"), default="qwen3.8-27b")
    parser.add_argument("--libraries", nargs="+", choices=LIBRARIES, default=LIBRARIES[:2])
    parser.add_argument(
        "--reuse",
        nargs="*",
        choices=LIBRARIES,
        help="Add saved references by name. Without names, resume the selected libraries.",
    )
    parser.add_argument("--temperature", type=float, choices=[0, 1], default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 1024])
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=8192,
        help="Token budget per reply, including reasoning. Defaults to %(default)s.",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    args.model = INKLING_MODEL if args.model == "inkling-2-mini" else MODEL
    if args.output_dir is None:
        args.output_dir = Path(
            ".parity/inkling" if args.model == INKLING_MODEL else ".parity/qwen38"
        )
    if args.command and not args.example_name:
        parser.error("Choose an example or list")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide distinct seeds for independent samples")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    args.example_names = [args.example_name] if args.example_name else list(EXAMPLES)
    if not args.temperature:
        args.seeds = [None]  # Greedy generation runs once, without a random seed.

    args.libraries = set(args.libraries) | set(args.reuse or ())
    return args


def prepare_runs(args):
    """Pair requests with their output paths and check references before loading weights."""
    runs, saved_results = [], {}
    # Named references are required. Bare --reuse takes any existing results.
    reuse = args.libraries if args.reuse == [] else args.reuse or ()
    for seed, example_name in product(args.seeds, args.example_names):
        request = prepare_generation_request(example_name, args.max_new_tokens, seed, args.model)
        run_label = "greedy" if seed is None else f"sample-{seed}"
        output_paths = {}
        for library in args.libraries:
            path = args.output_dir / example_name / f"{library}-{run_label}.json"
            output_paths[library] = path
            if library not in reuse:
                continue
            if not path.exists():
                if args.reuse:
                    raise SystemExit(f"Missing reference {path}")
                continue
            result = json.loads(path.read_text())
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


def run_models(args):
    """Load one model at a time. Every library saves its own free reply."""
    runs, saved_results = prepare_runs(args)
    if "transformers" in args.libraries:
        transformers_runs = [
            (request, output_paths["transformers"])
            for request, output_paths in runs
            if output_paths["transformers"] not in saved_results
        ]
        if transformers_runs and len(args.libraries) > 1:
            # An 8 MiB cuBLAS workspace can keep the entire 51 GiB weight allocation
            # reserved after generation. Exiting the process frees both before the next model.
            from multiprocessing import get_context

            worker = get_context("spawn").Process(
                target=run_transformers, args=(transformers_runs,)
            )
            worker.start()
            worker.join()
            if worker.exitcode:
                raise SystemExit(f"Transformers exited with code {worker.exitcode}")
        elif transformers_runs:
            run_transformers(transformers_runs)

    if "nanosgl" in args.libraries:
        nanosgl_runs = []
        for request, output_paths in runs:
            output_path = output_paths["nanosgl"]
            saved_reply = saved_results.get(output_path)
            # Compare a divergent reply on the reference history in a separate pass.
            reference_token_ids = None
            if "transformers" in output_paths and (
                request["seed"] is not None or args.model == INKLING_MODEL
            ):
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
            run_nanosgl(nanosgl_runs)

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
    return [paths for _, paths in runs]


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
                compare_full_vocabulary(
                    paths["transformers"].with_suffix(".f32"),
                    paths["nanosgl"].with_suffix(".replay.f32" if replay else ".f32"),
                    len(reference["logprobs"]),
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
        return write_parity_report(results, output_dir, mode)
    return 0


def main(argv=None):
    args = parse_arguments(argv)
    if args.example_name == "list":
        for example_name, example in EXAMPLES.items():
            print(f"{example_name:18} {example['question'].splitlines()[-1]}")
        return 0

    print(
        f"{args.model} · {thinking_config['reasoning_effort']} · temperature {args.temperature} · "
        f"{args.output_dir.resolve()}",
        flush=True,
    )
    result_paths = run_models(args)
    return write_reports(args, result_paths)


if __name__ == "__main__":
    raise SystemExit(main())
