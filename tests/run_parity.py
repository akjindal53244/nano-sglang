"""Run the configured parity checks and open the printed report.html at any time.

python tests/run_parity.py
python tests/run_parity.py --models Qwen/Qwen3.8-27B --libraries transformers nanosgl
python tests/run_parity.py --examples france kv-cache --temperatures 0
python tests/run_parity.py --examples france kv-cache --batch-sizes 2 8 32
python tests/run_parity.py --examples france kv-cache --mixed --temperatures 0 1

Native batches compare Qwen3.8-27B in Transformers and nanosgl with full KL.
The batch defaults are greedy generation, france and kv-cache.
"""

import argparse
import json
import shutil
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests import parity
from tests.replay.inputs import EXAMPLES, INKLING_MODEL, MODEL, MODELS, trace_path
from tests.replay.scores import exact_parity


def parse_arguments(argv, *, batch=False):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", nargs="+", choices=MODELS)
    parser.add_argument("--examples", nargs="+", choices=EXAMPLES)
    parser.add_argument("--libraries", nargs="+", choices=parity.LIBRARIES)
    parser.add_argument("--temperatures", "--temperature", nargs="+", type=float, choices=[0, 1])
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        help="Repeat each example in native Qwen3.8 batches of these sizes",
    )
    layout.add_argument(
        "--mixed",
        action="store_true",
        help="Batch the selected Qwen3.8 examples together, in order",
    )
    parser.add_argument(
        "--max-prefill-length", type=int, help="nanosgl prefill budget for native batches"
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=parity.DEFAULT_SEEDS)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument(
        "--full-kl",
        action=argparse.BooleanOptionalAction,
        help="Compare the full vocabulary for fresh Transformers and nanosgl pairs (default). Allow 55 GiB for all six individual greedy prompts. Batches need space per row.",
    )
    parser.add_argument(
        "--serving", action="store_true", help="Test the experimental paged Qwen3.8 backend."
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--reuse-from",
        type=Path,
        help="Previous timestamped directory containing the requested traces.",
    )
    parser.add_argument("--reuse", nargs="+", choices=parity.LIBRARIES, default=[])
    args = parser.parse_args(argv)
    args.batch = batch or args.mixed or args.batch_sizes is not None
    args.models = args.models or [MODEL]
    args.libraries = args.libraries or (parity.LIBRARIES[:2] if args.batch else parity.LIBRARIES)
    args.examples = args.examples or (["france", "kv-cache"] if args.batch else list(EXAMPLES))
    args.temperatures = args.temperatures or ([0] if args.batch else [0, 1])
    args.temperatures = [int(temperature) for temperature in args.temperatures]
    args.output_root = args.output_root or Path(".parity/batches" if args.batch else ".parity/runs")
    if args.batch:
        args.batch_sizes = args.batch_sizes or [2]
        if args.models != [MODEL] or set(args.libraries) != {"transformers", "nanosgl"}:
            parser.error("Native batches compare Qwen3.8-27B with Transformers and nanosgl")
        if args.serving or args.reuse or args.full_kl is False:
            parser.error("Native batches require fresh default runs with full KL")
        if min(args.batch_sizes) < 1 or (
            args.max_prefill_length is not None and args.max_prefill_length < 1
        ):
            parser.error("Batch sizes and prefill budget must be positive")
        if len(set(args.batch_sizes)) != len(args.batch_sizes):
            parser.error("Batch sizes must be distinct")
    elif args.max_prefill_length is not None:
        parser.error("--max-prefill-length needs --batch-sizes or --mixed")
    if bool(args.reuse) != bool(args.reuse_from) or not set(args.reuse) <= set(args.libraries):
        parser.error("Use --reuse-from DIR and --reuse with libraries selected for this run")
    fresh_pair = {"transformers", "nanosgl"} <= set(args.libraries) - set(args.reuse)
    if args.full_kl is None:
        args.full_kl = fresh_pair
    if args.full_kl and not fresh_pair:
        parser.error("--full-kl requires fresh transformers and nanosgl runs")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    for field in ("models", "examples", "libraries", "temperatures", "seeds"):
        values = getattr(args, field)
        if len(set(values)) != len(values):
            parser.error(f"Duplicate values for --{field}")
    return args


def collect_results(folder, mode, libraries, examples, seeds, require_full_kl):
    """Use the same comparison rows as the individual CLI, including its replay flags."""
    rows = []
    if {"transformers", "nanosgl"} <= set(libraries):
        for row in json.loads((folder / f"{mode}.json").read_text()):
            rows.append(
                dict(
                    row,
                    pair="Transformers / nanosgl",
                    status="Pass" if exact_parity(row, require_full_kl=require_full_kl) else "Fail",
                )
            )
    if "sglang" in libraries and len(libraries) > 1:
        for row in json.loads((folder / f"sglang-{mode}-comparison.json").read_text()):
            # Only pairs with comparable targets can receive an exact score verdict.
            status = "Unverified"
            if "positions" in row:
                status = "Pass" if exact_parity(row, require_full_kl=False) else "Fail"
            if not row["complete"]:
                status = "Fail"
            rows.append(dict(row, pair=f"{row['reference']} / SGLang", status=status))
    if len(libraries) == 1:
        library = libraries[0]
        for name in examples:
            for seed in seeds:
                trace = json.loads((folder / trace_path(name, library, seed)).read_text())
                complete = trace["stop_reason"] == "eos" and trace["answer"]
                rows.append(
                    {
                        "example_name": name,
                        "seed": seed,
                        "pair": library,
                        "answer": trace["answer"],
                        "stop": trace["stop_reason"],
                        "tokens": len(trace["generated_ids"]),
                        "status": "Recorded" if complete else "Fail",
                    }
                )
    return rows


def write_dashboard(directory, report):
    """Refresh a portable HTML summary and its machine-readable counterpart after each job."""
    data = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    (directory / "results.json").write_text(data + "\n")
    template = Path(__file__).with_name("replay").joinpath("suite.html").read_text()
    # Model output is untrusted text. A literal closing tag must not end the script.
    page = template.replace("/* RUN_DATA */", data.replace("<", r"\u003c"))
    (directory / "report.html").write_text(page)


def run_job(args, directory, job):
    """Isolate GPU allocations in a child process. A failed comparison still writes its metrics."""
    folder = directory / job["folder"]
    folder.mkdir(exist_ok=True)
    seeds = args.seeds if job["temperature"] else [None]
    for library in args.reuse:
        for name in job["examples"]:
            for seed in seeds:
                relative = Path(job["folder"]) / trace_path(name, library, seed)
                (directory / relative).parent.mkdir(exist_ok=True)
                shutil.copyfile(args.reuse_from / relative, directory / relative)
                if job["model"] == INKLING_MODEL and library != "sglang":
                    for suffix in (".f32", ".replay.f32"):
                        source = args.reuse_from / relative.with_suffix(suffix)
                        if source.exists():
                            shutil.copyfile(source, directory / relative.with_suffix(suffix))

    command = [
        sys.executable,
        "-u",
        str(Path(parity.__file__)),
        "--model",
        job["model"],
        "--examples",
        *job["examples"],
        "--libraries",
        *args.libraries,
        "--temperature",
        str(job["temperature"]),
        "--seeds",
        *map(str, args.seeds),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--output-dir",
        str(folder),
    ]
    if args.reuse:
        command.extend(["--reuse", *args.reuse])
    if args.serving:
        command.append("--serving")
    if args.full_kl:
        command.append("--full-kl")
    with (directory / job["log"]).open("w", buffering=1) as log:
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as process:
            for line in process.stdout:
                log.write(line)
                if line.startswith(("Running ", "Saved ", "Reusing ", "Scoring ")):
                    print(line.rstrip(), flush=True)
    if (
        process.returncode
        and not (folder / ("sampling.json" if job["temperature"] else "greedy.json")).exists()
    ):
        raise RuntimeError(f"Runner exited with code {process.returncode}")
    mode = "sampling" if job["temperature"] else "greedy"
    job["rows"] = collect_results(
        folder, mode, args.libraries, job["examples"], seeds, args.full_kl
    )
    if process.returncode and not any(row["status"] == "Fail" for row in job["rows"]):
        raise RuntimeError(f"Runner exited with code {process.returncode}")
    job["status"] = "Done"


def main(argv=None, *, batch=False):
    args = parse_arguments(argv, batch=batch)
    started = datetime.now(timezone.utc)
    directory = args.output_root / started.strftime("%Y%m%d-%H%M%S-%fZ")
    directory.mkdir(parents=True)
    report = {
        "started": started.isoformat(timespec="seconds"),
        "libraries": args.libraries,
        "reused": args.reuse,
        "full_kl": args.full_kl,
        "serving": args.serving,
        "seeds": args.seeds if 1 in args.temperatures else [],
        "jobs": [],
        "finished": False,
    }
    for model in args.models:
        folder = "." if args.batch else model.split("/")[-1]
        for temperature in args.temperatures:
            report["jobs"].append(
                {
                    "model": model,
                    "folder": folder,
                    "temperature": temperature,
                    "examples": args.examples,
                    "log": None if args.batch else f"{folder}/temperature-{temperature}.log",
                    "status": "Queued",
                    "rows": [],
                }
            )
    print(f"Live report: {(directory / 'report.html').resolve()}", flush=True)
    for job in report["jobs"]:
        job["status"] = "Running"
        write_dashboard(directory, report)
        print(f"{job['model']} · temperature {job['temperature']}", flush=True)
        try:
            if args.batch:
                from tests.batch_parity import run_batches
                from tests.replay.runner import execution_environment

                job["rows"] = run_batches(args, directory, job["temperature"])
                job["status"] = (
                    "Fail" if any(row["status"] == "Fail" for row in job["rows"]) else "Pass"
                )
                report["environment"] = execution_environment()
            else:
                run_job(args, directory, job)
        except Exception as error:
            # A job can fail inside a model library. Keep its traceback and
            # continue the suite. Interrupts still stop the whole run.
            job.update(status="Error", error=f"{type(error).__name__}: {error}")
            if args.batch:
                job["log"] = f"temperature-{job['temperature']}.log"
            with (directory / job["log"]).open("a") as log:
                traceback.print_exc(file=log)
            print(f"Error: {error}. See {directory / job['log']}", file=sys.stderr)
        write_dashboard(directory, report)

    # The token explorer needs all inputs for both temperatures.
    if (
        not args.batch
        and len(args.models) == 1
        and args.examples == list(EXAMPLES)
        and {"transformers", "nanosgl"} <= set(args.libraries)
        and len(args.temperatures) == 2
    ):
        jobs = report["jobs"]
        if all(job["status"] == "Done" for job in jobs):
            folder = directory / jobs[0]["folder"]
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("build_parity_report.py")),
                    "--model",
                    args.models[0].split("/")[-1].lower(),
                    "--output-dir",
                    str(folder),
                ]
            )
            if result.returncode:
                report["error"] = "Could not build the token explorer"
            else:
                report["explorer"] = f"{folder.name}/report.html"
    report["finished"] = datetime.now(timezone.utc).isoformat() if args.batch else True
    write_dashboard(directory, report)
    rows = [row for job in report["jobs"] for row in job["rows"]]
    failed = sum(row["status"] == "Fail" for row in rows)
    errors = sum(job["status"] == "Error" for job in report["jobs"]) + int("error" in report)
    print(
        f"{len(rows)} results, {failed} failed, {errors} errors. Report: {(directory / 'report.html').resolve()}"
    )
    return int(bool(failed or errors or not rows))


if __name__ == "__main__":
    raise SystemExit(main())
