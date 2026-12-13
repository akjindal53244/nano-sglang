"""Run the configured parity checks and open the printed report.html at any time.

python tests/run_parity.py
python tests/run_parity.py --models Qwen/Qwen3.8-27B --libraries transformers nanosgl --full-kl
python tests/run_parity.py --examples france kv-cache --temperatures 0
"""

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests import parity
from tests.replay.inputs import EXAMPLES, MODEL, MODELS
from tests.replay.scores import exact_parity


def parse_arguments(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--examples", nargs="+", choices=EXAMPLES, default=list(EXAMPLES))
    parser.add_argument(
        "--libraries", "--frameworks", nargs="+", choices=parity.LIBRARIES, default=parity.LIBRARIES
    )
    parser.add_argument("--temperatures", nargs="+", type=int, choices=[0, 1], default=[0, 1])
    parser.add_argument("--seeds", nargs="+", type=int, default=parity.DEFAULT_SEEDS)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument(
        "--full-kl",
        action=argparse.BooleanOptionalAction,
        help="Compare the full vocabulary for fresh Transformers and nanosgl pairs (default). Allow 55 GiB of temporary disk.",
    )
    parser.add_argument(
        "--serving", action="store_true", help="Test the experimental paged Qwen3.8 backend."
    )
    parser.add_argument("--output-root", type=Path, default=Path(".parity/runs"))
    parser.add_argument(
        "--reuse-from",
        type=Path,
        help="Previous timestamped directory containing the requested traces.",
    )
    parser.add_argument("--reuse", nargs="+", choices=parity.LIBRARIES, default=[])
    args = parser.parse_args(argv)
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


def collect_results(folder, mode, libraries, examples, seeds):
    """Use the same comparison rows as the individual CLI, including its replay flags."""
    rows = []
    if {"transformers", "nanosgl"} <= set(libraries):
        for row in json.loads((folder / f"{mode}.json").read_text()):
            rows.append(
                dict(
                    row,
                    pair="Transformers / nanosgl",
                    status="Pass" if exact_parity(row) else "Fail",
                )
            )
    if "sglang" in libraries and len(libraries) > 1:
        for row in json.loads((folder / f"sglang-{mode}-comparison.json").read_text()):
            # SGLang hides visual inputs and has no forced sampling replay.
            status = "Unverified"
            if "positions" in row:
                status = "Pass" if exact_parity(row) else "Fail"
            if not row["complete"]:
                status = "Fail"
            rows.append(dict(row, pair=f"{row['reference']} / SGLang", status=status))
    if len(libraries) == 1:
        library = libraries[0]
        for name in examples:
            for seed in seeds:
                suffix = "greedy" if seed is None else f"sample-{seed}"
                trace = json.loads((folder / name / f"{library}-{suffix}.json").read_text())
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
                suffix = "greedy" if seed is None else f"sample-{seed}"
                relative = Path(job["folder"]) / name / f"{library}-{suffix}.json"
                (directory / relative).parent.mkdir(exist_ok=True)
                shutil.copyfile(args.reuse_from / relative, directory / relative)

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
    job["rows"] = collect_results(folder, mode, args.libraries, job["examples"], seeds)
    if args.full_kl and any(
        row["pair"] == "Transformers / nanosgl"
        and row["status"] == "Pass"
        and "full_kl_max" not in row
        for row in job["rows"]
    ):
        raise RuntimeError("Missing full vocabulary scores")
    if process.returncode and not any(row["status"] == "Fail" for row in job["rows"]):
        raise RuntimeError(f"Runner exited with code {process.returncode}")
    job["status"] = "Done"


def main(argv=None):
    args = parse_arguments(argv)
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
        folder = model.split("/")[-1]
        examples = [
            name
            for name in args.examples
            if MODELS[model]["media"] or "media" not in EXAMPLES[name]
        ]
        for temperature in args.temperatures:
            report["jobs"].append(
                {
                    "model": model,
                    "folder": folder,
                    "temperature": temperature,
                    "examples": examples,
                    "skipped": [name for name in args.examples if name not in examples],
                    "log": f"{folder}/temperature-{temperature}.log",
                    "status": "Queued" if examples else "Skipped",
                    "rows": [],
                }
            )
    print(f"Live report: {(directory / 'report.html').resolve()}", flush=True)
    for job in report["jobs"]:
        if not job["examples"]:
            continue
        job["status"] = "Running"
        write_dashboard(directory, report)
        print(f"{job['model']} · temperature {job['temperature']}", flush=True)
        try:
            run_job(args, directory, job)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            job.update(status="Error", error=str(error))
            with (directory / job["log"]).open("a") as log:
                print(error, file=log)
            print(f"Error: {error}. See {directory / job['log']}", file=sys.stderr)
        write_dashboard(directory, report)

    # Only the complete three-library Qwen run has the inputs for the token explorer.
    if (
        MODEL in args.models
        and args.examples == list(EXAMPLES)
        and set(args.libraries) == set(parity.LIBRARIES)
        and len(args.temperatures) == 2
    ):
        jobs = [job for job in report["jobs"] if job["model"] == MODEL]
        if all(job["status"] == "Done" for job in jobs):
            folder = directory / jobs[0]["folder"]
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("build_parity_report.py")),
                    "--output-dir",
                    str(folder),
                ]
            )
            if result.returncode:
                report["error"] = "Could not build the token explorer"
            else:
                report["explorer"] = f"{folder.name}/report.html"
    report["finished"] = True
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
