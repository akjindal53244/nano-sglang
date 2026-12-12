"""A repeatable single-GPU check: python tests/smoke.py [--page-size 16] [--serial].

Exercise repeated prompts, chunked prefill, graph padding, cancellation, and greedy
generation. Use --cache naive for the Qwen hybrid decoder and --cache radix to
verify prefix hits on a compatible model.

Qwen's hybrid decoder recomputes every input, so each cold run must give exactly
the same logits. A radix cache hit recomputes only the uncached suffix and can
change BF16 rounding. The earlier radix tests allow that shift.
"""

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
from pathlib import Path

# Rounding moves a logit near 30 by a step of 0.125, so whole vectors stay under this
# on average. Reading the wrong KV slots moves them about 0.5; see the guide's
# validation workflow.
MAX_MEAN_LOGIT_SHIFT = 0.25


def generate_recording_logits(llm, prompts, settings):
    """Return outputs, logits by (uid, step), and the real number of prompt tokens computed."""
    import nanosgl.engine as engine

    logits_by_step, current = {}, {}
    prefill_work = 0
    original_forward, original_sample = engine.Engine.forward_batch, engine.sample

    def forward_batch(self, batch, args):
        """Remember the batch, so that sample knows which request each logits row belongs to."""
        nonlocal prefill_work
        if batch.is_prefill:
            prefill_work += sum(request.num_new_tokens for request in batch.reqs)
        current["batch"] = batch
        return original_forward(self, batch, args)

    def sample(logits, args):
        """Save the logits [vocab] of each row that samples an output token, then sample."""
        for row, request in enumerate(current["batch"].reqs):
            if not request.is_prefill_chunk:
                step = request.scheduled_len - request.prompt_len - 1
                logits_by_step[request.uid, step] = logits[row].float().cpu()
        return original_sample(logits, args)

    engine.Engine.forward_batch, engine.sample = forward_batch, sample
    try:
        outputs = llm.generate(prompts, settings)
        for output, params in zip(outputs, settings, strict=True):
            assert len(output["token_ids"]) == params.max_tokens, "Clipped generation budget"
        return outputs, logits_by_step, prefill_work
    finally:
        engine.Engine.forward_batch, engine.sample = original_forward, original_sample


def assert_same_distribution(cold, cached, *, exact=False):
    """Compare each step up to the first differing token; inputs differ after that.

    Returns the worst step's mean |logit shift|, largest |logit shift|, and cosine.
    """
    (cold_outputs, cold_logits, _), (cached_outputs, cached_logits, _) = cold, cached
    worst_mean, worst_max, worst_cosine = 0.0, 0.0, 1.0
    for uid, (a, b) in enumerate(zip(cold_outputs, cached_outputs, strict=True)):
        ids_a, ids_b = a["token_ids"], b["token_ids"]
        same = next((i for i, (x, y) in enumerate(zip(ids_a, ids_b)) if x != y), len(ids_a))
        for step in range(min(same + 1, len(ids_a))):
            x, y = cold_logits[uid, step], cached_logits[uid, step]  # [vocab] each
            shift = (x - y).abs().mean().item()
            if exact:
                assert x.equal(y) and x.isfinite().all(), f"Cold logits changed: {uid=} {step=}"
            else:
                assert shift < MAX_MEAN_LOGIT_SHIFT, (
                    f"KV reuse changed logits: {uid=} {step=} {shift=}"
                )
            worst_mean = max(worst_mean, shift)
            worst_max = max(worst_max, (x - y).abs().max().item())
            worst_cosine = min(worst_cosine, (x @ y / (x.norm() * y.norm())).item())
    return worst_mean, worst_max, worst_cosine


def check_idle(scheduler):
    """Every live request owns one table row and the same index in the recurrent pool."""
    assert scheduler.idle, "Outstanding work after generation"
    assert sorted(scheduler.free_rows) == list(range(scheduler.config.max_running_req)), (
        "Lost or duplicate request rows"
    )
    scheduler.cache_manager.check_integrity()


def check_batch_invariance(llm, prompts, settings, batch):
    """A request's neighbours must not change its greedy output or any logit."""
    outputs, logits = [], {}
    for uid, (prompt, params) in enumerate(zip(prompts, settings, strict=True)):
        (output,), rows, _ = generate_recording_logits(llm, [prompt], [params])
        outputs.append(output)
        # Each standalone call assigns request ID zero. Restore its batch ID.
        logits.update({(uid, step): row for (_, step), row in rows.items()})
        check_idle(llm.scheduler)
    assert_same_distribution((outputs, logits, None), batch, exact=True)
    assert outputs == batch[0], "Batching changed greedy generation"


def check_cancellation(scheduler, prompt, settings):
    """Interrupt the first chunk and a live decode, then reuse the same request ID."""
    for during_decode in (False, True):
        scheduler.submit(0, prompt, settings)
        outputs = scheduler.step()
        if during_decode:
            while not outputs and not scheduler.idle:
                outputs = scheduler.step()
            assert outputs and outputs[0].finish_reason is None and not outputs[0].error
            scheduler.step()  # Submit a decode even with serial scheduling.
        scheduler.abort(0)
        assert scheduler.step() == [], "A cancelled request replied"
        check_idle(scheduler)


def main():
    """Generate for four prompts three times, compare the cold and cached runs, print a report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--page-size", type=int, choices=[1, 16, 32, 64], help="Default: 1, or 64 with TRT-LLM"
    )
    parser.add_argument("--serial", action="store_true", help="Disable CPU/GPU overlap")
    parser.add_argument("--attn", default="auto", help="Use sdpa,fi to test paged Qwen3.8 decode")
    parser.add_argument("--cache", choices=["naive", "radix"], help="Default: model policy")
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-prefill-length", type=int, default=128)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "xhigh"])
    parser.add_argument("--no-graph", action="store_true", help="Execute decode eagerly")
    parser.add_argument("--report", type=Path, help="Save a machine-readable reference report")
    parser.add_argument("--compare", type=Path, help="Compare input/output IDs with a saved report")
    args = parser.parse_args()
    if args.reasoning_effort and not args.enable_thinking:
        parser.error("--reasoning-effort requires --enable-thinking")
    template = {"enable_thinking": args.enable_thinking}
    if args.reasoning_effort:
        template["reasoning_effort"] = args.reasoning_effort

    import torch
    from nanosgl.config import Config
    from nanosgl.core import SamplingParams
    from nanosgl.llm import LLM

    # Keep a small KV pool so this check does not reserve most of a large GPU: 16384
    # tokens, whatever the page size. TRT-LLM kernels need pages of 16, 32, or 64.
    # A 128-token prefill budget forces the long prompt into multiple chunks.
    backend = args.attn
    if backend == "auto":
        backend = "sdpa" if Config(args.model).model_config.is_qwen3_5 else "fi"
    page_size = args.page_size or (64 if "trtllm" in backend else 1)
    llm = LLM(
        args.model,
        attention_backend=backend,
        overlap=not args.serial,
        page_size=page_size,
        num_page_override=16384 // page_size,
        max_running_req=4,
        max_seq_len_override=args.max_seq_len,
        max_extend_tokens=args.max_prefill_length,
        cuda_graph_bs=[] if args.no_graph or backend == "sdpa" else [1, 4],
        cache_type=args.cache,
    )
    try:
        prompts = [
            llm.tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                **template,
            )
            for text in [
                "Reply with the single word HELLO.",
                "Explain KV caching in one sentence.",
                "Explain KV caching in one sentence.",  # Duplicate: both miss, one is freed.
                "Explain KV caching in one sentence. " + "Be precise. " * 100,
            ]
        ]
        # Requests end at different steps, so decode batches hold 4, then 3 (padded to
        # the captured size 4), then 1 request. The duplicates keep one budget.
        settings = [
            SamplingParams(temperature=0, max_tokens=budget, ignore_eos=True)
            for budget in (8, 16, 16, 24)
        ]
        cache = llm.scheduler.config.cache_type
        if cache == "naive":
            check_cancellation(llm.scheduler, prompts[-1], settings[-1])
        runs = []
        for _ in range(3):
            runs.append(generate_recording_logits(llm, prompts, settings))
            check_idle(llm.scheduler)
        outputs = [run[0] for run in runs]
        prefill_work = [run[2] for run in runs]
        all_tokens = sum(map(len, prompts))
        if cache == "radix":
            assert prefill_work[1] < all_tokens, "Expected a nonempty cache hit"
        else:
            assert prefill_work == [all_tokens] * 3, "A cold request skipped input tokens"
            assert outputs[0] == outputs[1], "Reused request slots changed cold generation"
        hybrid = llm.scheduler.config.model_config.is_qwen3_5
        worst_mean, worst_max, worst_cosine = assert_same_distribution(
            runs[0], runs[1], exact=hybrid
        )
        if hybrid:
            assert_same_distribution(runs[1], runs[2], exact=True)
            if backend == "sdpa":
                check_batch_invariance(llm, prompts, settings, runs[0])
        # The second and third runs recompute the same suffix from the same KV.
        assert outputs[1] == outputs[2], "Identical repeated runs diverged"
        assert all(result["token_ids"] for result in outputs[0])
        assert outputs[0][1] == outputs[0][2], "Duplicate prompts in one batch diverged"
        root = Path(__file__).resolve().parents[1]
        source = hashlib.sha256()
        for path in sorted((root / "python/nanosgl").rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                source.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
        # Transformers 5 can omit _commit_hash for local Hub snapshots.
        snapshot = Path(llm.scheduler.config.model_path)
        revision = getattr(llm.scheduler.config.hf_config, "_commit_hash", None)
        if snapshot.parent.name == "snapshots":
            revision = snapshot.name
        report = {
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip(),
            "git_dirty": bool(
                subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
            ),
            "source_sha256": source.hexdigest(),
            "model": args.model,
            "model_commit": revision,
            "gpu": torch.cuda.get_device_name(),
            "compute_capability": torch.cuda.get_device_capability(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "packages": {
                name: importlib.metadata.version(name)
                for name in [
                    "transformers",
                    "flashinfer-python",
                    "fla-core",
                    "triton",
                    "apache-tvm-ffi",
                ]
            },
            "cache_type": cache,
            "prefill_tokens": prefill_work,
            "template_options": template,
            "max_seq_len": llm.scheduler.engine.max_seq_len,
            "max_extend_tokens": args.max_prefill_length,
            "page_size": llm.scheduler.config.page_size,
            "attention_backend": llm.scheduler.config.attention_backend,
            "cuda_graph_bs": llm.scheduler.config.cuda_graph_bs,
            "serial": args.serial,
            "cold_vs_cached_mean_logit_shift": worst_mean,
            "cold_vs_cached_max_logit_shift": worst_max,
            "cold_vs_cached_min_cosine": worst_cosine,
            "input_token_ids": prompts,
            "outputs": outputs[0],
        }
        if args.compare:
            reference = json.loads(args.compare.read_text())
            assert report["model_commit"] == reference["model_commit"], (
                "Checkpoint revisions differ"
            )
            assert prompts == reference["input_token_ids"], "Input token IDs differ"
            assert outputs[0] == reference["outputs"], "Generated token IDs/text differ"
        if args.report:
            args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        print(
            f"PASS for {cache} cache with prefill counts {prefill_work}. "
            f"Worst mean logit shift {worst_mean:.3f}, largest shift {worst_max:.3f}, "
            f"cosine {worst_cosine:.5f}. All request rows accounted for."
        )
    finally:
        llm.shutdown()


if __name__ == "__main__":
    main()
