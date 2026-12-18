"""A repeatable single-GPU check: python tests/smoke.py [--page-size 16] [--serial].

Exercise repeated prompts, chunked prefill and greedy generation. Qwen3.8-27B
checks cancellation, slot reuse and batch invariance. Pass --model Qwen/Qwen3-30B-A3B
to exercise radix prefix reuse and graph padding. Fixed output budgets keep batch
sizes predictable, so this workload ignores EOS.

Qwen's hybrid decoder recomputes every input, so each cold run must give exactly
the same logits. A radix cache hit recomputes only the uncached suffix and can
change BF16 rounding. Only the radix check allows that shift.
"""

import argparse
import importlib.metadata
import json
import subprocess
from pathlib import Path

# Rounding moves a logit near 30 by a step of 0.125, so whole vectors stay under this
# on average. Reading the wrong KV slots moves them about 0.5; see the guide's
# validation workflow.
MAX_MEAN_LOGIT_SHIFT = 0.25


def generate_and_record_logits(llm, prompts, sampling_params):
    """Return outputs, logits by (uid, step), and the real number of prompt tokens computed."""
    from unittest.mock import patch

    import nanosgl.engine as engine

    logits_by_step = {}
    current_batch = None
    prefill_work = 0
    original_forward, original_sample = engine.Engine.forward_batch, engine.sample

    def forward_batch(self, batch):
        """Remember the batch, so that sample knows which request each logits row belongs to."""
        nonlocal prefill_work, current_batch
        if batch.is_prefill:
            prefill_work += sum(request.num_new_tokens for request in batch.requests)
        current_batch = batch
        return original_forward(self, batch)

    def sample(logits, args):
        """Save the logits [vocab] of each row that samples an output token, then sample."""
        for row, request in enumerate(current_batch.requests):
            if not request.is_intermediate_prefill:
                step = request.scheduled_len - request.prompt_len - 1
                logits_by_step[request.uid, step] = logits[row].float().cpu()
        return original_sample(logits, args)

    with (
        patch.object(engine.Engine, "forward_batch", forward_batch),
        patch.object(engine, "sample", sample),
    ):
        outputs = llm.generate(prompts, sampling_params)
    for output, params in zip(outputs, sampling_params, strict=True):
        assert len(output["token_ids"]) == params.max_tokens, "Clipped generation budget"
    return outputs, logits_by_step, prefill_work


def assert_same_distribution(cold, cached, *, exact=False):
    """Compare each step up to the first differing token; inputs differ after that.

    Returns the worst step's mean |logit shift|, largest |logit shift|, and cosine.
    """
    (cold_outputs, cold_logits, _), (cached_outputs, cached_logits, _) = cold, cached
    worst_mean, worst_max, worst_cosine = 0.0, 0.0, 1.0
    for uid, (cold_reply, cached_reply) in enumerate(
        zip(cold_outputs, cached_outputs, strict=True)
    ):
        cold_ids, cached_ids = cold_reply["token_ids"], cached_reply["token_ids"]
        for step, (cold_token, cached_token) in enumerate(zip(cold_ids, cached_ids, strict=True)):
            cold_scores, cached_scores = cold_logits[uid, step], cached_logits[uid, step]
            difference = (cold_scores - cached_scores).abs()
            shift = difference.mean().item()
            if exact:
                assert cold_scores.equal(cached_scores) and cold_scores.isfinite().all(), (
                    f"Cold logits changed: {uid=} {step=}"
                )
            else:
                assert shift < MAX_MEAN_LOGIT_SHIFT, (
                    f"KV reuse changed logits: {uid=} {step=} {shift=}"
                )
            worst_mean = max(worst_mean, shift)
            worst_max = max(worst_max, difference.max().item())
            worst_cosine = min(
                worst_cosine,
                (cold_scores @ cached_scores / (cold_scores.norm() * cached_scores.norm())).item(),
            )
            if cold_token != cached_token:
                break  # The next prediction would see a different history.
    return worst_mean, worst_max, worst_cosine


def check_idle(scheduler):
    """Every live request owns one table row and the same index in the recurrent pool."""
    assert scheduler.idle, "Outstanding work after generation"
    assert sorted(scheduler.free_rows) == list(range(scheduler.config.max_running_req)), (
        "Lost or duplicate request rows"
    )
    scheduler.cache_manager.check_integrity()


def check_batch_invariance(llm, prompts, sampling_params, batch):
    """A request's neighbours must not change its greedy output or any logit."""
    outputs, logits = [], {}
    for uid, (prompt, params) in enumerate(zip(prompts, sampling_params, strict=True)):
        (output,), rows, _ = generate_and_record_logits(llm, [prompt], [params])
        outputs.append(output)
        # Each standalone call assigns request ID zero. Restore its batch ID.
        logits.update({(uid, step): row for (_, step), row in rows.items()})
        check_idle(llm.scheduler)
    assert_same_distribution((outputs, logits, None), batch, exact=True)
    assert outputs == batch[0], "Batching changed greedy generation"


def check_cancellation(scheduler, prompt, sampling_params):
    """Interrupt the first chunk and a live decode, then reuse the same request ID."""
    for during_decode in (False, True):
        scheduler.submit(0, prompt, sampling_params)
        outputs = scheduler.step()
        if during_decode:
            while not outputs and not scheduler.idle:
                outputs = scheduler.step()
            assert outputs and outputs[0].finish_reason is None and not outputs[0].error
            scheduler.step()  # Submit a decode even with serial scheduling.
        scheduler.abort(0)
        assert scheduler.step() == [], "A cancelled request replied"
        check_idle(scheduler)


def parse_arguments():
    from nanosgl.config import add_thinking_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument(
        "--page-size", type=int, choices=[1, 16, 32, 64], help="Default: 1, or 64 with TRT-LLM"
    )
    parser.add_argument("--serial", action="store_true", help="Disable CPU/GPU overlap")
    parser.add_argument("--attn", default="auto", help="Override the model attention policy")
    parser.add_argument("--reference", action="store_true", help="Check Qwen BF16 batch invariance")
    parser.add_argument("--cache", choices=["naive", "radix"], help="Default: model policy")
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-prefill-length", type=int, default=128)
    add_thinking_args(parser)
    parser.add_argument("--no-graph", action="store_true", help="Execute decode eagerly")
    parser.add_argument("--report", type=Path, help="Save a machine-readable reference report")
    parser.add_argument("--compare", type=Path, help="Compare input/output IDs with a saved report")
    args = parser.parse_args()
    if args.reasoning_effort and args.enable_thinking is False:
        parser.error("--reasoning-effort conflicts with --enable-thinking false")

    return args


def create_engine(args):
    from nanosgl.llm import LLM

    # Keep a small KV pool so this check does not reserve most of a large GPU: 16384
    # tokens, whatever the page size. TRT-LLM kernels need pages of 16, 32, or 64.
    # A 128-token prefill budget forces the long prompt into multiple chunks.
    backend = args.attn
    if backend == "auto" and not args.reference:
        from transformers import AutoConfig

        backend = "sdpa" if AutoConfig.from_pretrained(args.model).model_type == "qwen3_5" else "fi"
    page_size = args.page_size or (64 if "trtllm" in backend else 1)
    return LLM(
        args.model,
        attention_backend=backend,
        reference=args.reference or None,
        overlap=not args.serial,
        page_size=page_size,
        num_page_override=16384 // page_size,
        max_running_req=4,
        max_seq_len_override=args.max_seq_len,
        max_extend_tokens=args.max_prefill_length,
        cuda_graph_bs=[] if args.no_graph or args.reference or backend == "sdpa" else [1, 4],
        cache_type=args.cache,
    )


def prepare_prompts(llm, args):
    """Force duplicate prompts, chunked prefill and several decode batch sizes."""
    from nanosgl.core import SamplingParams

    template = llm.encoder.resolve_chat_options(
        enable_thinking=args.enable_thinking, reasoning_effort=args.reasoning_effort
    )
    # Qwen3.8 sets its thinking defaults above. Keep the MoE run short by default.
    template.setdefault("enable_thinking", bool(args.reasoning_effort))
    prompts = [
        llm.encoder.encode([{"role": "user", "content": text}], **template)
        for text in [
            "Reply with the single word HELLO.",
            "Explain KV caching in one sentence.",
            "Explain KV caching in one sentence.",  # Duplicate: both miss, one is freed.
            "Explain KV caching in one sentence. " + "Be precise. " * 100,
        ]
    ]
    # Requests end at different steps, so decode batches hold 4, then 3 (padded to
    # the captured size 4), then 1 request. The duplicates keep one budget.
    sampling_params = [
        SamplingParams(temperature=0, max_tokens=budget, ignore_eos=True)
        for budget in (8, 16, 16, 24)
    ]
    return prompts, sampling_params, template


def check_generation(llm, prompts, sampling_params):
    """Compare the cold run and two repeats. Check each request in isolation too."""
    cache = llm.scheduler.config.cache_type
    if cache == "naive":
        check_cancellation(llm.scheduler, prompts[-1], sampling_params[-1])
    runs = []
    for _ in range(3):
        runs.append(generate_and_record_logits(llm, prompts, sampling_params))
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
    worst_mean, worst_max, worst_cosine = assert_same_distribution(runs[0], runs[1], exact=hybrid)
    if hybrid:
        assert_same_distribution(runs[1], runs[2], exact=True)
        if llm.scheduler.config.reference:
            check_batch_invariance(llm, prompts, sampling_params, runs[0])
    # The second and third runs recompute the same suffix from the same KV.
    assert outputs[1] == outputs[2], "Identical repeated runs diverged"
    assert all(result["token_ids"] for result in outputs[0])
    assert outputs[0][1] == outputs[0][2], "Duplicate prompts in one batch diverged"
    return {
        "cache_type": cache,
        "prefill_tokens": prefill_work,
        "cold_vs_cached_mean_logit_shift": worst_mean,
        "cold_vs_cached_max_logit_shift": worst_max,
        "cold_vs_cached_min_cosine": worst_cosine,
        "input_token_ids": prompts,
        "outputs": outputs[0],
    }


def describe_environment(llm, args):
    """Attach software and hardware details when saving an experiment."""
    import torch

    root = Path(__file__).resolve().parents[1]
    return {
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "git_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
        ),
        "model": args.model,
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
        "max_seq_len": llm.scheduler.engine.max_context_len,
        "max_extend_tokens": args.max_prefill_length,
        "page_size": llm.scheduler.config.page_size,
        "attention_backend": llm.scheduler.config.attention_backend,
        "reference": llm.scheduler.config.reference,
        "cuda_graph_bs": llm.scheduler.config.cuda_graph_bs,
        "serial": args.serial,
    }


def main():
    args = parse_arguments()
    with create_engine(args) as llm:
        prompts, sampling_params, template = prepare_prompts(llm, args)
        report = check_generation(llm, prompts, sampling_params)
        config = llm.scheduler.config
        snapshot = Path(config.model_path)
        revision = getattr(config.hf_config, "_commit_hash", None)
        report["model_commit"] = snapshot.name if snapshot.parent.name == "snapshots" else revision
        report["template_options"] = template
        if args.report:
            report.update(describe_environment(llm, args))

    if args.compare:
        reference = json.loads(args.compare.read_text())
        assert report["model_commit"] == reference["model_commit"], "Checkpoint revisions differ"
        assert prompts == reference["input_token_ids"], "Input token IDs differ"
        assert report["outputs"] == reference["outputs"], "Generated token IDs/text differ"
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(
        f"PASS for {report['cache_type']} cache with prefill counts {report['prefill_tokens']}. "
        f"Worst mean logit shift {report['cold_vs_cached_mean_logit_shift']:.3f}, "
        f"largest shift {report['cold_vs_cached_max_logit_shift']:.3f}, "
        f"cosine {report['cold_vs_cached_min_cosine']:.5f}. All request rows accounted for."
    )


if __name__ == "__main__":
    main()
