"""One definition of raw token scores and parity metrics for every input.

Only collection needs PyTorch. Comparing saved traces uses the standard library.
"""

import math
import statistics

from .inputs import EXAMPLES, INKLING_MODEL, MODELS

INKLING_VOCAB_SIZE = 200_058  # Excludes the padded embedding rows.

TOP_PREDICTIONS = 5

# The short-prompt dense score limits at a59d2ea. These are a separate diagnostic,
# never a substitute for the exact verdict or for checking free generation.
HISTORICAL_BOUNDS = {
    "median": 0.06,
    "max": 0.75,
    "decode_max": 0.20,
    "flip_max": 0.5,
    "kl_mean": 0.001,
    "kl_max": 0.05,
}


def inside_historical_bounds(row):
    return all(row[key] <= bound for key, bound in HISTORICAL_BOUNDS.items())


SCORE_TILE_ROWS = 64  # Up to 64 token rows × 248,320 vocabulary columns per log-softmax.


def record_token_scores(logits, targets, target_logprobs, top_five, full_scores=None, *, raw=False):
    """Score raw logits before any sampling masks, temperature or top-k filters."""
    import torch

    if len(logits) != len(targets):
        raise ValueError("Expected one log-probability row per target")
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite raw logits in the parity run")
    logprobs = logits.float().log_softmax(-1)
    if full_scores is not None:
        (logits.float() if raw else logprobs).detach().cpu().numpy().tofile(full_scores)
    # For N predictions, gather one column per row from [N, vocab].
    # The index [N, 1] produces [N, 1]. Drop only the last axis, even when N = 1.
    target_logprobs.extend(logprobs.gather(1, targets.long()[:, None])[:, 0].tolist())
    # Top five covers the whole vocabulary. The target may be outside this list.
    values, tokens = logprobs.topk(TOP_PREDICTIONS)
    top_five.extend(zip(tokens.tolist(), values.tolist(), strict=True))


def score_prompt_tokens(
    head, hidden, targets, target_logprobs, top_five, full_scores=None, *, softcap=None
):
    """Project prompt rows in tiles, including a chunk's last row if it predicts more input."""
    for start in range(0, len(targets), SCORE_TILE_ROWS):
        tile = slice(start, start + SCORE_TILE_ROWS)
        # Keep only one tile of [tokens, vocab] scores on the GPU at a time.
        logits = head(hidden[tile])
        if softcap is not None:
            logits = softcap(logits.float())
        record_token_scores(
            logits, targets[tile], target_logprobs, top_five, full_scores, raw=softcap is not None
        )


def full_vocabulary_kl(reference, candidate):
    """Return KL(reference ‖ candidate) for each [position, vocabulary] row."""
    import numpy as np

    # Normalize raw logits or log probabilities in FP64. A constant shift
    # in a row changes neither the normalized distribution nor its KL.
    log_p, log_q = reference.astype(np.float64), candidate.astype(np.float64)
    for values in (log_p, log_q):
        values -= values.max(axis=1, keepdims=True)
        values -= np.log(np.exp(values).sum(axis=1, keepdims=True))
    # Adding q - p to each KL term leaves the sum unchanged. expm1 avoids
    # cancellation when two tiny probabilities nearly agree.
    delta = log_q - log_p
    return (np.exp(log_p) * (np.expm1(delta) - delta)).sum(axis=1)


def compare_full_distributions(reference_path, candidate_path, positions, *, raw=False):
    """Compare the whole vocabulary in bounded CPU tiles, including scores outside the top five."""
    import numpy as np

    # Transformers emits exactly one FP32 row per scored token. An overlapped
    # nanosgl decode may run once past EOS. Ignore only that unused last row.
    row_bytes, remainder = divmod(reference_path.stat().st_size, positions)
    if (
        not row_bytes
        or remainder
        or row_bytes % 4
        or candidate_path.stat().st_size not in (positions * row_bytes, (positions + 1) * row_bytes)
    ):
        raise ValueError("Unexpected full-vocabulary trace length")
    shape = (positions, row_bytes // 4)
    reference = np.memmap(reference_path, np.float32, "r", shape=shape)
    candidate = np.memmap(candidate_path, np.float32, "r", shape=shape)
    divergence = np.zeros(positions)
    identical = exact_logits = 0
    maximum = 0.0
    for start in range(0, positions, SCORE_TILE_ROWS):
        tile = slice(start, start + SCORE_TILE_ROWS)
        left, right = reference[tile], candidate[tile]
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError("Nonfinite full-vocabulary scores")
        equal = left == right
        same = equal.all(axis=1)
        identical += int(same.sum())
        if raw:
            exact_logits += int(equal.sum())
            maximum = max(maximum, float(np.abs(left - right).max()))
        if not same.all():
            divergence[tile] = full_vocabulary_kl(left, right)
    result = {
        "vocab_size": shape[1],
        "exact_vocab_rows": identical,
        "full_kl_mean": float(divergence.mean()),
        "full_kl_max": float(divergence.max()),
    }
    if raw:
        result.update(
            raw_logits=positions * shape[1],
            exact_logits=exact_logits,
            logit_max=maximum,
            full_kl=divergence.tolist(),
        )
    return result


def validate_token_scores(targets, target_logprobs, top_five):
    """Reject missing, invalid or off-by-one predictions before comparing engines."""
    if not targets:
        raise ValueError("Missing targets")
    for target, score, (ids, values) in zip(targets, target_logprobs, top_five, strict=True):
        if not len(ids) == len(set(ids)) == len(values) == TOP_PREDICTIONS:
            raise ValueError("Expected five distinct token IDs and scores")
        if any(not math.isfinite(value) or value > 0 for value in (score, *values)):
            raise ValueError("Logprobs must be finite and nonpositive")
        if values != sorted(values, reverse=True):
            raise ValueError("Top-5 rows must list the likeliest token first")
        if target in ids:
            if score != values[ids.index(target)]:
                raise ValueError("Target score disagrees with top five")
        elif score > values[-1]:
            raise ValueError("Target missing from top five")


def estimate_kl_lower_bound(reference: dict[int, float], candidate: dict[int, float]) -> float:
    """A lower bound on KL(reference || candidate) from two top-five rows, at one position.

    Merging tokens into one outcome can only lower a KL. Keep each token that both rows
    list, and merge the others into two outcomes: the tokens that only the reference
    lists, and everything else. The candidate gives the first outcome some chance x that no row
    records. A token outside its five is no likelier than the fifth, and x is part of
    what the candidate has left outside its five. Those two facts cap x. The KL is smallest when
    the candidate splits its chance between the two outcomes as the reference does, or as near
    to that as the cap allows. The same holds with the roles swapped, for the tokens
    that only the candidate lists. Both results are lower bounds, so return the larger.
    """

    def kl_term(p: float, q: float) -> float:
        """p * log(p / q), with q kept above zero."""
        return p * math.log(p / max(q, 1e-300)) if p > 0 else 0.0

    p, q = (
        {token: math.exp(value) for token, value in row.items()} for row in (reference, candidate)
    )
    shared = p.keys() & q.keys()
    shared_kl = math.fsum(p[token] * (reference[token] - candidate[token]) for token in shared)
    exclusive_count = TOP_PREDICTIONS - len(shared)
    p_only, q_only = (math.fsum(row[token] for token in row.keys() - shared) for row in (p, q))
    # Give the unobserved tail slight extra mass for FP32 softmax rounding.
    # This conservative KL estimate never enters the equality checks.
    p_tail, q_tail = (max(1 - math.fsum(row.values()), 0.0) + 1e-5 for row in (p, q))
    p_rest, q_rest = p_only + p_tail, q_only + q_tail
    # x is the candidate's mass on reference-only tokens. y is the converse.
    x = min(exclusive_count * min(q.values()), q_tail, q_rest * p_only / p_rest)
    y = min(exclusive_count * min(p.values()), p_tail, p_rest * q_only / q_rest)
    return max(
        shared_kl + kl_term(p_only, x) + kl_term(p_tail, q_rest - x),
        shared_kl + kl_term(y, q_only) + kl_term(p_rest - y, q_tail),
        0.0,
    )


def compare_top_predictions(reference_rows, candidate_rows):
    """Compare next-token distributions on the rows with recorded top-five predictions."""
    top_one_matches = exact_top_five = 0
    flip_margins, shared_logprob_errors, kl_bounds = [], [], []
    for reference_row, candidate_row in zip(reference_rows, candidate_rows, strict=True):
        reference_ids, reference_values = reference_row
        candidate_ids, candidate_values = candidate_row
        exact_top_five += candidate_ids == reference_ids and candidate_values == reference_values
        candidate, reference = (
            dict(zip(candidate_ids, candidate_values)),
            dict(zip(reference_ids, reference_values)),
        )
        shared = candidate.keys() & reference.keys()
        shared_logprob_errors.extend(abs(candidate[token] - reference[token]) for token in shared)
        if candidate_ids[0] == reference_ids[0]:
            top_one_matches += 1
        else:
            # Add each engine's log-probability advantage for its preferred token.
            # If the other token falls outside the top five, using the fifth
            # score gives a lower bound on that advantage.
            flip_margins.append(
                candidate[candidate_ids[0]]
                - candidate.get(reference_ids[0], candidate_values[-1])
                + reference[reference_ids[0]]
                - reference.get(candidate_ids[0], reference_values[-1])
            )
        kl_bounds.append(estimate_kl_lower_bound(reference, candidate))
    return {
        "top1": top_one_matches,
        "same_top": top_one_matches / len(kl_bounds),
        "top5_exact": exact_top_five,
        "top5_shared": len(shared_logprob_errors),
        "flip_max": max(flip_margins, default=0.0),
        "top5_mean": statistics.fmean(shared_logprob_errors) if shared_logprob_errors else None,
        "top5_max": max(shared_logprob_errors, default=None),
        "kl_mean": statistics.fmean(kl_bounds),
        "kl_max": max(kl_bounds),
    }


def compare_replies(reference, result, reference_name, result_name):
    """Measure free replies independently of any teacher-forced score replay."""
    request = reference["request"]
    if result["request"] != request:
        raise ValueError("Different generation requests")
    example_name = request["example_name"]
    prompt = reference["prompt_ids"]
    expected = EXAMPLES[example_name]["expected_answer"]
    row = {
        "example_name": example_name,
        "seed": request["seed"],
        "prompt_ids_match": prompt == result["prompt_ids"],
        "prompt_tokens": len(prompt),
        "same_ids": reference["generated_ids"] == result["generated_ids"],
        "same_length": len(reference["generated_ids"]) == len(result["generated_ids"]),
        "same_stop": reference["stop_reason"] == result["stop_reason"],
        "same_answer": reference["answer"] == result["answer"],
        "expected": expected,
        "complete": all(
            run["stop_reason"] == "eos" and run["answer"] for run in (reference, result)
        ),
    }
    for library, run in ((reference_name, reference), (result_name, result)):
        if "version" in run:
            row[f"{library}_version"] = run["version"]
        row[f"{library}_tokens"] = len(run["generated_ids"])
        row[f"{library}_answer"] = run["answer"]
        row[f"{library}_stop"] = run["stop_reason"]
        row[f"{library}_correct"] = run["answer"] == expected if expected is not None else None

    return row


def compare_with_transformers(reference, result):
    row = compare_replies(reference, result, "transformers", "nanosgl")
    prompt = reference["prompt_ids"]
    if not prompt or not row["prompt_ids_match"]:
        return dict(row, scores_match=False, error="Different prompt IDs")
    greedy = row["seed"] is None
    # Greedy includes every prompt prediction. Sampling replays only generated
    # targets, because the same prompt has already been scored in the greedy run.
    prompt_targets = prompt[1:] if greedy else []
    row["replayed"] = not row["same_ids"] and "replay" in result
    trace = result["replay"] if row["replayed"] else result
    if trace["generated_ids"] != reference["generated_ids"]:
        return dict(row, scores_match=False, error="Different generated token IDs")

    inkling = reference["request"]["model"] == INKLING_MODEL
    eos_ids = MODELS[reference["request"]["model"]]["eos_ids"]
    for run in (reference, result):
        tokens = run["generated_ids"]
        if (
            not tokens
            or any(t in eos_ids for t in tokens[:-1])
            or (tokens[-1] in eos_ids) != (run["stop_reason"] == "eos")
        ):
            raise ValueError("Inconsistent end of generation")
        validate_token_scores(prompt_targets + tokens, run["logprobs"], run["top5"])
        # Inkling samples from the full vocabulary. With ties, either maximal
        # ID is valid even when topk and argmax order the tied IDs differently.
        if (
            inkling
            and greedy
            and any(
                run["logprobs"][i] != run["top5"][i][1][0]
                for i in range(len(prompt_targets), len(run["logprobs"]))
            )
        ):
            raise ValueError("Greedy reply contains a non-maximal prediction")
    if row["replayed"]:
        validate_token_scores(
            prompt_targets + trace["generated_ids"], trace["logprobs"], trace["top5"]
        )
    # The final prompt row predicts the first generated token.
    row.update(summarize_scores(reference, trace, prefill=len(prompt_targets) + 1))
    if inkling:
        total = row["positions"] * INKLING_VOCAB_SIZE
        exact, maximum = trace["exact_logits"], trace["logit_max"]
        if (
            trace["raw_logits"] != total
            or not 0 <= exact <= total
            or not math.isfinite(maximum)
            or maximum < 0
            or (maximum == 0) != (exact == total)
        ):
            raise ValueError("Inconsistent full-vocabulary score counts")
        divergences = trace["full_kl"]
        if len(divergences) != row["positions"] or not all(
            math.isfinite(x) and x >= 0 for x in divergences
        ):
            raise ValueError("Incomplete or nonfinite full-vocabulary KL")
        row.update(
            full_kl_mean=statistics.fmean(divergences),
            full_kl_max=max(divergences),
            vocab_size=INKLING_VOCAB_SIZE,
            exact_vocab_rows=trace["exact_vocab_rows"],
            raw_logits=total,
            exact_logits=exact,
            logit_max=maximum,
        )
        row["scores_match"] &= row["raw_logits"] == row["exact_logits"] and row["full_kl_max"] == 0
    elif reference.get("score_run") and reference["score_run"] == trace.get("score_run"):
        row.update(trace.get("full_vocabulary", {}))
    return row


def summarize_scores(reference, result, prefill, count=None, *, distribution_positions=None):
    """Compare target scores on equal tokens and rankings on equal histories."""
    errors = [
        abs(expected - actual)
        for expected, actual in zip(
            reference["logprobs"][:count], result["logprobs"][:count], strict=True
        )
    ]
    if not all(map(math.isfinite, errors)):
        raise ValueError("Nonfinite target log-probability")
    if distribution_positions is None:
        distribution_positions = len(errors)
    reference_rows = reference["top5"][:distribution_positions]
    if not errors or len(reference_rows) != distribution_positions:
        raise ValueError("Incomplete top-five coverage")
    ranks = compare_top_predictions(reference_rows, result["top5"][:distribution_positions])
    return {
        "scores_match": max(errors) == 0 and ranks["top5_exact"] == distribution_positions,
        "positions": len(errors),
        "exact_logprobs": errors.count(0),
        "prefill": min(len(errors), prefill),
        "decode": max(0, len(errors) - prefill),
        "mean": statistics.fmean(errors),
        "median": statistics.median(errors),
        "max": max(errors),
        "prefill_max": max(errors[:prefill]),
        "decode_max": max(errors[prefill:], default=0),
        "first_logprob_mismatch": next((i for i, error in enumerate(errors) if error), None),
        **ranks,
    }


def exact_parity(row, *, require_full_kl=True):
    """A forced replay can diagnose a difference, but cannot repair a changed reply."""
    if require_full_kl or row.keys() & {
        "vocab_size",
        "exact_vocab_rows",
        "full_kl_mean",
        "full_kl_max",
    }:
        if not (
            row.get("vocab_size", 0) > 0
            and row.get("exact_vocab_rows") == row["positions"]
            and row.get("full_kl_mean") == row.get("full_kl_max") == 0
        ):
            return False
    return (
        row["complete"]
        and row["prompt_ids_match"]
        and row["same_ids"]
        and row["same_answer"]
        and row["same_stop"]
        and row.get("scores_match", False)
    )


def write_parity_report(results, output_dir, mode, *, serving=False, require_full_kl=False):
    """Write the same measured values for one example or the whole suite."""
    import json

    request = results[0]["transformers"]["request"]
    model = request["model"]
    effort = request["thinking_config"].get("reasoning_effort", "thinking")
    execution_mode = "serving" if serving else "reference"
    precision = "Expanded NVFP4 and MXFP8 weights in BF16" if model == INKLING_MODEL else "BF16"
    print(f"Comparing {model} · {mode} · {effort} · {execution_mode}")
    rows = [compare_with_transformers(run["transformers"], run["nanosgl"]) for run in results]
    lines = [
        f"# {model} · {mode} · {effort}",
        "",
        f"{precision} · {request['revision']} · Transformers vs nanosgl {execution_mode}",
        "",
        "Scores include EOS. Log-probability errors are absolute differences in nats.",
        "When free replies differ, scores use a separate replay of the Transformers tokens.",
        "Greedy scores cover the whole prompt after the first token and all generated tokens."
        if mode == "greedy"
        else "Scores cover the generated tokens on Transformers histories. Answers come from independent samples.",
        "",
    ]
    table = [
        "| Input | Seed | Exact log-probabilities | Max prefill | Max decode | Exact top 5 | Within historical score bounds | Same generated IDs | Same answer |",
        "|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for row in rows:
        example_name, seed = row["example_name"], row["seed"]
        if "error" in row:
            table.append(f"| {example_name} | {seed} | **Failed** | {row['error']} | | | | | |")
            continue
        table.append(
            f"| {example_name} | {seed if seed is not None else '–'} | {row['exact_logprobs']}/{row['positions']} | "
            f"{row['prefill_max']:.7g} | {row['decode_max']:.7g} | {row['top5_exact']} | "
            f"{inside_historical_bounds(row)} | {row['same_ids']} | {row['same_answer']} |"
        )
    if model == INKLING_MODEL:
        table += [
            "",
            "All vocabulary columns before sampling, including the EOS prediction.",
            "",
            "| Input | Seed | Exact logits | Max logit error | Mean KL | Max KL | Replayed |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for row in rows:
            if "error" not in row:
                seed = row["seed"] if row["seed"] is not None else "–"
                table.append(
                    f"| {row['example_name']} | {seed} | {row['exact_logits']}/{row['raw_logits']} | "
                    f"{row['logit_max']:.7g} | {row['full_kl_mean']:.7g} | {row['full_kl_max']:.7g} | "
                    f"{row['replayed']} |"
                )
    lines.extend(table)
    if model != INKLING_MODEL and any("full_kl_max" in row for row in rows):
        lines += [
            "",
            "## Full vocabulary",
            "",
            "Exact rows require every vocabulary log probability to agree. KL is measured in nats.",
            "",
            "| Input | Seed | Exact vocabulary rows | Mean KL | Max KL |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in rows:
            if "full_kl_max" in row:
                lines.append(
                    f"| {row['example_name']} | {row['seed'] if row['seed'] is not None else '–'} | "
                    f"{row['exact_vocab_rows']}/{row['positions']} | {row['full_kl_mean']:.7g} | {row['full_kl_max']:.7g} |"
                )
    fixed_answers = [row for row in rows if row["expected"] is not None]
    if fixed_answers:
        lines += [
            "",
            "## Exact answers",
            "",
            "The KV explanation is open ended and excluded from accuracy.",
        ]
        for library in ("transformers", "nanosgl"):
            correct = sum(row[f"{library}_correct"] for row in fixed_answers)
            lines.append(f"- {library} answered {correct}/{len(fixed_answers)} correctly.")
    lines += ["", "## Independent replies", ""]
    for row in rows:
        title = row["example_name"]
        if mode == "sampling":
            title += f" · seed {row['seed']}"
        lines += [f"### {title}", ""]
        for library in ("transformers", "nanosgl"):
            tokens = row[f"{library}_tokens"]
            stop = row[f"{library}_stop"]
            answer = row[f"{library}_answer"] or "(no final answer)"
            lines += [f"**{library}** · {tokens} tokens · {stop}", "", answer, ""]
    report = output_dir / f"{mode}.md"
    metrics = output_dir / f"{mode}.json"
    metrics.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    report.write_text("\n".join(lines).strip() + "\n")
    print("\n".join(table))
    print(f"Saved {metrics} and {report}")
    return int(not all(exact_parity(row, require_full_kl=require_full_kl) for row in rows))


def reasoning_token_count(result):
    """Exclude the delimiters and any final answer from the reasoning length."""
    tokens = result["generated_ids"]
    if result["request"]["model"] != INKLING_MODEL:
        # Qwen opens the thinking block in the prompt.
        marker = MODELS[result["request"]["model"]]["end_thinking_id"]
        return tokens.index(marker) if marker in tokens else None

    # Inkling opens each thinking message with <|content_thinking|> and
    # closes it with <|end_message|>. Count only tokens inside these spans.
    count = 0
    thinking = False
    for token in tokens:
        if token == 200008:
            thinking = True
        elif token == 200010:
            thinking = False
        elif thinking:
            count += 1
    return None if thinking else count


def write_reasoning_report(results, output_dir):
    """Count only independently sampled reasoning, never the forced replay."""
    counts = {}
    for run in results:
        for library, result in run.items():
            request = result["request"]
            count = reasoning_token_count(result)
            counts.setdefault((request["example_name"], library), {})[request["seed"]] = count

    seeds = list(next(iter(counts.values())))
    lines = [
        f"# Generated reasoning tokens · temperature 1 · {request['thinking_config']['reasoning_effort']}",
        "",
        "Each column counts tokens inside reasoning blocks, excluding delimiters.",
        "Only independent replies count.",
        "An unclosed block is marked incomplete and excluded from the mean and range.",
        "",
    ]
    table = [
        "| Input | Library | " + " | ".join(map(str, seeds)) + " | Mean | Range |",
        "|---|---|" + "---:|" * (len(seeds) + 2),
    ]
    for (example_name, library), samples in sorted(counts.items()):
        complete = [count for count in samples.values() if count is not None]
        mean = f"{statistics.fmean(complete):.1f}" if complete else "–"
        spread = f"{min(complete)}–{max(complete)}" if complete else "–"
        values = " | ".join(
            "incomplete" if count is None else str(count) for count in samples.values()
        )
        table.append(f"| {example_name} | {library} | {values} | {mean} | {spread} |")
    report = output_dir / "reasoning.md"
    report.write_text("\n".join(lines + table) + "\n")
    print("\n".join(table))
    print(f"Saved {report}")
