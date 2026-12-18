"""Check native SGLang rows without loading a GPU model."""

from unittest.mock import Mock

import pytest

from tests.replay.inputs import INKLING_MODEL, prepare_generation_request
from tests.replay.sglang import compare_with_sglang, extract_token_scores


@pytest.mark.parametrize("hash_score, diagnostic", [(-40, -40), (float("-inf"), "-inf")])
def test_query_image_target_without_changing_native_hash_or_text_ids(hash_score, diagnostic):
    tokenizer = Mock()
    tokenizer.convert_tokens_to_ids.side_effect = [[200005, 200010], 200054]
    # 0 between the image delimiters is a clipped hash. The final 0 is text.
    metadata = {
        "prompt_tokens": 4,
        "input_token_logprobs": [
            (None, 200005, None),
            (hash_score, 0, None),
            (-2, 200010, None),
            (-6, 0, None),
        ],
        "input_token_ids_logprobs": [
            None,
            [(-9, 200054, None)],
            [(-8, 200054, None)],
            [(-7, 200054, None)],
        ],
        "output_token_logprobs": [(-1, 200006, None)],
    }
    trace = extract_token_scores(
        {"output_ids": [200006], "meta_info": metadata}, tokenizer, inkling=True
    )
    assert trace["prompt_ids"] == [200005, 0, 200010, 0]
    assert trace["logprobs"] == [-9, -2, -6, -1]
    assert trace["coverage"]["clipped_visual_prompt_positions"] == [1]
    assert trace["coverage"]["clipped_logprobs"] == [diagnostic]
    assert trace["coverage"]["scored"] == 4


def test_score_only_prefill_stops_at_last_supplied_token():
    prediction = [(-0.1, 200006, None)]
    metadata = {
        "prompt_tokens": 2,
        "input_token_logprobs": [(None, 12, None), *prediction],
        "input_top_logprobs": [None, prediction],
        "output_token_logprobs": [],
        "output_top_logprobs": [prediction],
    }
    tokenizer = Mock()
    tokenizer.convert_tokens_to_ids.return_value = [200005, 200010]
    trace = extract_token_scores({"output_ids": [], "meta_info": metadata}, tokenizer, inkling=True)
    assert trace["logprobs"] == [-0.1]
    assert trace["top5"] == [[[200006], [-0.1]]]


@pytest.mark.parametrize("seed", [None, 42])
def test_free_prefix_and_forced_eos_use_separate_histories(seed):
    prompt_rows = 2 if seed is None else 0
    reference = {
        "request": prepare_generation_request("mallard", 8192, seed, model=INKLING_MODEL),
        "prompt_ids": [200005, 200054, 200010],
        "generated_ids": [31, 32, 200006],
        "logprobs": [-9.0] * (prompt_rows + 3),
        "top5": [[[1, 2, 3, 4, 5], [-1, -2, -3, -4, -5]]] * (prompt_rows + 3),
        "answer": "Yellow",
        "stop_reason": "eos",
    }
    sglang = {
        **reference,
        "prompt_ids": [200005, 0, 200010],
        "coverage": {"clipped_visual_prompt_positions": [1], "visual_target_id": 200054},
        "generated_ids": [31, 34, 200006],
        "logprobs": [-9.0] * prompt_rows + [-8.0, -20.0, -10.0],
        "replay": {**reference, "logprobs": [-9.0] * (prompt_rows + 2) + [-8.5]},
    }
    row = compare_with_sglang(reference, sglang)
    assert row["prompt_layout_match"] and not row["prompt_ids_match"]
    assert row["replayed"] and not row["same_ids"]
    assert row["free_prefix"]["positions"] == prompt_rows + 1
    assert row["free_prefix"]["max"] == 1
    assert row["positions"] == prompt_rows + 3
    assert row["max"] == 0.5  # The last forced target was EOS.
    sglang["prompt_ids"][-1] = 57
    assert "positions" not in compare_with_sglang(reference, sglang)
