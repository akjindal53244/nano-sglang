"""Test the repeated decoder on CPU. tests/parity.py covers the official checkpoint."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from nanosgl.core import SamplingParams
from nanosgl.llm import LLM


def test_reject_scheduler_options_before_loading_weights(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "inkling2_loop"}')
    with pytest.raises(ValueError, match="scheduler options"):
        LLM(str(tmp_path), cuda_graph_bs=[1])


@pytest.fixture(scope="module")
def tiny_inkling(tmp_path_factory):
    pytest.importorskip("transformers.models.inkling2_loop")
    from nanosgl.inkling import Inkling
    from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

    # Shrink each six-layer block to a sliding layer and a full layer. As in
    # Mini, the two middle blocks are visited three times with different caches.
    config = Inkling2LoopConfig(
        text_config={
            "hidden_size": 32,
            "vocab_size": 72,
            "unpadded_vocab_size": 67,
            "eos_token_id": 66,
            "num_hidden_layers": 8,
            "layer_types": ["hybrid_sliding", "hybrid"] * 4,
            "n_layers_per_attn_res_block": 2,
            "loop_layer_index_start": 2,
            "loop_layer_index_end": 6,
            "loop_num_passes": 3,
            "loop_gate_rank": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2,
            "swa_head_dim": 8,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 16,
            "d_rel": 4,
            "rel_extent": 8,
            "sliding_window_size": 5,
        },
        vision_config={
            "model_type": "inkling2_vision",
            "text_hidden_size": 32,
            "num_hidden_layers": 1,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "patch_size": 4,
            "posemb_grid_size": 4,
            "projection_hidden_dim": 64,
        },
        image_token_id=65,
        eos_token_id=66,
    )
    path = tmp_path_factory.mktemp("inkling")
    # Loading with dtype preserves the small projections that must stay FP32.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        Inkling2LoopForConditionalGeneration(config).save_pretrained(path)
    reference = Inkling2LoopForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16)
    return reference, Inkling(deepcopy(reference), SimpleNamespace(tokenizer=None))


@torch.inference_mode()
def test_expert_projection_and_softcaps(tiny_inkling):
    _, inkling = tiny_inkling
    layer = inkling.model.language_model.layers[0].mlp
    # One token lets us spell out the computation that the batched kernel fuses.
    token = torch.linspace(-100, 100, 32, dtype=torch.bfloat16)
    selected, weights = layer.route_tokens(token[None])
    expected = torch.zeros(32)
    for expert, weight in zip(selected[0], weights[0]):
        gate, up = (layer.experts.gate_up_proj[expert] @ token).float().chunk(2)
        activation = 4 * torch.tanh(gate / 4) * gate.sigmoid() * (25 * torch.tanh(up / 25))
        expected += weight * (layer.experts.down_proj[expert] @ activation.bfloat16()).float()
    torch.testing.assert_close(layer(token[None, None])[0, 0], expected.bfloat16())


@pytest.mark.parametrize("with_image", [False, True])
@torch.inference_mode()
def test_loop_prefill_and_cached_decode(tiny_inkling, with_image):
    reference, inkling = tiny_inkling
    prompt = [1, 2, 3, 4, 5, 6, 7]
    images = {}
    if with_image:
        prompt[1:5] = [65] * 4
        images = {
            "pixel_values": torch.linspace(-1, 1, 4 * 8 * 8 * 3).view(4, 8, 8, 3),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
        }
    cache = inkling.new_cache()
    assert len({id(layer) for layer in cache.layers}) == 16
    reference_cache = None
    for tokens in (prompt, [4], [5], [6]):
        ids = torch.tensor([tokens])
        expected = reference(ids, cache=reference_cache, use_cache=True, logits_to_keep=1, **images)
        reference_cache = expected.cache
        actual = inkling.forward(ids, cache, **images)
        assert actual.shape == (1, 67)
        torch.testing.assert_close(actual, expected.logits[:, 0], rtol=0, atol=0)
        images = {}
    assert all(layer.get_seq_length() == 10 for layer in cache.layers)


def test_fresh_request_discards_all_previous_passes(tiny_inkling):
    reference, inkling = tiny_inkling
    params = SamplingParams(max_tokens=4)
    prompt = [1, 2, 3]
    expected = reference.generate(torch.tensor([prompt]), do_sample=False, max_new_tokens=4)
    ids = expected[0, len(prompt) :].tolist()
    if ids[-1] == reference.config.eos_token_id:
        ids.pop()
    assert inkling.generate(prompt, params) == ids
    inkling.generate([7, 6, 5, 4], params)
    assert inkling.generate(prompt, params) == ids
    with pytest.raises(ValueError, match="token IDs"):
        inkling.generate([67], params)  # The padded embedding rows aren't vocabulary.
    with pytest.raises(ValueError, match="images only"):
        inkling.encode([{"role": "user", "content": [{"type": "video"}]}])


@pytest.mark.parametrize("top_k,top_p", [(0, 1.0), (3, 0.6), (20, 0.95)])
def test_seeded_sampling_matches_stock_transformers(tiny_inkling, top_k, top_p):
    reference, inkling = tiny_inkling
    prompt = [1, 2, 3]
    params = SamplingParams(max_tokens=5, temperature=1, top_k=top_k, top_p=top_p, ignore_eos=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        output = reference.generate(
            torch.tensor([prompt]),
            do_sample=True,
            top_k=top_k,
            top_p=top_p,
            max_new_tokens=5,
            eos_token_id=None,
        )
        torch.manual_seed(42)
        assert inkling.generate(prompt, params) == output[0, len(prompt) :].tolist()


@pytest.mark.parametrize("seed", [None, 123])
@torch.inference_mode()
def test_inkling_trace_covers_each_vocabulary_row_once(tiny_inkling, tmp_path, seed, monkeypatch):
    """Tiny CPU run through the same observers used on the real checkpoint."""
    from unittest.mock import Mock

    from transformers import BatchEncoding

    from tests.replay.inputs import INKLING_MODEL, prepare_generation_request
    from tests.replay.runner import generate_with_nanosgl, generate_with_transformers
    from tests.replay.scores import compare_full_distributions

    reference, inkling = tiny_inkling
    request = prepare_generation_request("france", 5, seed, model=INKLING_MODEL)
    prompt = BatchEncoding({"input_ids": torch.tensor([[1, 2, 3, 4]])})
    processor = Mock()
    processor.apply_chat_template.return_value = prompt
    processor.tokenizer.decode.return_value = ""
    monkeypatch.setattr(inkling, "tokenizer", processor.tokenizer)
    with (tmp_path / "transformers.f32").open("wb") as raw:
        (expected,) = generate_with_transformers(reference, processor, [request], [raw])
    with (tmp_path / "nanosgl.f32").open("wb") as raw:
        (actual,) = generate_with_nanosgl(
            SimpleNamespace(inkling=inkling), [request], [prompt], [raw]
        )
    positions = len(expected["generated_ids"]) + (3 if seed is None else 0)
    assert len(expected["logprobs"]) == positions
    for name in ("prompt_ids", "generated_ids", "logprobs", "top5", "stop_reason"):
        assert actual[name] == expected[name]
    comparison = compare_full_distributions(
        tmp_path / "transformers.f32", tmp_path / "nanosgl.f32", positions, raw=True
    )
    assert comparison["exact_logits"] == positions * 67
    assert comparison["full_kl"] == [0] * positions


@torch.inference_mode()
def test_text_prefill_chunks_feed_the_same_pass_caches(tiny_inkling, monkeypatch):
    reference, inkling = tiny_inkling
    # The second chunk crosses the five-token sliding window. A one-token
    # tail ends prefill and must produce the first generated token.
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    expected = reference.generate(tokens, max_new_tokens=3, do_sample=False, prefill_chunk_size=3)
    monkeypatch.setattr(inkling, "max_extend_tokens", 3)
    reply = inkling.generate(tokens[0].tolist(), SamplingParams(max_tokens=3))
    ids = expected[0, tokens.size(1) :].tolist()
    if ids[-1] == reference.config.eos_token_id:
        ids.pop()
    assert reply == ids
