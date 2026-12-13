"""Exercise the same repeated decoder with tiny CPU weights and the real checkpoint."""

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


@pytest.mark.parametrize(
    "chat_options", [{}, {"reasoning_effort": "none"}], ids=["default", "none"]
)
@torch.inference_mode()
def test_official_checkpoint(monkeypatch, chat_options):
    """Opt-in GPU comparison of every generated logit, up to and including EOS."""
    import gc
    import os

    path = os.getenv("NANOSGL_INKLING_PATH")
    if not path:
        pytest.skip("Set NANOSGL_INKLING_PATH to the official Inkling-2-Mini checkpoint")
    from nanosgl import inkling
    from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration

    from tests.replay.inputs import prepare_input_messages

    examples = ("france", "mallard", "kv-cache", "candy", "financial-report")
    params = SamplingParams(max_tokens=1024)
    processor = AutoProcessor.from_pretrained(path)
    reference = Inkling2LoopForConditionalGeneration.from_pretrained(
        path, dtype=torch.bfloat16, device_map="auto"
    )
    # Run stock generate first. Save raw scores on CPU so only one model
    # needs to fit in GPU memory and the two loads are independent.
    expected = {}
    for name in examples:
        inputs = processor.apply_chat_template(
            prepare_input_messages(name),
            **chat_options,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(reference.device)
        output = reference.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=params.max_tokens,
            return_dict_in_generate=True,
            output_logits=True,
        )
        prompt_length = inputs.input_ids.shape[1]
        reply = output.sequences[0, prompt_length:].tolist()
        print(f"Transformers {name}  {prompt_length} prompt tokens, {len(reply)} generated")
        assert reply[-1] == reference.config.eos_token_id, f"{name} reached the token limit"
        expected[name] = (inputs.input_ids.cpu(), reply, torch.cat(output.logits).cpu())
        del inputs, output
    del reference
    gc.collect()
    torch.cuda.empty_cache()

    # Observe the raw logits at nanosgl's sampler, including the EOS row
    # that the public API strips from its reply.
    sample = inkling.sample

    def record_logits(logits, sampling):
        rows.append(logits.cpu())
        return sample(logits, sampling)

    monkeypatch.setattr(inkling, "sample", record_logits)
    with LLM(path) as llm:
        for name, (prompt, tokens, logits) in expected.items():
            rows = []
            messages = prepare_input_messages(name)
            encoded = llm.inkling.encode(messages, **chat_options)
            assert torch.equal(encoded["input_ids"], prompt)
            (result,) = llm.chat([messages], params, **chat_options)
            actual = torch.cat(rows)
            assert result["token_ids"] == tokens[:-1]
            assert actual.argmax(-1).tolist() == tokens
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, logits, rtol=0, atol=0)
            print(f"nanosgl {name}  {len(rows)} generated, all logits identical through EOS")
