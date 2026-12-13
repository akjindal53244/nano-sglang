"""The hybrid multimodal decoder, including a CPU comparison to the conditional model."""

import inspect
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from nanosgl.attention import create_attention_backends
from nanosgl.config import Config, ModelConfig
from nanosgl.core import Batch, Request, SamplingParams
from nanosgl.distributed import DistributedInfo
from nanosgl.gdn import RecurrentStatePool
from nanosgl.kvcache import KVCacheManager, PagedKVCache
from nanosgl.media import PromptEncoder
from nanosgl.model import (
    DecoderForCausalLM,
    GemmaRMSNorm,
    RotaryAttention,
    RotaryEmbedding,
    add_and_normalize,
    load_weights,
)
from nanosgl.scheduler import Scheduler
from nanosgl.utils import use_default_dtype
from PIL import Image
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from transformers import Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5 import modeling_qwen3_5
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
)

ONE = DistributedInfo(0, 1)


@pytest.fixture(scope="module")
def checkpoint(tiny_qwen_path):
    return Config(str(tiny_qwen_path))


@pytest.fixture(autouse=True)
def single_rank(monkeypatch):
    """Select an unsharded model unless a test explicitly chooses a TP rank."""
    monkeypatch.setattr("nanosgl.distributed._TP_INFO", ONE)


@torch.no_grad()
def test_gemma_residual_rounds_before_normalization():
    """An offset smaller than a BF16 ULP near one still affects normalized features."""
    ours = GemmaRMSNorm(256, 1e-6).bfloat16()
    hf = Qwen3_5RMSNorm(256).bfloat16()
    ours.weight.fill_(0.001)
    hf.weight.copy_(ours.weight)
    x = torch.linspace(-1, 1, 256, dtype=torch.bfloat16).unsqueeze(0)
    y, residual = add_and_normalize(ours, x, torch.full_like(x, 0.1))
    expected = x + torch.full_like(x, 0.1)
    assert torch.equal(residual, expected)
    assert torch.equal(y, hf(expected))
    hf.weight.zero_()
    assert not torch.equal(y, hf(expected))


def test_partial_rope_matches_text_mrope_at_high_positions(checkpoint):
    """Identical positions for all three axes give one pair of 1D cos/sin tables."""
    config = replace(checkpoint.model_config, head_dim=256, max_position=262144)
    text = checkpoint.hf_config.text_config
    text = type(text).from_dict(text.to_dict())
    text.head_dim = 256
    text.rope_parameters["mrope_section"] = [11, 11, 10]
    positions = torch.tensor([0, 1, 4095, 131073, 262143])
    cos, sin = Qwen3_5TextRotaryEmbedding(text)(torch.empty(1), positions[None, :])
    expected = torch.cat([cos[0, :, :32], sin[0, :, :32]], -1)
    table = RotaryEmbedding(config).cos_sin_cache
    assert table.shape == (262144, 64)
    torch.testing.assert_close(table[positions], expected)


def test_stage_local_indices_and_hf_key_mapping(checkpoint):
    """A stage can own no full layers. Only stages with full attention need a table."""
    config = checkpoint.model_config
    weights = load_file(checkpoint.model_path + "/model.safetensors")
    for rank in range(2):
        pp = DistributedInfo(rank, 2)
        with use_default_dtype(torch.bfloat16):
            model = DecoderForCausalLM(config, pp, max_seq_len=37)
        load_weights(model, checkpoint.model_path, config, pp)
        stage = model
        assert (stage.num_linear_layers, stage.num_full_layers) == (2 - rank, rank)
        assert [block.layer_id for block in stage.layers] == [2 * rank, 2 * rank + 1]
        assert stage.layers[0].linear_attn.cache_id == 0
        prefix = f"model.language_model.layers.{2 * rank}.linear_attn."
        linear = stage.layers[0].linear_attn
        assert linear.A_log.dtype == torch.float32
        assert torch.equal(linear.A_log, weights[prefix + "A_log"].float())
        assert linear.norm.weight.dtype == torch.bfloat16
        assert torch.equal(linear.norm.weight, weights[prefix + "norm.weight"])
        if rank == 0:
            for name, param in stage.visual.named_parameters():
                assert torch.equal(param, weights["model.visual." + name])
            assert model.rope is None
            assert stage.layers[1].linear_attn.cache_id == 1
        else:
            assert stage.visual is None
            assert model.rope.cos_sin_cache.shape == (37, 16)
            assert stage.layers[1].self_attn.cache_id == 0
            assert torch.equal(model.lm_head.weight, weights["lm_head.weight"])


@pytest.mark.parametrize("size", [2, 4])
def test_query_gate_pairs_survive_tp(checkpoint, monkeypatch, size):
    """Each rank owns whole [query, gate] pairs, even when KV heads are replicated."""
    config = replace(checkpoint.model_config, reference=False)
    q = torch.arange(8 * 2 * 64).view(-1, 1).expand(-1, config.hidden_size)
    k = -torch.arange(2 * 64).view(-1, 1).expand(-1, config.hidden_size)
    for rank in range(size):
        monkeypatch.setattr("nanosgl.distributed._TP_INFO", DistributedInfo(rank, size))
        attention = RotaryAttention(config, 0)
        for layer, value, expected in (
            (attention.q_proj, q, q.chunk(size)[rank]),
            (attention.k_proj, k, k.chunk(2)[2 * rank // size]),
            (attention.v_proj, -k, (-k).chunk(2)[2 * rank // size]),
        ):
            layer.weight.weight_loader(layer.weight, value)
            assert torch.equal(layer.weight, expected)
        assert attention.o_proj.weight.shape == (config.hidden_size, 8 * 64 // size)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_tensor_parallel_query_norm_matches_whole_decode(checkpoint, monkeypatch):
    """One large coordinate makes the order of the sum of squares visible in BF16."""
    config = replace(
        checkpoint.model_config, reference=True, num_qo_heads=24, num_kv_heads=4, head_dim=256
    )
    monkeypatch.setattr("nanosgl.distributed._TP_INFO", DistributedInfo(0, 2))
    attention = RotaryAttention(config, 0)
    local_norm = attention.q_norm.cuda().bfloat16()
    reference = Qwen3_5RMSNorm(256, eps=config.rms_norm_eps).cuda().bfloat16()
    local_norm.weight.zero_()
    reference.weight.zero_()
    generator = torch.Generator(device="cuda").manual_seed(203)
    query = torch.randn(1, 24, 256, device="cuda", dtype=torch.bfloat16, generator=generator)
    query[..., 0] = 64
    shards = [local_norm(part.contiguous()) for part in query.chunk(2, dim=1)]
    assert torch.equal(torch.cat(shards, dim=1), reference(query))


def test_checkpoint_index_covers_exact_shard_membership(checkpoint, tmp_path):
    """Check both the index and the headers, including tensors skipped during loading."""
    tensors = load_file(checkpoint.model_path + "/model.safetensors")
    tensors["mtp.extra.weight"] = torch.ones(3)
    key = "model.language_model.layers.0.linear_attn.A_log"
    save_file({key: tensors.pop(key)}, tmp_path / "a.safetensors")
    save_file(tensors, tmp_path / "b.safetensors")
    config = checkpoint.model_config
    model = DecoderForCausalLM(config)

    def load():
        """Reread the current index in the test directory."""
        load_weights(model, str(tmp_path), config, ONE)

    with pytest.raises(ValueError, match="checkpoint index"):
        load()
    index = tmp_path / "model.safetensors.index.json"
    mapping = dict.fromkeys(tensors, "b.safetensors")
    mapping[key] = "a.safetensors"
    index.write_text(json.dumps({"weight_map": mapping}))
    load()
    mapping["mtp.extra.weight"] = "a.safetensors"
    index.write_text(json.dumps({"weight_map": mapping}))
    with pytest.raises(ValueError, match="disagrees with index"):
        load()
    index.write_text('{"weight_map":{"x":"a.safetensors","x":"b.safetensors"}}')
    with pytest.raises(ValueError, match="Duplicate key"):
        load()


@pytest.mark.parametrize("outer", [False, True])
def test_tied_embeddings_and_fp32_decay(checkpoint, tmp_path, outer):
    """Smaller checkpoints can omit the LM head and save A_log at full precision."""
    from copy import deepcopy

    hf = deepcopy(checkpoint.hf_config)
    (hf if outer else hf.text_config).tie_word_embeddings = True
    config = ModelConfig.from_hf(hf)
    tensors = load_file(checkpoint.model_path + "/model.safetensors")
    del tensors["lm_head.weight"]
    key = "model.language_model.layers.0.linear_attn.A_log"
    tensors[key] = tensors[key].float() + 0.00013
    save_file(tensors, tmp_path / "model.safetensors")
    with use_default_dtype(torch.bfloat16):
        model = DecoderForCausalLM(config)
    load_weights(model, str(tmp_path), config, ONE)
    assert model.lm_head.weight is model.embed_tokens.weight
    assert torch.equal(model.layers[0].linear_attn.A_log, tensors[key])
    last = DistributedInfo(1, 2)
    stage = DecoderForCausalLM(config, last)
    load_weights(stage, str(tmp_path), config, last)
    assert torch.equal(stage.lm_head.weight, tensors["model.language_model.embed_tokens.weight"])


def test_bad_checkpoint_tensors_are_rejected(checkpoint, tmp_path):
    """Refuse unknown towers, missing layers, wrong shapes and unintended dtype casts."""
    tensors = load_file(checkpoint.model_path + "/model.safetensors")
    config = checkpoint.model_config
    model = DecoderForCausalLM(config)
    vision = next(name for name in tensors if name.startswith("model.visual."))
    saved = tensors.pop(vision)
    save_file(tensors, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="did not fill"):
        load_weights(model, str(tmp_path), config, ONE)
    tensors[vision] = saved
    key = "model.language_model.layers.0.linear_attn.A_log"
    weight = tensors.pop(key)
    for replacement, error, match in [
        ({"other.weight": weight}, KeyError, "Unexpected Qwen"),
        ({key.replace("layers.0", "layers.4"): weight}, ValueError, "outside the decoder"),
        ({}, ValueError, "did not fill"),
        ({key: weight[:-1]}, ValueError, "checkpoint shape"),
        ({key: weight.int()}, ValueError, "BF16"),
    ]:
        save_file({**tensors, **replacement}, tmp_path / "model.safetensors")
        with pytest.raises(error, match=match):
            load_weights(model, str(tmp_path), config, ONE)


def make_cpu_scheduler(checkpoint, model, rows, capacity, dtype=torch.float32):
    """Use real caches and attention on CPU, without CUDA graphs."""
    config = checkpoint.model_config
    scheduler = object.__new__(Scheduler)
    scheduler.device, scheduler.config = torch.device("cpu"), checkpoint
    page_table = torch.zeros((rows, capacity), dtype=torch.int32)
    scheduler.cache_manager = KVCacheManager(capacity, 1, page_table, "naive")
    cache = PagedKVCache(
        config.num_kv_heads,
        model.num_full_layers,
        config.head_dim,
        num_pages=capacity,
        page_size=1,
        dtype=dtype,
        device=scheduler.device,
    )
    scheduler.engine = SimpleNamespace(
        config=checkpoint,
        page_table=page_table,
        graph_runner=SimpleNamespace(pad_batch=lambda b: setattr(b, "padded_requests", b.requests)),
        attention=create_attention_backends("sdpa", config, cache, page_table, 1),
        state_pool=RecurrentStatePool(config, model.num_linear_layers, rows, "cpu", dtype),
    )
    return scheduler


def load_tiny_models(checkpoint, monkeypatch, stream_weights=False):
    """Load the same checkpoint into both decoders for FP32 comparisons on CPU."""
    # Bypass Transformers' optional CUDA dispatch and run its own PyTorch functions.
    for name in ("causal_conv1d_fn", "torch_chunk_gated_delta_rule"):
        monkeypatch.setattr(modeling_qwen3_5, name, inspect.unwrap(getattr(modeling_qwen3_5, name)))
    config = replace(checkpoint, fp32_decoder=stream_weights).model_config
    with use_default_dtype(torch.bfloat16 if stream_weights else torch.float32):
        model = DecoderForCausalLM(config)
    load_weights(model, checkpoint.model_path, config, ONE)
    hf = Qwen3_5ForConditionalGeneration(checkpoint.hf_config).eval()
    hf.load_state_dict(load_file(checkpoint.model_path + "/model.safetensors"))
    return model, hf


@pytest.mark.parametrize("visual", [False, True])
@pytest.mark.parametrize("stream_weights", [False, True])
@torch.inference_mode()
def test_tiny_logits_match_transformers_across_chunks_and_decode(
    checkpoint, monkeypatch, visual, stream_weights
):
    """Replay the same BF16 weights in FP32 against an independent full-sequence HF forward."""
    model, hf = load_tiny_models(checkpoint, monkeypatch, stream_weights)
    if visual and stream_weights:
        # Keep the same FP32 vision RoPE buffer as a model loaded in BF16.
        for weight in hf.model.visual.parameters():
            weight.data = weight.bfloat16()
    media, inputs = None, {}
    prompt_ids = [2, 56, 234, 128, 41, 43, 32, 66, 4]
    cuts = [5, 6]
    if visual:
        red = Image.new("RGB", (96, 64), "red")
        blue = Image.new("RGB", (64, 96), "blue")
        content = [
            {"type": "image", "image": red},
            {"type": "video", "video": [red] * 4},
            {"type": "image", "image": blue},
            {"type": "text", "text": "Describe."},
        ]
        media = PromptEncoder(checkpoint.model_path).encode([{"role": "user", "content": content}])
        prompt_ids = media.input_ids
        inputs = dict(media.inputs)
        kinds = inputs["mm_token_type_ids"]
        inputs["mm_token_type_ids"] = F.pad(kinds, (0, 2))  # Both decode steps are text.
        # Cut inside each modality, including a one-token continuation.
        image = prompt_ids.index(hf.config.image_token_id)
        video = prompt_ids.index(hf.config.video_token_id)
        cuts = [image + 1, image + 2, video + 1, video + 2]
    ids = torch.tensor(prompt_ids + [7, 11])
    expected = hf(ids[None, :], **inputs, use_cache=False).logits[0]

    # Use the real page allocator, cache layout and SDPA across chunks.
    scheduler = make_cpu_scheduler(checkpoint, model, rows=1, capacity=len(ids))
    request = Request(0, prompt_ids, SamplingParams(), table_row=0, media=media)
    calls, logits = [], []
    model.visual.register_forward_hook(lambda *args: calls.append(1))
    for stop in [*cuts, len(prompt_ids), len(ids) - 1, len(ids)]:
        start = request.cached_len
        request.scheduled_len = stop
        batch = Batch([request], "prefill" if start < len(prompt_ids) else "decode")
        scheduler._prepare_batch(batch)
        if batch.is_prefill and start and not stream_weights:
            # Include a one-token tail. Extra projection rows must never enter
            # the K/V cache, convolution history or recurrent matrix.
            batch.prefill_padding = 7
        if batch.is_decode:
            assert request.media is None and not request.visual_features
            batch.input_ids = ids[start:stop]
        # Check every row, including the logits before a chunk boundary.
        batch.last_token_indices = torch.arange(stop - start)
        logits.append(model(batch, scheduler.engine.attention[batch.phase]))
        request.advance_after_forward()
    scheduler.cache_manager.cache_request_prefix(request, finished=True)
    scheduler.cache_manager.check_integrity()
    assert len(calls) == (2 if visual else 0)
    if stream_weights:
        assert model.layers[0].mlp.gate_proj.weight.dtype == torch.bfloat16
    torch.testing.assert_close(torch.cat(logits), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mixed_lengths", [False, True])
@torch.inference_mode()
def test_batched_images_match_separate_transformers_forwards(
    checkpoint, monkeypatch, mixed_lengths
):
    """Split each prompt inside its second image, or left-pad the shorter prompt."""
    checkpoint = replace(
        checkpoint,
        reference=True,
        offline_batching=True,
        max_extend_tokens=256 if mixed_lengths else 128,
    )
    model, hf = load_tiny_models(checkpoint, monkeypatch)
    encoder = PromptEncoder(checkpoint.model_path)
    scheduler = make_cpu_scheduler(checkpoint, model, rows=2, capacity=256)
    scheduler.engine.max_context_len = scheduler.engine.max_visual_tokens = 256
    scheduler.pending, scheduler.free_rows = [], [0, 1]
    # Fresh requests must ignore any previous owner's history.
    scheduler.engine.state_pool.conv_states.fill_(torch.nan)
    scheduler.engine.state_pool.recurrent_states.fill_(torch.nan)
    continuations = torch.tensor([[7, 11], [8, 17]])
    expected = []
    # The wider first image adds four placeholders, so shorten its prefix by four.
    prompts = [
        ("a" * 49, 64, ("red", "blue")),
        ("b" * (25 if mixed_lengths else 45), 128, ("green", "yellow")),
    ]
    for i, (prefix, width, colors) in enumerate(prompts):
        content = [
            {"type": "text", "text": prefix},
            {"type": "image", "image": Image.new("RGB", (width, 64), colors[0])},
            {"type": "image", "image": Image.new("RGB", (64, 96), colors[1])},
        ]
        media = encoder.encode([{"role": "user", "content": content}])
        if not mixed_lengths:
            assert media.input_ids[63:65] == [hf.config.image_token_id] * 2
        ids = torch.tensor([media.input_ids + continuations[i].tolist()])
        inputs = dict(media.inputs)
        inputs["mm_token_type_ids"] = F.pad(inputs["mm_token_type_ids"], (0, 2))
        expected.append(hf(ids, **inputs, use_cache=False).logits[0])
        scheduler.submit(i, media, SamplingParams(max_tokens=3))

    scheduler.plan_offline_batch()
    requests = scheduler.pending.copy()
    assert bool(requests[1].left_padding) == mixed_lengths
    calls, logits = [], []
    model.visual.register_forward_hook(lambda *args: calls.append(1))
    prefill_steps = 1 if mixed_lengths else 2
    for step in range(prefill_steps + 2):
        # Reverse decode order to catch KV or recurrent state addressed by batch index.
        batch = (
            scheduler._build_prefill_batch()
            if step < prefill_steps
            else Batch(requests[::-1], "decode")
        )
        batch.uniform = scheduler.stopped_ids is not None
        assert batch.uniform
        scheduler._prepare_batch(batch)
        if batch.is_prefill:
            batch.last_token_indices = torch.arange(len(batch.input_ids))
        else:
            batch.input_ids = continuations[:, step - prefill_steps].flip(0)
        output = model(batch, scheduler.engine.attention[batch.phase]).unflatten(0, (2, -1))
        logits.append(output if batch.is_prefill else output.flip(0))
        for request in requests:
            request.advance_after_forward()
    assert len(calls) == 1  # All four images were encoded together and reused across chunks.
    for request, actual, target in zip(requests, torch.cat(logits, dim=1), expected, strict=True):
        torch.testing.assert_close(actual[request.left_padding :], target, atol=1e-5, rtol=1e-5)


@torch.inference_mode()
@pytest.mark.parametrize("reference, expected_rows", [(True, [3, 2]), (False, [5])])
def test_only_reference_splits_projections(checkpoint, monkeypatch, reference, expected_rows):
    config = replace(checkpoint.model_config, reference=reference)
    with use_default_dtype(torch.bfloat16):
        model = DecoderForCausalLM(config)
    load_weights(model, checkpoint.model_path, config, ONE)
    prompts = [[3, 4, 5], [6, 7]]
    batch = Batch(
        [Request(i, ids, SamplingParams(), i) for i, ids in enumerate(prompts)], "prefill"
    )
    batch.input_ids = torch.tensor(prompts[0] + prompts[1])
    batch.positions = torch.tensor([0, 1, 2, 0, 1])
    batch.last_token_indices = torch.tensor([2, 4])
    batch.kv_write_slots = torch.arange(5)
    batch.state_pool = RecurrentStatePool(config, 3, 2, "cpu", torch.bfloat16)
    monkeypatch.setattr("nanosgl.attention.FlashInferBackend", Mock())
    attention = create_attention_backends("sdpa,fi", config, Mock(), torch.empty(2, 3), 1)
    backend = attention[batch.phase]
    backend.prepare_metadata(batch)
    rows = []
    gate = model.layers[0].linear_attn.in_proj_a
    gate.register_forward_pre_hook(lambda module, inputs: rows.append(len(inputs[0])))
    model(batch, backend)
    assert rows == expected_rows


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_bf16_reductions_keep_single_request_shapes():
    """Compare ragged prefill and seven-way decode with the same requests run alone.

    A different number of rows can change a projection or the FP32 sum inside
    RMSNorm. Compare every feature, including differences too small to flip argmax.
    """
    from nanosgl.model import apply_per_request

    if not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 required")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(1)
        norm = GemmaRMSNorm(5120, 1e-6).cuda().bfloat16()
        norm.weight.zero_()
        gate = torch.nn.Linear(5120, 48, bias=False, device="cuda", dtype=torch.bfloat16)
        for lengths in ([62, 60, 59, 62], [1] * 7):
            x = torch.randn(sum(lengths), 5120, device="cuda", dtype=torch.bfloat16)
            residual = torch.randn_like(x)
            # Place the same standalone request first and last in the batch.
            n = lengths[0]
            expected, _ = add_and_normalize(norm, x[:n], residual[:n])
            for offset in (0, -n):
                inputs, skip = x.roll(offset, 0), residual.roll(offset, 0)
                sizes = lengths if not offset else lengths[1:] + lengths[:1]
                rows = slice(0, n) if not offset else slice(-n, None)
                normalized, total = add_and_normalize(norm, inputs, skip, sizes)
                assert torch.equal(total, inputs + skip)
                assert torch.equal(normalized[rows], expected)
                assert torch.equal(apply_per_request(gate, normalized, sizes)[rows], gate(expected))


@pytest.mark.parametrize("world_size", [2, 4])
def test_gloo_batched_logits(tiny_qwen_path, tmp_path, world_size):
    """Exercise real collectives on CPU, including a mixed-length batch and a resumed chunk."""
    torch.multiprocessing.spawn(
        _compare_sharded_logits,
        args=(world_size, str(tiny_qwen_path), (tmp_path / "group").as_uri()),
        nprocs=world_size,
    )


@torch.no_grad()
def _compare_sharded_logits(rank, world_size, path, rendezvous):
    from nanosgl.distributed import set_parallel_info

    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size
    )
    tp = DistributedInfo(rank, world_size)
    try:
        for name in ("causal_conv1d_fn", "torch_chunk_gated_delta_rule"):
            setattr(modeling_qwen3_5, name, inspect.unwrap(getattr(modeling_qwen3_5, name)))
        hf = Qwen3_5ForConditionalGeneration(Config(path).hf_config).eval()
        hf.load_state_dict(load_file(path + "/model.safetensors"))
        sequences = [[2, 7, 9, 16], [2, 8, 4, 9, 13, 10, 6]]
        expected = [hf(torch.tensor([ids]), use_cache=False).logits[0] for ids in sequences]

        def run_schedule(shard, dtype, reference):
            set_parallel_info(shard, shard)
            checkpoint = Config(path, reference=reference, tp_info=shard)
            config = checkpoint.model_config
            with use_default_dtype(dtype):
                model = DecoderForCausalLM(config)
            load_weights(model, path, config, ONE)
            scheduler = make_cpu_scheduler(checkpoint, model, rows=2, capacity=16, dtype=dtype)
            outputs = []
            first, second = [
                Request(i, ids[:-1], SamplingParams(), i) for i, ids in enumerate(sequences)
            ]
            # First request finishes prefill while the second still has four tokens to go.
            for phase, requests, ends in [
                ("prefill", [first, second], [3, 2]),
                ("prefill", [second], [3]),
                ("prefill", [second], [6]),
                ("decode", [second, first], [7, 4]),
            ]:
                batch = Batch(requests, phase)
                for request, end in zip(requests, ends, strict=True):
                    request.scheduled_len = end
                scheduler._prepare_batch(batch)
                if batch.is_decode:
                    batch.input_ids = torch.tensor([sequences[r.uid][-1] for r in requests])
                logits = model(batch, scheduler.engine.attention[phase])
                outputs.append(logits)
                for request in requests:
                    request.advance_after_forward()
            return torch.cat(outputs)

        # TP=2 splits the two KV heads. TP=4 gives each KV head to two ranks.
        first, second = expected
        targets = torch.stack([first[2], second[1], second[2], second[5], second[6], first[3]])
        for reference in (False, True):
            logits = run_schedule(tp, torch.float32, reference)
            torch.testing.assert_close(logits, targets, atol=2e-6, rtol=1e-5)

        single = run_schedule(ONE, torch.bfloat16, True)
        sharded = run_schedule(tp, torch.bfloat16, True)
        torch.testing.assert_close(sharded, single, atol=0, rtol=0)
    finally:
        torch.distributed.destroy_process_group()
