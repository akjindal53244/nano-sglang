"""The hybrid multimodal decoder, including a CPU comparison to the conditional model."""

import inspect
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from make_tiny_checkpoints import make_qwen3_5
from nanosgl.config import Config, ModelConfig
from nanosgl.core import Batch, Request, SamplingParams
from nanosgl.distributed import DistributedInfo
from nanosgl.gdn import RecurrentStatePool
from nanosgl.media import MediaProcessor
from nanosgl.model import (
    ResidualGemmaRMSNorm,
    RotaryAttention,
    RotaryEmbedding,
    create_model,
    load_weights,
)
from nanosgl.scheduler import Scheduler
from nanosgl.utils import torch_dtype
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
def checkpoint(tmp_path_factory):
    """A real HF text and vision checkpoint with small dimensions, generated offline."""
    path = tmp_path_factory.mktemp("tiny-qwen")
    with torch.random.fork_rng(devices=[]):
        make_qwen3_5(path)
    return Config(str(path))


@pytest.fixture(autouse=True)
def single_rank(monkeypatch):
    """Select an unsharded model unless a test explicitly chooses a TP rank."""
    monkeypatch.setattr("nanosgl.distributed._TP_INFO", ONE)


@torch.no_grad()
def test_gemma_residual_rounds_before_normalization():
    """An offset smaller than a BF16 ULP near one still affects normalized features."""
    ours = ResidualGemmaRMSNorm(256, 1e-6).bfloat16()
    hf = Qwen3_5RMSNorm(256).bfloat16()
    ours.weight.fill_(0.001)
    hf.weight.copy_(ours.weight)
    x = torch.linspace(-1, 1, 256, dtype=torch.bfloat16).unsqueeze(0)
    y, residual = ours(x, torch.full_like(x, 0.1))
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
        with torch_dtype(torch.bfloat16):
            model = create_model(config, pp, max_seq_len=37)
        load_weights(model, checkpoint.model_path, config, pp)
        stage = model.model
        assert (stage.num_linear_layers, stage.num_full_layers) == (2 - rank, rank)
        assert [block.layer_id for block in stage.layers] == [2 * rank, 2 * rank + 1]
        assert stage.layers[0].linear_attn.layer_id == 0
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
            assert stage.layers[1].linear_attn.layer_id == 1
        else:
            assert stage.visual is None
            assert model.rope.cos_sin_cache.shape == (37, 16)
            assert stage.layers[1].self_attn.layer_id == 0
            assert torch.equal(model.lm_head.weight, weights["lm_head.weight"])


@pytest.mark.parametrize("size", [2, 4])
def test_query_gate_pairs_survive_tp(checkpoint, monkeypatch, size):
    """Each rank owns whole [query, gate] pairs, even when KV heads are replicated."""
    config = replace(checkpoint.model_config, num_qo_heads=8)
    q = torch.arange(8 * 2 * 64).view(-1, 1).expand(-1, config.hidden_size)
    k = -torch.arange(2 * 64).view(-1, 1).expand(-1, config.hidden_size)
    for rank in range(size):
        monkeypatch.setattr("nanosgl.distributed._TP_INFO", DistributedInfo(rank, size))
        attention = RotaryAttention(config, 0, attention_bias=False, qk_norm=True)
        for layer, value, expected in (
            (attention.q_proj, q, q.chunk(size)[rank]),
            (attention.k_proj, k, k.chunk(2)[2 * rank // size]),
            (attention.v_proj, -k, (-k).chunk(2)[2 * rank // size]),
        ):
            layer.weight.weight_loader(layer.weight, value)
            assert torch.equal(layer.weight, expected)
        assert attention.o_proj.in_features == 8 * 64 // size


def test_checkpoint_index_covers_exact_shard_membership(checkpoint, tmp_path):
    """Check both the index and the headers, including tensors skipped during loading."""
    tensors = load_file(checkpoint.model_path + "/model.safetensors")
    tensors["mtp.extra.weight"] = torch.ones(3)
    key = "model.language_model.layers.0.linear_attn.A_log"
    save_file({key: tensors.pop(key)}, tmp_path / "a.safetensors")
    save_file(tensors, tmp_path / "b.safetensors")
    config = checkpoint.model_config
    model = create_model(config)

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
    with torch_dtype(torch.bfloat16):
        model = create_model(config)
    load_weights(model, str(tmp_path), config, ONE)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert torch.equal(model.model.layers[0].linear_attn.A_log, tensors[key])
    last = DistributedInfo(1, 2)
    stage = create_model(config, last)
    load_weights(stage, str(tmp_path), config, last)
    assert torch.equal(stage.lm_head.weight, tensors["model.language_model.embed_tokens.weight"])


def test_bad_checkpoint_tensors_are_rejected(checkpoint, tmp_path):
    """Refuse unknown towers, missing layers, wrong shapes and unintended dtype casts."""
    tensors = load_file(checkpoint.model_path + "/model.safetensors")
    config = checkpoint.model_config
    model = create_model(config)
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


class CPUAttention:
    """A single request's dense causal attention using ordinary PyTorch operations."""

    def __init__(self):
        """Retain past keys and values across calls for the tiny model's one full layer."""
        self.keys, self.values = [], []

    def forward(self, q, k, v, layer_id, batch):
        """Cache the new segment and attend to all earlier tokens, including past segments."""
        assert layer_id == 0
        self.keys.append(k.view(len(q), 2, 64))
        self.values.append(v.view(len(q), 2, 64))
        keys, values = torch.cat(self.keys), torch.cat(self.values)
        mask = torch.arange(len(keys)) <= batch.positions[:, None]
        return F.scaled_dot_product_attention(
            q.transpose(0, 1),
            keys.transpose(0, 1),
            values.transpose(0, 1),
            attn_mask=mask,
            enable_gqa=True,
        ).transpose(0, 1)


@pytest.mark.parametrize("visual", [False, True])
@pytest.mark.parametrize("stream_weights", [False, True])
@torch.inference_mode()
def test_tiny_logits_match_transformers_across_chunks_and_decode(
    checkpoint, monkeypatch, visual, stream_weights
):
    """Replay the same BF16 weights in FP32 against an independent full-sequence HF forward."""

    # Bypass Transformers' optional CUDA dispatch and run its own PyTorch functions.
    for name in ("causal_conv1d_fn", "torch_chunk_gated_delta_rule"):
        monkeypatch.setattr(modeling_qwen3_5, name, inspect.unwrap(getattr(modeling_qwen3_5, name)))
    config = checkpoint.model_config
    with torch_dtype(torch.bfloat16 if stream_weights else torch.float32):
        model = create_model(config, fp32_decoder=stream_weights)
    load_weights(model, checkpoint.model_path, config, ONE)
    hf = Qwen3_5ForConditionalGeneration(checkpoint.hf_config).eval()
    hf.load_state_dict(load_file(checkpoint.model_path + "/model.safetensors"))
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
        media = MediaProcessor(checkpoint.model_path).prepare(
            [{"role": "user", "content": content}]
        )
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

    # Drive the real scheduler's position and state preparation. Only the
    # GPU page allocator, graph padding and attention backend are stand-ins.
    attention = CPUAttention()
    scheduler = object.__new__(Scheduler)
    scheduler.device, scheduler.config = torch.device("cpu"), checkpoint
    scheduler.cache_manager = Mock()
    scheduler.engine = SimpleNamespace(
        page_table=torch.arange(len(ids))[None, :],
        graph_runner=SimpleNamespace(pad_batch=lambda b: setattr(b, "padded_reqs", b.reqs)),
        attn_backend=Mock(),
        state_pool=RecurrentStatePool(config, 3, 1, "cpu", torch.float32),
    )
    req = Request(0, prompt_ids, SamplingParams(), table_idx=0, media=media)
    calls, logits = [], []
    model.model.visual.register_forward_hook(lambda *args: calls.append(1))
    for stop in [*cuts, len(prompt_ids), len(ids) - 1, len(ids)]:
        start = req.cached_len
        req.scheduled_len = stop
        batch = Batch([req], "prefill" if start < len(prompt_ids) else "decode")
        scheduler._prepare_batch(batch)
        if batch.is_prefill and start and not stream_weights:
            # Include a one-token tail. Extra projection rows must never enter
            # the K/V cache, convolution history or recurrent matrix.
            batch.prefill_padding = 7
        if batch.is_decode:
            assert req.media is None and not req.visual_features
            batch.input_ids = ids[start:stop]
        # Check every row, including the logits before a chunk boundary.
        batch.last_token_indices = torch.arange(stop - start)
        logits.append(model(batch, attention))
        req.advance_after_forward()
    assert len(calls) == (2 if visual else 0)
    if stream_weights:
        assert model.model.layers[0].mlp.gate_proj.weight.dtype == torch.bfloat16
    torch.testing.assert_close(torch.cat(logits), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_bf16_reductions_keep_single_request_shapes():
    """Replay the arithmetic prompt's prefill and the first seven-way decode.

    A different number of rows can change a projection or the FP32 sum inside
    RMSNorm. Compare every feature, including differences too small to flip argmax.
    """
    from nanosgl.model import per_request

    if not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 required")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(1)
        norm = ResidualGemmaRMSNorm(5120, 1e-6).cuda().bfloat16()
        norm.weight.zero_()
        gate = torch.nn.Linear(5120, 48, bias=False, device="cuda", dtype=torch.bfloat16)
        for lengths in ([62, 60, 59, 62], [1] * 7):
            x = torch.randn(sum(lengths), 5120, device="cuda", dtype=torch.bfloat16)
            residual = torch.randn_like(x)
            # Place the same standalone request first and last in the batch.
            n = lengths[0]
            expected, _ = norm(x[:n], residual[:n])
            for offset in (0, -n):
                inputs, skip = x.roll(offset, 0), residual.roll(offset, 0)
                sizes = lengths if not offset else lengths[1:] + lengths[:1]
                rows = slice(0, n) if not offset else slice(-n, None)
                normalized, total = norm(inputs, skip, sizes)
                assert torch.equal(total, inputs + skip)
                assert torch.equal(normalized[rows], expected)
                assert torch.equal(per_request(gate, normalized, sizes)[rows], gate(expected))
