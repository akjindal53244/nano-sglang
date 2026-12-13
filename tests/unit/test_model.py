"""The model on a CPU: RoPE tables against Transformers, TP shards, and checkpoint loading."""

import copy
import math
from types import SimpleNamespace

import pytest
import torch
from nanosgl.config import Config, ModelConfig
from nanosgl.distributed import DistributedInfo, get_stage_layers
from nanosgl.model import (
    DecoderForCausalLM,
    GatedFeedForward,
    ParallelLMHead,
    RotaryAttention,
    RotaryEmbedding,
    RowParallelLinear,
    VocabParallelEmbedding,
    _map_key_to_stage,
    _resolve_packed_parameter,
    compute_rope_frequencies,
    load_padded_shard,
    load_weights,
)
from nanosgl.moe import MoEFeedForward
from transformers import LlamaConfig, MistralConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

HEAD_DIM, BASE, MAX_POSITION = 64, 10000.0, 8192
YARN = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 2048}
LLAMA3 = {
    "rope_type": "llama3",
    "factor": 32.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 8192,
}


@pytest.fixture
def set_tensor_parallel_rank(monkeypatch):
    """Make this process one tensor-parallel rank, as Engine does at startup."""

    def set_rank(rank: int, size: int) -> None:
        """Set the tensor-parallel rank that layers built afterwards will read."""
        monkeypatch.setattr("nanosgl.distributed._TP_INFO", DistributedInfo(rank, size))

    set_rank(0, 1)
    return set_rank


def build_rope_table(rope_scaling, base=BASE):
    """Our cos/sin table [MAX_POSITION, HEAD_DIM] for a rope_scaling setting."""
    config = SimpleNamespace(
        head_dim=HEAD_DIM,
        rotary_dim=HEAD_DIM,
        rope_theta=base,
        max_position=MAX_POSITION,
        rope_parameters=rope_scaling,
        reference=False,
        is_qwen3_5=False,
    )
    return RotaryEmbedding(config).cos_sin_cache


def build_transformers_rope_tables(rope_scaling):
    """Transformers' cos and sin tables for the same setting, each [MAX_POSITION, HEAD_DIM // 2]."""
    config = LlamaConfig(
        hidden_size=HEAD_DIM,
        num_attention_heads=1,
        rope_theta=BASE,
        max_position_embeddings=MAX_POSITION,
        rope_scaling=copy.deepcopy(rope_scaling),
    )
    rotary = LlamaRotaryEmbedding(config)
    cos, sin = rotary(torch.empty(1, 1, HEAD_DIM), torch.arange(MAX_POSITION).unsqueeze(0))
    # HF repeats each frequency across the two halves. Our kernel stores one
    # copy of cos followed by one copy of sin, each with head_dim // 2 columns.
    return cos[0, :, : HEAD_DIM // 2], sin[0, :, : HEAD_DIM // 2]


@pytest.mark.parametrize(
    "rope_scaling",
    [
        None,
        {"rope_type": "default"},
        LLAMA3,
        YARN,
        {**YARN, "attention_factor": 0.7},
        {**YARN, "mscale": 0.5, "mscale_all_dim": 1.5},
        {**YARN, "truncate": False},
        {"rope_type": "yarn", "factor": 1.0},
        {"rope_type": "yarn", "factor": 4.0},
        {**YARN, "beta_slow": 1e-6},
        {"type": "yarn", "factor": 4.0},
    ],
    ids=[
        "none",
        "default",
        "llama3",
        "yarn",
        "explicit-amplitude",
        "mscale-ratio",
        "fractional-range",
        "no-extension",
        "implicit-original-context",
        "wide-correction-range",
        "legacy-type-key",
    ],
)
def test_rope_tables_match_transformers(rope_scaling):
    """Every supported rope_scaling variant gives the cos and sin values Transformers computes."""
    cos, sin = build_rope_table(rope_scaling).chunk(2, dim=-1)
    expected_cos, expected_sin = build_transformers_rope_tables(rope_scaling)
    torch.testing.assert_close(cos, expected_cos, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(sin, expected_sin, atol=1e-4, rtol=1e-5)


def test_llama3_rope_without_a_transition_band_cuts_off_sharply():
    """low == high leaves no transition band, and 0/0 for a wave that fits its limit exactly.

    Like SGLang, slow that wave down with the longer ones.
    """
    config = SimpleNamespace(rotary_dim=HEAD_DIM, rope_theta=BASE, rope_parameters=None)
    plain, _ = compute_rope_frequencies(config)
    waves = 2 * math.pi / plain
    limit = waves[9].item()
    config.rope_parameters = {
        **LLAMA3,
        "low_freq_factor": 4.0,
        "original_max_position_embeddings": 4 * limit,
    }
    scaled, _ = compute_rope_frequencies(config)
    assert torch.equal(scaled, torch.where(waves < limit, plain, plain / LLAMA3["factor"]))


def test_rope_check_rejects_a_small_base_error():
    """The table comparison is sharp enough to fail on a 5% error in the RoPE base."""
    expected_cos, _ = build_transformers_rope_tables(None)
    cos, _ = build_rope_table(None, base=BASE * 1.05).chunk(2, dim=-1)
    assert not torch.allclose(cos, expected_cos, atol=2e-3)


def test_yarn_check_rejects_missing_amplitude():
    """A YaRN table without its amplitude fails the comparison, already at position zero."""
    # Comparing inverse frequencies alone would pass this exact bug.
    unit_table = build_rope_table({**YARN, "attention_factor": 1.0})
    expected_cos, _ = build_transformers_rope_tables(YARN)
    assert expected_cos[0, 0].item() == pytest.approx(1.138629436)
    assert unit_table[0, 0].item() == 1.0
    assert not torch.allclose(unit_table[:, : HEAD_DIM // 2], expected_cos, atol=2e-3)


def test_checkpoints_the_decoder_would_compute_wrongly_are_rejected():
    """A real sliding window or a non-SwiGLU activation is refused: the kernels would ignore it."""
    small = {"hidden_size": 128, "num_attention_heads": 2, "max_position_embeddings": 64}
    with pytest.raises(ValueError, match="Sliding-window"):
        ModelConfig.from_hf(MistralConfig(sliding_window=8, **small))
    ModelConfig.from_hf(MistralConfig(sliding_window=None, **small))
    ModelConfig.from_hf(MistralConfig(sliding_window=64, **small))  # Covers the whole context.
    with pytest.raises(ValueError, match="activation"):  # The feed-forward computes SwiGLU.
        ModelConfig.from_hf(LlamaConfig(hidden_act="gelu", **small))


def test_settings_the_engine_cannot_run_are_rejected():
    """Config refuses a 32-bit dtype and TP with PP, and caps a context override at the model's."""
    with pytest.raises(ValueError, match="dtype"):
        Config("unused", dtype=torch.float32)
    with pytest.raises(ValueError, match="not both"):
        Config("unused", tp_info=DistributedInfo(0, 2), pp_info=DistributedInfo(0, 2))
    # RoPE is indexed by position with no bounds check on the GPU.
    config = Config("unused", max_seq_len_override=4096)
    object.__setattr__(config, "model_config", SimpleNamespace(max_position=1024))
    assert config.max_seq_len == 1024


@torch.no_grad()
def test_vocabulary_gather_restores_batch_order_before_trimming_padding(
    set_tensor_parallel_rank, monkeypatch
):
    """The LM head makes gathered [rank, batch, vocab] logits batch-major, then drops padding."""
    set_tensor_parallel_rank(0, 2)
    head = ParallelLMHead(5, 2)
    # all_gather concatenates [rank, batch, local_vocab], rather than
    # [batch, rank, local_vocab]. Row 1 exposes an incorrect plain reshape.
    gathered = torch.tensor(
        [[10.0, 11.0, 12.0], [20.0, 21.0, 22.0], [13.0, 14.0, 0.0], [23.0, 24.0, 0.0]]
    )
    monkeypatch.setattr(
        torch.distributed, "all_gather_single", lambda output, local: output.copy_(gathered)
    )
    assert head(torch.ones(2, 2)).tolist() == [[10, 11, 12, 13, 14], [20, 21, 22, 23, 24]]


def test_uneven_vocabulary_shards_are_padded_with_zero_rows(set_tensor_parallel_rank):
    """Five rows over two ranks: three each, the spare one zero. A wrong vocabulary size fails."""
    weights = torch.arange(10.0).view(5, 2)
    shards = []
    for rank in range(2):
        set_tensor_parallel_rank(rank, 2)
        param = torch.nn.Parameter(torch.full((3, 2), -1.0))
        assert load_padded_shard(param, weights, None, rows=5) == param.numel()
        shards.append(param.data)
    assert torch.equal(torch.cat(shards)[:5], weights)
    assert torch.equal(shards[-1][-1], torch.zeros(2))
    # With a row missing, this rank would load its neighbour's rows and report no error.
    with pytest.raises(ValueError, match="rows 5 != config 6"):
        load_padded_shard(param, weights, None, rows=6)
    # Four shards of two rows cover five tokens. The last shard is entirely padding.
    set_tensor_parallel_rank(3, 4)
    param = torch.nn.Parameter(torch.ones(2, 2))
    assert load_padded_shard(param, weights, None, rows=5) == param.numel()
    assert torch.count_nonzero(param) == 0


def test_packed_loaders_place_each_rank_shard(set_tensor_parallel_rank):
    """The fused QKV and gate_up loaders put a rank's slice at its offset in the packed weight."""
    config = make_tiny_config(num_qo_heads=8, num_kv_heads=4, intermediate_size=4)
    k_proj = torch.arange(32.0).view(8, 4)  # Four KV heads of two rows each.
    gate, up = torch.arange(16.0).view(4, 4), -torch.arange(16.0).view(4, 4)
    for rank in range(8):
        set_tensor_parallel_rank(rank, 8)
        attention = RotaryAttention(config, 0)
        weight = attention.qkv_proj.weight  # [Q 2 | K 2 | V 2] rows: one head each.
        weight.weight_loader(weight, k_proj, "k")
        head = rank // 2  # Eight ranks share four KV heads: adjacent ranks replicate one.
        assert torch.equal(weight.data[2:4], k_proj[2 * head : 2 * head + 2])
    set_tensor_parallel_rank(1, 2)
    mlp = GatedFeedForward(config)
    weight = mlp.gate_up_proj.weight  # [local gate 2 | local up 2] rows on rank 1.
    weight.weight_loader(weight, gate, 0)
    weight.weight_loader(weight, up, 1)
    assert torch.equal(weight.data, torch.cat([gate[2:], up[2:]]))


def test_loader_checks_the_full_shape_before_splitting_or_replicating(set_tensor_parallel_rank):
    """A valid local slice can hide a missing or extra row in the full tensor."""
    set_tensor_parallel_rank(0, 2)
    attention = RotaryAttention(make_tiny_config("Qwen2ForCausalLM"), 0)
    bias = attention.qkv_proj.bias
    # Rank 0 would get the expected two rows in both cases, hiding the wrong total.
    with pytest.raises(ValueError, match="checkpoint shape"):
        bias.weight_loader(bias, torch.zeros(3), "q")  # Missing one of four rows.
    with pytest.raises(ValueError, match="checkpoint shape"):
        bias.weight_loader(bias, torch.zeros(3), "k")  # Extra row after a replicated KV head.
    config = make_tiny_config("Qwen3MoeForCausalLM", moe_intermediate_size=8)
    gate_up = MoEFeedForward(config).experts["gate_up_proj"]
    with pytest.raises(ValueError, match="checkpoint shape"):
        gate_up.weight_loader(gate_up, torch.zeros(7, 4), (1, 0))


@torch.no_grad()
def test_tensor_parallel_shards_sum_to_the_whole_layer(set_tensor_parallel_rank, monkeypatch):
    """Summed over ranks, sharded projections and embeddings equal the unsharded layer."""
    # o_proj and down_proj: each rank holds a slice of the input columns. The embedding:
    # each rank holds a slice of the rows, and exactly one rank owns each token ID.
    monkeypatch.setattr("nanosgl.model.all_reduce", lambda value: value)
    weight, x = torch.randn(3, 8), torch.randn(5, 8)
    table, ids = torch.randn(5, 4), torch.tensor([0, 4, 2, 3, 1])
    projected, embedded = [], []
    for rank in range(2):
        set_tensor_parallel_rank(rank, 2)
        linear, embedding = RowParallelLinear(8, 3), VocabParallelEmbedding(5, 4)
        assert linear.weight.weight_loader(linear.weight, weight) == linear.weight.numel()
        embedding.weight.weight_loader(embedding.weight, table, None)
        projected.append(linear(x.chunk(2, dim=1)[rank]))
        embedded.append(embedding(ids))
    torch.testing.assert_close(sum(projected), x @ weight.T)
    torch.testing.assert_close(sum(embedded), table[ids])


@torch.no_grad()
def test_expert_projections_load_on_each_rank(set_tensor_parallel_rank):
    """Shard gate and up by output row, pack them in order, and shard down by input column."""
    config = make_tiny_config("Qwen3MoeForCausalLM", moe_intermediate_size=6)
    gate, up, down = torch.randn(6, 4), torch.randn(6, 4), torch.randn(4, 6)
    for rank in range(2):
        set_tensor_parallel_rank(rank, 2)
        parameters = dict(MoEFeedForward(config).named_parameters())
        for name, value in (("gate", gate), ("up", up), ("down", down)):
            target, projection = _resolve_packed_parameter(f"mlp.experts.1.{name}_proj.weight")
            parameter = parameters[target.removeprefix("mlp.")]
            parameter.weight_loader(parameter, value, projection)
        expected = torch.cat([gate.chunk(2)[rank], up.chunk(2)[rank]])
        assert torch.equal(parameters["experts.gate_up_proj"][1], expected)
        assert torch.equal(parameters["experts.down_proj"][1], down.chunk(2, dim=1)[rank])


def test_prefill_projects_only_the_last_token_of_each_request():
    """Prefill sends one hidden state per request to the LM head; decode sends them all."""
    decoder = object.__new__(DecoderForCausalLM)
    torch.nn.Module.__init__(decoder)
    decoder.rope, decoder.lm_head = None, lambda hidden: hidden
    decoder.reference = decoder.fp32_decoder = False
    decoder.pp = DistributedInfo(0, 1)
    decoder.visual, decoder.layers = None, []
    decoder.embed_tokens = torch.nn.Identity()
    from nanosgl.model import GemmaRMSNorm

    decoder.norm = GemmaRMSNorm(1, 1e-6)
    decoder.norm.forward = lambda x: x
    prefill = SimpleNamespace(
        is_prefill=True,
        last_token_indices=torch.tensor([2, 4]),
        prefill_padding=0,
        input_ids=torch.arange(5.0).unsqueeze(1),
    )
    assert decoder.forward(prefill, None).flatten().tolist() == [2, 4]  # Two prompts: 3 + 2.
    prefill.is_prefill = False
    assert decoder.forward(prefill, None).shape == (5, 1)  # Decode.


@pytest.mark.parametrize("num_layers,stages", [(28, 2), (28, 3), (7, 3), (4, 4)])
def test_pipeline_stages_cover_every_layer_exactly_once(num_layers, stages):
    """Stages split the layers into contiguous ranges whose sizes differ by at most one."""
    ranges = [get_stage_layers(num_layers, DistributedInfo(s, stages)) for s in range(stages)]
    assert [layer for r in ranges for layer in r] == list(range(num_layers))
    assert max(map(len, ranges)) - min(map(len, ranges)) <= 1


def test_pipeline_stages_load_only_their_own_weights_under_local_names():
    """_map_key_to_stage gives each checkpoint key to the stage that owns it, with layers renumbered."""
    config = make_tiny_config(num_layers=4, tie=True)
    stages = [DistributedInfo(0, 2), DistributedInfo(1, 2)]
    expected = {
        # Tied: the last stage has no embedding, so its head loads this tensor.
        "model.embed_tokens.weight": ["model.embed_tokens.weight", "lm_head.weight"],
        "model.layers.1.mlp.up_proj.weight": ["model.layers.1.mlp.up_proj.weight", None],
        "model.layers.3.mlp.up_proj.weight": [None, "model.layers.1.mlp.up_proj.weight"],
        "model.norm.weight": [None, "model.norm.weight"],
        "lm_head.weight": [None, None],  # A tied head never loads a second copy.
    }
    for key, owners in expected.items():
        assert [_map_key_to_stage(key, config, pp) for pp in stages] == owners
    config.tie_word_embeddings = False
    assert _map_key_to_stage("model.embed_tokens.weight", config, stages[1]) is None
    assert _map_key_to_stage("lm_head.weight", config, stages[1]) == "lm_head.weight"


def make_tiny_config(architecture="LlamaForCausalLM", tie=False, **sizes):
    """A ModelConfig stand-in small enough for a CPU; ``sizes`` override its defaults."""
    defaults = {
        "num_layers": 1, "vocab_size": 8, "hidden_size": 4, "intermediate_size": 8,
        "num_qo_heads": 2, "num_kv_heads": 1, "head_dim": 2, "moe_intermediate_size": 128,
    }  # fmt: skip
    return SimpleNamespace(
        architecture=architecture, rms_norm_eps=1e-6, tie_word_embeddings=tie, num_experts=2,
        reference=False, fp32_decoder=False, is_qwen3_5=False, layer_types=(),
        num_experts_per_tok=1, norm_topk_prob=True,
        **{**defaults, **sizes},
    )  # fmt: skip


def make_llama_checkpoint(tie):
    """Random tensors under Transformers' key names for make_tiny_config; tied means no lm_head."""
    tensors = {
        "model.embed_tokens.weight": torch.randn(8, 4),
        "model.norm.weight": torch.randn(4),
        "model.layers.0.input_layernorm.weight": torch.randn(4),
        "model.layers.0.post_attention_layernorm.weight": torch.randn(4),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(4, 4),
        "model.layers.0.self_attn.k_proj.weight": torch.randn(2, 4),
        "model.layers.0.self_attn.v_proj.weight": torch.randn(2, 4),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(4, 4),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(8, 4),
        "model.layers.0.mlp.up_proj.weight": torch.randn(8, 4),
        "model.layers.0.mlp.down_proj.weight": torch.randn(4, 8),
    }
    if not tie:
        tensors["lm_head.weight"] = torch.randn(8, 4)
    return tensors


@pytest.mark.parametrize("first,second", [("mlp.gate", "mlp.up"), ("self_attn.q", "self_attn.k")])
def test_packed_projections_must_each_fill_their_own_rows(
    set_tensor_parallel_rank, monkeypatch, tmp_path, first, second
):
    """Reject mismatched projection sizes even when their combined size is correct."""
    from safetensors.torch import save_file

    monkeypatch.setattr("nanosgl.model.RotaryEmbedding", lambda config, max_seq_len: None)
    tensors = make_llama_checkpoint(tie=False)
    # An extra row in one projection and a missing row in the next preserve the total
    # element count, but one row is written twice and another never gets a weight.
    for projection, change in [(first, 1), (second, -1)]:
        key = f"model.layers.0.{projection}_proj.weight"
        tensors[key] = torch.zeros(len(tensors[key]) + change, 4)
    save_file(tensors, tmp_path / "model.safetensors")
    config = make_tiny_config()
    with pytest.raises(ValueError, match=r"model.layers.0.*_proj.weight.*checkpoint shape"):
        load_weights(DecoderForCausalLM(config), str(tmp_path), config, DistributedInfo(0, 1))


@pytest.mark.parametrize("tie", [True, False])
def test_weight_loading_fills_every_parameter_or_fails(
    set_tensor_parallel_rank, monkeypatch, tmp_path, tie
):
    """Loading handles tied and multimodal checkpoints, and fails on a missing or repeated slice."""
    from safetensors.torch import save_file

    monkeypatch.setattr("nanosgl.model.RotaryEmbedding", lambda config, max_seq_len: None)
    tensors = make_llama_checkpoint(tie)

    def load():
        """Build the tiny model and load whatever checkpoint tmp_path holds now."""
        config = make_tiny_config(tie=tie)
        model = DecoderForCausalLM(config)
        load_weights(model, str(tmp_path), config, DistributedInfo(0, 1))
        return model

    save_file(tensors, tmp_path / "model.safetensors")
    model = load()
    head = tensors["model.embed_tokens.weight" if tie else "lm_head.weight"]
    assert torch.equal(model.lm_head.weight, head)
    assert (model.lm_head.weight is model.embed_tokens.weight) == tie
    packed = model.layers[0].self_attn.qkv_proj.weight
    assert torch.equal(packed[4:6], tensors["model.layers.0.self_attn.k_proj.weight"])

    # A multimodal checkpoint: the text decoder has a prefix, and vision weights are skipped.
    multimodal = {f"language_model.{name}": tensor for name, tensor in tensors.items()}
    save_file({**multimodal, "vision_tower.patch.weight": torch.randn(2)}, tmp_path / "model.safetensors")  # fmt: skip
    assert torch.equal(load().lm_head.weight, head)

    gate = "model.layers.0.mlp.gate_proj.weight"
    del tensors["model.layers.0.mlp.up_proj.weight"]  # Half of gate_up stays unloaded.
    save_file(tensors, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="did not fill"):
        load()
    # A repeated gate slice in another file must not stand in for the missing up slice.
    save_file({gate: tensors[gate]}, tmp_path / "model-extra.safetensors")
    with pytest.raises(ValueError, match="loaded twice"):
        load()


@pytest.mark.parametrize(
    "architecture",
    [
        "LlamaForCausalLM",
        "Qwen2ForCausalLM",
        "Qwen3ForCausalLM",
        "Qwen3MoeForCausalLM",
        "MistralForCausalLM",
        "Mistral3ForConditionalGeneration",
    ],
)
def test_every_architecture_keeps_its_checkpoint_keys_and_shapes(
    set_tensor_parallel_rank, monkeypatch, architecture
):
    """Each family builds parameters with the names and shapes its checkpoint loader expects."""
    monkeypatch.setattr("nanosgl.model.RotaryEmbedding", lambda config, max_seq_len: None)
    sizes = {"num_layers": 2, "vocab_size": 10, "hidden_size": 128, "intermediate_size": 256}
    with torch.device("meta"):
        model = DecoderForCausalLM(make_tiny_config(architecture, head_dim=64, **sizes))
    expected = {
        "model.embed_tokens.weight": (10, 128),
        "lm_head.weight": (10, 128),
        "model.norm.weight": (128,),
    }
    for i in range(2):
        layer = {
            "self_attn.qkv_proj.weight": (256, 128),
            "self_attn.o_proj.weight": (128, 128),
            "input_layernorm.weight": (128,),
            "post_attention_layernorm.weight": (128,),
        }
        if architecture.startswith("Qwen3"):
            layer["self_attn.q_norm.weight"] = layer["self_attn.k_norm.weight"] = (64,)
        if architecture == "Qwen2ForCausalLM":
            layer["self_attn.qkv_proj.bias"] = (256,)
        if architecture == "Qwen3MoeForCausalLM":
            layer["mlp.gate.weight"] = (2, 128)
            layer["mlp.experts.gate_up_proj"] = (2, 256, 128)
            layer["mlp.experts.down_proj"] = (2, 128, 128)
        else:
            layer["mlp.gate_up_proj.weight"] = (512, 128)
            layer["mlp.down_proj.weight"] = (128, 256)
        expected.update({f"model.layers.{i}.{name}": shape for name, shape in layer.items()})
    assert not model.training
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert {key: tuple(value.shape) for key, value in model.state_dict().items()} == {
        k.removeprefix("model."): v for k, v in expected.items()
    }


@torch.inference_mode()
def test_qwen_gathers_complete_dot_products_before_bf16_rounding(
    set_tensor_parallel_rank, monkeypatch
):
    """In BF16 (1 + 1/256) rounds to 1. Summing two rounded halves loses the entire result."""
    from nanosgl.model import GatheredLinear

    inputs = torch.tensor([[1, 1, 1, 1], [2, 2, 1, 0]], dtype=torch.bfloat16)
    weights = torch.tensor([[1, 1 / 256, -1, 0], [1, 2, 3, 4], [4, 3, 2, 1]], dtype=torch.bfloat16)
    expected = inputs @ weights.T
    partial = sum(x @ w.T for x, w in zip(inputs.chunk(2, 1), weights.chunk(2, 1)))
    assert partial[0, 0] == 0 and expected[0, 0] == 1 / 256
    padded = torch.nn.functional.pad(expected, (0, 1))
    for rank in range(2):
        set_tensor_parallel_rank(rank, 2)
        projection = GatheredLinear(4, 3).bfloat16()
        projection.weight.weight_loader(projection.weight, weights, None)
        collectives = iter((inputs, padded))

        def gather(output, local):
            shards = next(collectives).chunk(2, 1)
            assert torch.equal(local, shards[rank])
            output.copy_(torch.cat(shards))

        monkeypatch.setattr(torch.distributed, "all_gather_single", gather)
        assert torch.equal(projection(inputs.chunk(2, 1)[rank]), expected)
