"""The model on a CPU: RoPE tables against Transformers, TP shards, and checkpoint loading."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from nanosgl.config import Config, ModelConfig
from nanosgl.distributed import DistributedInfo, get_stage_layers
from nanosgl.model import (
    DecoderForCausalLM,
    ParallelLMHead,
    RotaryAttention,
    RotaryEmbedding,
    RowParallelLinear,
    VocabParallelEmbedding,
    _map_key_to_stage,
    _resolve_packed_parameter,
    load_padded_shard,
    load_weights,
)
from nanosgl.moe import MoEFeedForward
from safetensors.torch import load_file, save_file
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeRotaryEmbedding


@pytest.fixture
def tiny_moe():
    """Transformers' real Qwen3 MoE checkpoint layout with one small decoder layer."""
    return Qwen3MoeConfig(
        architectures=["Qwen3MoeForCausalLM"],
        vocab_size=8,
        hidden_size=4,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=8,
        max_position_embeddings=8192,
        rope_theta=1_000_000,
    )


@pytest.fixture
def set_tensor_parallel_rank(monkeypatch):
    """Make this process one tensor-parallel rank, as Engine does at startup."""

    def set_rank(rank: int, size: int) -> None:
        """Set the tensor-parallel rank that layers built afterwards will read."""
        monkeypatch.setattr("nanosgl.distributed._TP_INFO", DistributedInfo(rank, size))

    set_rank(0, 1)
    return set_rank


def test_moe_rope_table_matches_transformers(tiny_moe):
    """Transformers repeats each frequency twice. Our table stores each cosine and sine once."""
    config = ModelConfig.from_hf(tiny_moe)
    positions = torch.arange(config.max_position).unsqueeze(0)
    cos, sin = Qwen3MoeRotaryEmbedding(tiny_moe)(torch.empty(1), positions)
    pairs = config.head_dim // 2
    expected = torch.cat((cos[0, :, :pairs], sin[0, :, :pairs]), -1)
    torch.testing.assert_close(RotaryEmbedding(config).cos_sin_cache, expected)
    wrong_base = replace(config, rope_theta=config.rope_theta * 1.05)
    assert not torch.allclose(RotaryEmbedding(wrong_base).cos_sin_cache, expected, atol=2e-3)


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


def test_packed_qkv_replicates_kv_heads(set_tensor_parallel_rank, tiny_moe):
    """Eight ranks share four KV heads. Adjacent ranks replicate the same K projection."""
    config = replace(ModelConfig.from_hf(tiny_moe), num_qo_heads=8, num_kv_heads=4)
    key = torch.arange(4 * 64 * 4, dtype=torch.float32).view(4, 64, 4)
    for rank in range(8):
        set_tensor_parallel_rank(rank, 8)
        weight = RotaryAttention(config, 0).qkv_proj.weight  # One head each of Q, K, V.
        weight.weight_loader(weight, key.flatten(0, 1), "k")
        assert torch.equal(weight[64:128], key[rank // 2])


def test_loader_checks_the_full_shape_before_splitting_or_replicating(
    set_tensor_parallel_rank, tiny_moe
):
    """A valid local slice can hide a missing or extra row in the full tensor."""
    set_tensor_parallel_rank(0, 2)
    config = ModelConfig.from_hf(tiny_moe)
    weight = RotaryAttention(config, 0).qkv_proj.weight
    # Rank 0 would get the expected 64 rows in both cases, hiding the wrong total.
    with pytest.raises(ValueError, match="checkpoint shape"):
        weight.weight_loader(weight, torch.zeros(127, 4), "q")  # Missing one of 128 rows.
    with pytest.raises(ValueError, match="checkpoint shape"):
        weight.weight_loader(weight, torch.zeros(65, 4), "k")  # Extra KV row.
    gate_up = MoEFeedForward(config).experts["gate_up_proj"]
    with pytest.raises(ValueError, match="checkpoint shape"):
        gate_up.weight_loader(gate_up, torch.zeros(7, 4), (1, 0))


@torch.no_grad()
def test_tensor_parallel_shards_sum_to_the_whole_layer(set_tensor_parallel_rank, monkeypatch):
    """Summed over ranks, sharded projections and embeddings equal the unsharded layer."""
    # Qwen3 MoE's o_proj splits input columns. Its embedding splits the rows,
    # so exactly one rank owns each token ID.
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
def test_expert_projections_load_on_each_rank(set_tensor_parallel_rank, tiny_moe):
    """Shard gate and up by output row, pack them in order, and shard down by input column."""
    config = replace(ModelConfig.from_hf(tiny_moe), moe_intermediate_size=6)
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


def test_pipeline_stages_load_only_their_own_weights_under_local_names(tiny_moe):
    """_map_key_to_stage gives each checkpoint key to the stage that owns it, with layers renumbered."""
    config = replace(ModelConfig.from_hf(tiny_moe), num_layers=4, tie_word_embeddings=True)
    stages = [DistributedInfo(0, 2), DistributedInfo(1, 2)]
    expected = {
        # Tied: the last stage has no embedding, so its head loads this tensor.
        "model.embed_tokens.weight": ["model.embed_tokens.weight", "lm_head.weight"],
        "model.layers.1.mlp.experts.0.up_proj.weight": [
            "model.layers.1.mlp.experts.0.up_proj.weight",
            None,
        ],
        "model.layers.3.mlp.experts.0.up_proj.weight": [
            None,
            "model.layers.1.mlp.experts.0.up_proj.weight",
        ],
        "model.norm.weight": [None, "model.norm.weight"],
        "lm_head.weight": [None, None],  # A tied head never loads a second copy.
    }
    for key, owners in expected.items():
        assert [_map_key_to_stage(key, config, pp) for pp in stages] == owners
    config = replace(config, tie_word_embeddings=False)
    assert _map_key_to_stage("model.embed_tokens.weight", config, stages[1]) is None
    assert _map_key_to_stage("lm_head.weight", config, stages[1]) == "lm_head.weight"


@pytest.mark.parametrize(
    "first, second", [("mlp.experts.0.gate", "mlp.experts.0.up"), ("self_attn.q", "self_attn.k")]
)
def test_packed_projections_must_each_fill_their_own_rows(
    set_tensor_parallel_rank, tiny_moe, tmp_path, first, second
):
    """Reject mismatched projection sizes even when their combined size is correct."""
    Qwen3MoeForCausalLM(tiny_moe).save_pretrained(tmp_path)
    path = tmp_path / "model.safetensors"
    tensors = load_file(path)
    # One extra row and one missing row preserve the total number of elements.
    for projection, change in [(first, 1), (second, -1)]:
        key = f"model.layers.0.{projection}_proj.weight"
        tensors[key] = torch.zeros(len(tensors[key]) + change, 4)
    save_file(tensors, path)
    config = ModelConfig.from_hf(tiny_moe)
    with pytest.raises(ValueError, match=r"model.layers.0.*_proj.weight.*checkpoint shape"):
        load_weights(DecoderForCausalLM(config), str(tmp_path), config, DistributedInfo(0, 1))


@pytest.mark.parametrize("tie", [True, False])
def test_weight_loading_fills_every_parameter_or_fails(
    set_tensor_parallel_rank, tiny_moe, tmp_path, tie
):
    """Load a real Transformers checkpoint and compare the packed parameters in memory."""
    tiny_moe.tie_word_embeddings = tie
    reference = Qwen3MoeForCausalLM(tiny_moe)
    reference.save_pretrained(tmp_path)
    config = ModelConfig.from_hf(tiny_moe)
    model = DecoderForCausalLM(config)
    rank = DistributedInfo(0, 1)
    load_weights(model, str(tmp_path), config, rank)
    assert not model.training
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert (model.lm_head.weight is model.embed_tokens.weight) == tie
    expected = {key.removeprefix("model."): value for key, value in reference.state_dict().items()}
    # Transformers keeps Q, K and V separate in memory. Each expert is already packed.
    prefix = "layers.0.self_attn."
    expected[prefix + "qkv_proj.weight"] = torch.cat(
        [expected.pop(prefix + name + "_proj.weight") for name in ("q", "k", "v")]
    )
    torch.testing.assert_close(model.state_dict(), expected, atol=0, rtol=0)

    path = tmp_path / "model.safetensors"
    tensors = load_file(path)
    del tensors["model.layers.0.mlp.experts.0.up_proj.weight"]
    save_file(tensors, path)
    with pytest.raises(ValueError, match="did not fill"):
        load_weights(model, str(tmp_path), config, rank)
    # Two keys for expert 0's gate cannot stand in for its missing up projection.
    gate = "model.layers.0.mlp.experts.0.gate_proj.weight"
    tensors[gate.replace("experts.0.", "experts.00.")] = tensors[gate].clone()
    save_file(tensors, path)
    with pytest.raises(ValueError, match="loaded twice"):
        load_weights(model, str(tmp_path), config, rank)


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
