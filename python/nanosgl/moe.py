"""Routed experts (Qwen3-MoE): each token runs k of the layer's E feed-forward experts.

T counts tokens, E counts experts and k counts experts per token. H is the hidden
size and I is the intermediate width on this TP rank. The operation is equivalent to

    for each token t, for each of its k experts e, with routing weight w:
        output[t] += w * (down[e] @ (silu(gate[e] @ x[t]) * (up[e] @ x[t])))

Instead, sort the T * k routes by expert, then run one matmul per expert block:

    x [T, H] -> gate_up [T, k, 2 * I] -> activated [T * k, I] -> output [T, k, H] -> sum [T, H]

sglang-kernel routes and sorts; the Triton grouped matmul at the end of this file
multiplies each block of routes by its expert's weights.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from nanosgl.config import ModelConfig
from nanosgl.distributed import all_reduce, get_tp_info
from nanosgl.model import load_shard
from nanosgl.utils import align_ceil, div_ceil, div_even
from torch import nn


class MoEFeedForward(nn.Module):
    """A shared router chooses k experts. Each rank computes its shard of their features."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.top_k, self.renormalize = config.num_experts_per_tok, config.norm_topk_prob
        num_experts, hidden_size = config.num_experts, config.hidden_size
        local_width = div_even(config.moe_intermediate_size, get_tp_info().size)
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        # Stack all experts along axis 0, keeping their checkpoint names.
        self.experts = nn.ParameterDict(
            {
                "gate_up_proj": torch.empty(num_experts, 2 * local_width, hidden_size),
                "down_proj": torch.empty(num_experts, hidden_size, local_width),
            }
        )
        for parameter in self.experts.values():
            parameter.weight_loader = self._load_expert_weights

    @staticmethod
    def _load_expert_weights(parameter: nn.Parameter, value: torch.Tensor, projection) -> int:
        """Split down by input columns and pack gate and up by output rows."""
        expert_id, projection_id = projection
        if projection_id is None:  # down_proj splits the input columns.
            return load_shard(parameter[expert_id], value, tp=get_tp_info(), dim=1)
        # This expert's packed rows are [gate | up], each of width I on this rank.
        destination = parameter[expert_id].chunk(2)[projection_id]
        return load_shard(destination, value, tp=get_tp_info())

    @torch.cuda.nvtx.range("MLP")
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Route [T, H] through the chosen experts and sum their weighted outputs in place."""
        from flashinfer import silu_and_mul
        from sgl_kernel import topk_softmax

        gate_up_weights = self.experts["gate_up_proj"]
        down_weights = self.experts["down_proj"]
        num_tokens, hidden_size = hidden_states.shape
        num_experts, gate_up_size, _ = gate_up_weights.shape
        top_k = self.top_k
        num_routes = num_tokens * top_k
        # The router's [T, E] scores become k weights and k IDs per token [T, k].
        topk_weights = hidden_states.new_empty(num_tokens, top_k, dtype=torch.float32)
        topk_ids = hidden_states.new_empty(num_tokens, top_k, dtype=torch.int32)
        topk_softmax(topk_weights, topk_ids, self.gate(hidden_states).float(), self.renormalize)
        if num_tokens <= num_experts:  # Tile sizes, tuned in SGLang for small and large batches.
            tiles = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1}
        else:
            tiles = {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8}
        sorted_route_ids, block_expert_ids, padded_route_count = group_routes_by_expert(
            topk_ids, tiles["BLOCK_SIZE_M"], num_experts
        )

        def grouped_matmul(inputs, weights, output, *, apply_routing_weight, routes_per_row):
            """For each route, multiply its input row by its expert's transposed weights."""
            output_width, input_width = weights.shape[1:]
            grid = (
                triton.cdiv(len(sorted_route_ids), tiles["BLOCK_SIZE_M"])
                * triton.cdiv(output_width, tiles["BLOCK_SIZE_N"]),
            )
            _grouped_expert_matmul_kernel[grid](
                inputs,
                weights,
                output,
                topk_weights,
                sorted_route_ids,
                block_expert_ids,
                padded_route_count,
                output_width,
                input_width,
                len(sorted_route_ids),
                num_routes,
                *inputs.stride(),  # [row, K]
                *weights.stride(),  # [expert, N, K]
                *output.stride()[1:],  # [token, choice, N] flattened to [route, N]
                APPLY_ROUTING_WEIGHT=apply_routing_weight,
                ROUTES_PER_ROW=routes_per_row,
                compute_type=tl.bfloat16 if inputs.dtype == torch.bfloat16 else tl.float16,
                K_ALIGNED=input_width % tiles["BLOCK_SIZE_K"] == 0,
                **tiles,
            )

        # gate_up [T, k, 2I] and expert_output [T, k, H] are views of the same buffer.
        # The down projection can overwrite gate_up once SiLU has written activated.
        scratch = hidden_states.new_empty(num_routes * max(gate_up_size, hidden_size))
        gate_up = scratch[: num_routes * gate_up_size].view(num_tokens, top_k, gate_up_size)
        expert_output = scratch[: num_routes * hidden_size].view(num_tokens, top_k, hidden_size)

        # x has one row per token: a route's row is route // top_k.
        grouped_matmul(
            hidden_states,
            gate_up_weights,
            gate_up,
            apply_routing_weight=False,
            routes_per_row=top_k,
        )
        # Flatten token and choice into one route axis. SiLU(gate) * up halves 2I to I.
        activated = silu_and_mul(gate_up.flatten(0, 1))  # [T*k, 2I] -> [T*k, I]
        # activated has one row per route. Routing weights apply once, here.
        grouped_matmul(
            activated, down_weights, expert_output, apply_routing_weight=True, routes_per_row=1
        )
        # Sum each token's k weighted expert outputs: [T, k, H] -> [T, H].
        torch.sum(expert_output, dim=1, out=hidden_states)
        return all_reduce(hidden_states)


def group_routes_by_expert(
    topk_ids: torch.Tensor, block_size: int, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group flattened token/expert routes, padding each expert to whole blocks.

    For topk_ids=[[1, 0], [1, 2]] and block_size=2, the live sorted route IDs
    are [1, 4, 0, 2, 3, 4] and block expert IDs are [0, 1, 2]. Route 4 is
    padding: there are only four real routes. Kernels skip these sentinel IDs.
    """
    from sgl_kernel import moe_align_block_size

    # Each expert may end with a partial block. sglang-kernel fills this buffer four int32
    # at a time, so a length that is not a multiple of four is written past its end.
    # It also counts one more expert: ID -1, which marks a filtered route. None occurs here.
    max_padded_routes = align_ceil(topk_ids.numel() + (num_experts + 1) * (block_size - 1), 4)
    sorted_route_ids = topk_ids.new_empty(max_padded_routes)
    max_route_blocks = div_ceil(max_padded_routes, block_size)
    block_expert_ids = topk_ids.new_empty(max_route_blocks)
    padded_route_count = topk_ids.new_empty(1)
    cumsum_buffer = topk_ids.new_empty(num_experts + 2)
    moe_align_block_size(
        topk_ids,
        num_experts + 1,
        block_size,
        sorted_route_ids,
        block_expert_ids,
        padded_route_count,
        cumsum_buffer,
        True,
    )
    return sorted_route_ids, block_expert_ids, padded_route_count


@triton.jit
def _grouped_expert_matmul_kernel(
    # Tensor pointers
    a_ptr,
    b_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_route_ids_ptr,
    block_expert_ids_ptr,
    padded_route_count_ptr,
    # N output features, K input features
    N,
    K,
    route_capacity,
    num_routes,
    # A[row, k], B[expert, n, k], C[route, n]. Strides count elements.
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    APPLY_ROUTING_WEIGHT: tl.constexpr,
    ROUTES_PER_ROW: tl.constexpr,
    compute_type: tl.constexpr,
    K_ALIGNED: tl.constexpr,
):
    """Multiply one block of routes for one expert, restoring the original route order.

    A route ID is token_index * top_k + choice_index. For gate/up, all k choices
    read the same token row of A. For down, each route already has its own row.
    The output [T, k, N] can therefore be addressed as [T*k, N] in either pass.
    """
    # Group adjacent route blocks so they can reuse the same weights in L2.
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(route_capacity, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # The launch covers the worst-case padding. Only the first padded_route_count
    # entries belong to actual expert blocks, including each block's padding.
    if pid_m * BLOCK_SIZE_M >= tl.load(padded_route_count_ptr):
        return
    sorted_indices = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    route_ids = tl.load(sorted_route_ids_ptr + sorted_indices).to(tl.int64)
    valid_routes = route_ids < num_routes
    input_rows = route_ids // ROUTES_PER_ROW

    # Broadcasting [M, 1] with [1, K] builds an [M, K] tile of input addresses.
    # Wrap the last tile's extra N columns for safe loads and mask their stores.
    output_columns = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    weight_rows = output_columns % N
    input_columns = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + input_rows[:, None] * stride_am + input_columns[None, :] * stride_ak

    # Read B[expert] transposed as [K, N]. The base offset can exceed 2^31.
    expert_id = tl.load(block_expert_ids_ptr + pid_m).to(tl.int64)
    b_ptrs = (
        b_ptr
        + expert_id * stride_be
        + (input_columns[:, None] * stride_bk + weight_rows[None, :] * stride_bn)
    )

    # [M, K] @ [K, N] -> [M, N]. Accumulate over K in FP32 before rounding once.
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # Only the final K tile can run past the input width.
        if K_ALIGNED:
            a = tl.load(
                a_ptrs,
                mask=valid_routes[:, None],
                other=0.0,
            )
            b = tl.load(b_ptrs)
        else:
            a = tl.load(
                a_ptrs,
                mask=valid_routes[:, None] & (input_columns[None, :] < K - k * BLOCK_SIZE_K),
                other=0.0,
            )
            b = tl.load(b_ptrs, mask=input_columns[:, None] < K - k * BLOCK_SIZE_K, other=0.0)

        accumulator += tl.dot(a, b)
        # Advance the ptrs to the next K block.
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    if APPLY_ROUTING_WEIGHT:
        routing_weights = tl.load(topk_weights_ptr + route_ids, mask=valid_routes, other=0)
        accumulator = accumulator * routing_weights[:, None]

    accumulator = accumulator.to(compute_type)
    # Use original route IDs so the final sum over k combines one token's experts.
    c_ptrs = c_ptr + stride_cm * route_ids[:, None] + stride_cn * output_columns[None, :]
    c_mask = valid_routes[:, None] & (output_columns[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)
