"""Routed experts (Qwen3-MoE): each token runs k of the layer's E feed-forward experts.

T is the number of tokens, E the experts, k the experts per token, I the intermediate
size, and H the hidden size. Equivalent to this loop, which is too slow to run:

    for each token t, for each of its k experts e, with routing weight w:
        output[t] += w * down[e] @ (silu(gate[e] @ x[t]) * up[e] @ x[t])

Instead, sort the T * k routes by expert, then run one matmul per expert block:

    x [T, H] -> gate_up [T, k, 2 * I] -> activated [T * k, I] -> output [T, k, H] -> sum [T, H]

sgl-kernel routes and sorts; the Triton grouped matmul at the end of this file
multiplies each block of routes by its expert's weights.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from nanosgl.config import ModelConfig
from nanosgl.distributed import all_reduce, get_tp_info
from nanosgl.model import load_column_shard, load_row_shard, silu_and_mul
from nanosgl.utils import align_ceil, div_ceil, div_even
from torch import nn


class Experts(nn.Module):
    """Every expert's weights, stacked. Like the dense feed-forward, TP shards the features."""

    def __init__(self, num_experts: int, hidden_size: int, intermediate_size: int):
        """Allocate the two stacked weights, and give both the same loader."""
        super().__init__()
        self.local_size = div_even(intermediate_size, get_tp_info().size)
        # gate_up: [E, 2 * local, H], packed [gate, up]. down: [E, H, local].
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * self.local_size, hidden_size))
        self.down_proj = nn.Parameter(torch.empty(num_experts, hidden_size, self.local_size))
        self.gate_up_proj.weight_loader = self.down_proj.weight_loader = self._load

    def _load(self, param: nn.Parameter, value: torch.Tensor, shard) -> int:
        """shard = (expert, 0 gate / 1 up / None down)."""
        expert, part = shard
        if part is None:
            return load_row_shard(param.data[expert], value)
        return load_column_shard(param.data[expert], value, part, self.local_size)


class MoEFeedForward(nn.Module):
    """A linear router scores the experts; each token uses its top k. Every rank routes alike."""

    def __init__(self, config: ModelConfig):
        """Build the router, which TP does not shard, and the stacked experts."""
        super().__init__()
        self.top_k, self.renormalize = config.num_experts_per_tok, config.norm_topk_prob
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = Experts(config.num_experts, config.hidden_size, config.moe_intermediate_size)

    @torch.cuda.nvtx.range("MLP")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[T, H] -> [T, H], overwriting x. Ranks compute feature shards; the sum is the output."""
        output = fused_moe(
            x,
            self.experts.gate_up_proj,
            self.experts.down_proj,
            self.gate(x),
            self.top_k,
            self.renormalize,
        )
        return all_reduce(output)


def fused_topk(
    router_logits: torch.Tensor, top_k: int, renormalize: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each token's chosen experts and their softmax weights, both [T, k]."""
    from sgl_kernel import topk_softmax

    num_tokens, device = len(router_logits), router_logits.device
    topk_weights = torch.empty(num_tokens, top_k, dtype=torch.float32, device=device)
    topk_ids = torch.empty(num_tokens, top_k, dtype=torch.int32, device=device)
    topk_softmax(topk_weights, topk_ids, router_logits.float(), renormalize)
    return topk_weights, topk_ids


def moe_align_block_size(
    topk_ids: torch.Tensor, block_size: int, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group flattened token/expert routes, padding each expert to whole blocks.

    For topk_ids=[[1, 0], [1, 2]] and block_size=2, the live sorted route IDs
    are [1, 4, 0, 2, 3, 4] and block expert IDs are [0, 1, 2]. Route 4 is
    padding: there are only four real routes. Kernels skip these sentinel IDs.
    """
    from sgl_kernel import moe_align_block_size as sgl_moe_align_block_size

    device = topk_ids.device
    # Each expert may end with a partial block. sgl-kernel fills this buffer four int32
    # at a time, so a length that is not a multiple of four is written past its end.
    # It also counts one more expert: ID -1, which marks a filtered route. None occurs here.
    max_num_tokens_padded = align_ceil(topk_ids.numel() + (num_experts + 1) * (block_size - 1), 4)
    sorted_ids = torch.empty((max_num_tokens_padded,), dtype=torch.int32, device=device)
    max_num_m_blocks = div_ceil(max_num_tokens_padded, block_size)
    expert_ids = torch.empty((max_num_m_blocks,), dtype=torch.int32, device=device)
    num_tokens_post_pad = torch.empty((1), dtype=torch.int32, device=device)
    cumsum_buffer = torch.empty((num_experts + 2,), dtype=torch.int32, device=device)
    sgl_moe_align_block_size(
        topk_ids,
        num_experts + 1,
        block_size,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        cumsum_buffer,
        True,
    )
    return sorted_ids, expert_ids, num_tokens_post_pad


def fused_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    router_logits: torch.Tensor,
    top_k: int,
    renormalize: bool,
) -> torch.Tensor:
    """hidden_states [T, H] -> [T, H], in place. w1 is gate_up [E, 2I, H]; w2 is down [E, H, I]."""
    num_tokens, hidden_size = hidden_states.shape
    num_experts, gate_up_size, _ = w1.shape
    num_routes = num_tokens * top_k
    topk_weights, topk_ids = fused_topk(router_logits, top_k, renormalize)
    if num_tokens <= num_experts:  # Tile sizes, tuned in SGLang for small and large batches.
        tiles = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1}
    else:
        tiles = {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8}
    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids, tiles["BLOCK_SIZE_M"], num_experts
    )

    def grouped_matmul(A, B, C, mul_routed_weight: bool, routes_per_row: int) -> None:
        """C[route] = A[route's row] @ B[route's expert].T, for each route in sorted_token_ids."""
        grid = (
            triton.cdiv(len(sorted_token_ids), tiles["BLOCK_SIZE_M"])
            * triton.cdiv(B.shape[1], tiles["BLOCK_SIZE_N"]),
        )
        fused_moe_kernel[grid](
            A,
            B,
            C,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            B.shape[1],
            B.shape[2],
            len(sorted_token_ids),
            num_routes,
            A.stride(0),
            A.stride(1),
            B.stride(0),
            B.stride(2),
            B.stride(1),
            C.stride(1),
            C.stride(2),
            MUL_ROUTED_WEIGHT=mul_routed_weight,
            top_k=routes_per_row,
            compute_type=tl.bfloat16 if A.dtype == torch.bfloat16 else tl.float16,
            even_Ks=B.shape[2] % tiles["BLOCK_SIZE_K"] == 0,
            **tiles,
        )

    # The activation consumes gate_up, so the down projection reuses its storage.
    kwargs = {"device": hidden_states.device, "dtype": hidden_states.dtype}
    scratch = torch.empty(num_routes * max(gate_up_size, hidden_size), **kwargs)
    gate_up = scratch[: num_routes * gate_up_size].view(num_tokens, top_k, gate_up_size)
    activated = torch.empty((num_routes, gate_up_size // 2), **kwargs)
    expert_output = scratch[: num_routes * hidden_size].view(num_tokens, top_k, hidden_size)

    # x has one row per token: a route's row is route // top_k.
    grouped_matmul(hidden_states, w1, gate_up, False, top_k)
    silu_and_mul(gate_up.view(-1, gate_up_size), activated)
    # activated has one row per route. Routing weights apply once, here.
    grouped_matmul(activated, w2, expert_output, True, 1)
    # Sum each token's k weighted expert outputs: [T, k, H] -> [T, H].
    return torch.sum(expert_output, dim=1, out=hidden_states)


@triton.jit
def fused_moe_kernel(
    # Pointers to matrices
    a_ptr,
    b_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    # Matrix dimensions
    N,
    K,
    EM,
    num_valid_tokens,
    # The stride variables represent how much to increase the ptr by when
    # moving by 1 element in a particular dimension. E.g. `stride_am` is
    # how much to increase `a_ptr` by to get the element one row down
    # (A has M rows).
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    even_Ks: tl.constexpr,
):
    """Grouped GEMM: A[tokens, K] and B[experts, N, K] -> C[tokens, topk, N].

    Each program handles a block of token/expert routes for one expert.
    First GEMM: route_id // top_k selects the original token. After activation,
    inputs are expanded per route, so the second GEMM uses top_k=1. Padding
    routes are masked; output indices always refer to the original route order.
    """
    # Map program ids `pid` to the block of C it should compute.
    # This is done in a grouped ordering to promote L2 data reuse.
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # Create pointers for the first blocks of A and B.
    # We will advance this pointer as we move in the K direction
    # and accumulate
    # `a_ptrs` is a block of [BLOCK_SIZE_M, BLOCK_SIZE_K] pointers
    # `b_ptrs` is a block of [BLOCK_SIZE_K, BLOCK_SIZE_N] pointers
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
    offs_token = offs_token.to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak)

    # 64-bit: an expert's offset into B passes int32 once B holds 2^31 elements.
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    b_ptrs = (
        b_ptr
        + off_experts * stride_be
        + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    )

    # Iterate to compute a block of the C matrix.
    # We accumulate into a `[BLOCK_SIZE_M, BLOCK_SIZE_N]` block
    # of fp32 values for higher accuracy.
    # `accumulator` will be converted back to compute_type after the loop.
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # Load the next block of A and B, generate a mask by checking the
        # K dimension.
        if even_Ks:
            a = tl.load(
                a_ptrs,
                mask=token_mask[:, None],
                other=0.0,
            )
            b = tl.load(b_ptrs)
        else:
            a = tl.load(
                a_ptrs,
                mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
                other=0.0,
            )
            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)

        accumulator += tl.dot(a, b)
        # Advance the ptrs to the next K block.
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        accumulator = accumulator * moe_weight[:, None]

    accumulator = accumulator.to(compute_type)
    # Write back the block of the output
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)
