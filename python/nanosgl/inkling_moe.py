"""Inkling-2-Mini routes each token to eight of 128 feed-forward experts."""

import torch
import torch.nn.functional as F
from torch import nn


class InklingMoE(nn.Module):
    """Use the projections Transformers already dequantized when loading the checkpoint."""

    def __init__(self, text_config, source_mlp: nn.Module):
        super().__init__()
        self.top_k = text_config.num_experts_per_tok
        self.route_scale = text_config.route_scale
        self.router_weight = source_mlp.gate.weight  # [experts, hidden_size]
        self.register_buffer("selection_bias", source_mlp.gate.e_score_correction_bias)
        self.experts = source_mlp.experts

    def route_tokens(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return expert IDs and mixing weights, both [tokens, top_k]."""
        scores = F.linear(tokens.float(), self.router_weight.float()).sigmoid()
        # Bias balances expert traffic. Only the original scores determine how much
        # each selected expert contributes. The weights sum to route_scale (8).
        # [tokens, 128] -> [tokens, 8] IDs. gather then retrieves each token's
        # own eight unbiased scores using that row's selected expert columns.
        selected = (scores + self.selection_bias).topk(self.top_k, sorted=False).indices
        weights = scores.gather(1, selected)
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-20)
        return selected, weights * self.route_scale

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Route each token independently, flattening [batch, time, hidden_size]
        # to the matrix [batch * time, hidden_size] expected by the experts.
        tokens = hidden_states.reshape(-1, hidden_states.shape[-1])
        selected, weights = self.route_tokens(tokens)

        # Keep the checkpoint's batched/grouped matrix multiplies. Separate
        # per-expert F.linear calls round differently in BF16, which can change
        # the next layer's routing. Each expert bounds gate and up separately
        # and applies sigmoid to the original gate before the down projection.
        return self.experts(tokens, selected, weights).reshape_as(hidden_states)
