"""Check selection and expert mixing independently of the full decoder."""

import math
from types import SimpleNamespace

import torch
from nanosgl.inkling_moe import InklingMoE


def test_bias_selects_experts_but_does_not_weight_them():
    config = SimpleNamespace(num_experts_per_tok=2, route_scale=8.0)
    gate = SimpleNamespace(
        weight=torch.tensor([[math.log(3)], [0.0], [-math.log(3)]]),
        e_score_correction_bias=torch.tensor([-1.0, 0.0, 0.5]),
    )
    layer = InklingMoE(config, SimpleNamespace(gate=gate, experts=None))
    # Scores [3/4, 1/2, 1/4]. Bias displaces the first expert, leaving a 2:1 mix.
    selected, weights = layer.route_tokens(torch.ones(1, 1))
    combined = torch.zeros(1, 3).scatter(1, selected, weights)
    torch.testing.assert_close(combined, torch.tensor([[0.0, 16 / 3, 8 / 3]]))
