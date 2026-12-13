"""Rank information and GPU communication for tensor and pipeline parallelism.

Every collective is a plain torch.distributed call on the NCCL backend. PyTorch
supports capturing these calls, so decode CUDA graphs record them like kernels.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistributedInfo:
    """One process's place in a parallel group: rank ``rank`` of ``size``."""

    rank: int
    size: int

    def __post_init__(self):
        """Check that the rank exists in a group of this size."""
        assert 0 <= self.rank < self.size


_TP_INFO: DistributedInfo | None = None  # Shards each layer; trivial under PP.
_WORLD_INFO: DistributedInfo | None = None  # Every rank in the job, TP or PP.


def set_parallel_info(tp: DistributedInfo, world: DistributedInfo) -> None:
    """Record this process's ranks for the collectives and the logger. An Engine does it first."""
    global _TP_INFO, _WORLD_INFO
    _TP_INFO, _WORLD_INFO = tp, world


def get_tp_info() -> DistributedInfo:
    """This process's tensor-parallel rank, which sizes every sharded layer. An Engine sets it."""
    if _TP_INFO is None:
        raise RuntimeError("TP info has not been set")
    return _TP_INFO


def get_world_info() -> DistributedInfo:
    """This process among all ranks; a lone process before an engine starts."""
    return _WORLD_INFO or DistributedInfo(0, 1)


def all_reduce(x: torch.Tensor) -> torch.Tensor:
    """Sum each rank's contribution in place. Every rank keeps the full [T, H] shape."""
    if get_tp_info().size > 1:
        dist.all_reduce(x)
    return x


def gather_features(x: torch.Tensor) -> torch.Tensor:
    """Join tensor-parallel features of each token. All ranks receive [T, full_width]."""
    ranks = get_tp_info().size
    if ranks == 1:
        return x
    tokens, local_width = x.shape
    # NCCL concatenates whole ranks, with all T rows of rank 0 first.
    gathered = x.new_empty((ranks * tokens, local_width))
    dist.all_gather_single(gathered, x.contiguous())
    # [rank, token, feature] -> [token, rank, feature] -> [token, full_width].
    by_rank = gathered.view(ranks, tokens, local_width)
    return by_rank.transpose(0, 1).reshape(tokens, ranks * local_width)


def get_stage_layers(num_layers: int, pp: DistributedInfo) -> range:
    """The contiguous decoder layers one pipeline stage owns; early stages take extras."""
    assert pp.size <= num_layers, f"{pp.size} pipeline stages need that many layers"
    layers_per_stage, extra_layers = divmod(num_layers, pp.size)
    first_layer = pp.rank * layers_per_stage + min(pp.rank, extra_layers)
    return range(first_layer, first_layer + layers_per_stage + (pp.rank < extra_layers))


def reset_parallel_info() -> None:
    """Forget the ranks, so that a later engine in this process starts clean."""
    global _TP_INFO, _WORLD_INFO
    _TP_INFO = _WORLD_INFO = None
