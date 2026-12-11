"""Fixtures that every test uses."""

import pytest
import torch


@pytest.fixture(autouse=True)
def pageable_memory_without_a_gpu(monkeypatch):
    """Without a GPU, PyTorch cannot pin host memory. Pinning only speeds up
    host-to-device copies, so CPU-only runs can drop it and test the same logic."""
    if torch.cuda.is_available():
        return
    create = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda *a, pin_memory=False, **kw: create(*a, **kw))
