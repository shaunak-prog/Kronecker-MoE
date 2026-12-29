"""Device + threading helpers. Everything in this repo runs on CPU-first and
lifts unchanged to CUDA/MPS machines."""

from __future__ import annotations

import os

import torch


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def setup_cpu_threads(n: int | None = None) -> None:
    """On a laptop CPU, letting torch use all physical cores usually helps."""
    if torch.cuda.is_available():
        return
    n = n or max(1, (os.cpu_count() or 2) // 2)
    torch.set_num_threads(n)
