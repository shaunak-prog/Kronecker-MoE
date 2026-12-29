"""Initialization schemes for the Kronecker banks.

Why asymmetric (per the design notes): the gradient of A is proportional to B
and vice versa. If BOTH banks start at tiny random noise (std=0.02), the
product-gradient starts at ~0.02^2 and training stalls at a saddle point.
LoRA-style asymmetry (A ~ Kaiming, B ~ near-zero) breaks this: B gets a
healthy gradient immediately and grows, unlocking A afterwards.
"""

from __future__ import annotations

import math

import torch


def init_kron_banks(
    A: torch.Tensor,
    B: torch.Tensor,
    mode: str = "asymmetric",
    generator: torch.Generator | None = None,
) -> None:
    """Initialize bank pair ``(A: (..., m1, n1), B: (..., m2, n2))`` in place.

    modes:
        asymmetric: A ~ N(0, 1/sqrt(n1)) (Xavier-ish), B ~ N(0, 1e-3).
        symmetric:  both ~ N(0, 0.02)  -- the scheme the notes warn about.
        kaiming:    both ~ N(0, sqrt(2 / fan_in)) -- variance-matched, symmetric.
    """
    if A.ndim < 2 or B.ndim < 2:
        raise ValueError("banks must be (..., m1, n1) and (..., m2, n2)")
    n1, n2 = A.shape[-1], B.shape[-1]

    if mode == "asymmetric":
        std_a = 1.0 / math.sqrt(n1)
        std_b = 1e-3
    elif mode == "symmetric":
        std_a = std_b = 0.02
    elif mode == "kaiming":
        std_a = math.sqrt(2.0 / n1)
        std_b = math.sqrt(2.0 / n2)
    else:
        raise ValueError(f"unknown init mode: {mode}")

    with torch.no_grad():
        A.normal_(0.0, std_a, generator=generator)
        B.normal_(0.0, std_b, generator=generator)
