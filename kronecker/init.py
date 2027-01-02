"""Initialization schemes for the Kronecker banks.

Why asymmetric (per the design notes): the gradient of A is proportional to B
and vice versa. If BOTH banks start at tiny random noise (std=0.02), the
product-gradient starts at ~0.02^2 and training stalls at a saddle point.
LoRA-style asymmetry (A ~ 1/sqrt(n1), B ~ near-zero) breaks this: B gets a
healthy gradient immediately and grows, unlocking A afterwards.

``calibrated`` (V3 lineage) keeps the asymmetric two-bank split but replaces
the arbitrary ``1e-3`` scale on the trailing factor with a variance-matched
scale.  The effective product ``W = sum_r A_r (x) B_r`` then has the same
entry variance as PyTorch's default dense ``nn.Linear`` init:

    dense default:  U(-1/sqrt(fan_in), 1/sqrt(fan_in))  ->  Var = 1/(3 fan_in)
    calibrated:     std_A = 1/sqrt(n1)
                    std_B = 1/sqrt(3 * rank * n2)
    =>  Var(W_ij) = rank * std_A^2 * std_B^2 = 1/(3 n1 n2) = 1/(3 fan_in),
        where fan_in = n1 * n2 = d_in (for down projections n1*n2 = d_ff).

The factors remain asymmetric (std_A / std_B ~ sqrt(3*rank*n2/n1) > 1), so
the product is not trapped at the symmetric saddle, but the layer is no
longer born ~100x smaller than the dense baseline and wasting early steps
growing B back to a useful scale.
"""

from __future__ import annotations

import math

import torch


def dense_default_std(fan_in: int) -> float:
    """Per-entry std of PyTorch ``nn.Linear``'s default reset_parameters."""
    return 1.0 / math.sqrt(3.0 * fan_in)


def calibrated_bank_scales(n1: int, n2: int, rank: int = 1) -> tuple[float, float]:
    """Return ``(std_A, std_B)`` matching dense-default product variance.

    Raises for non-positive dimensions so a bad geometry fails loudly rather
    than silently producing NaNs.
    """
    if n1 <= 0 or n2 <= 0 or rank <= 0:
        raise ValueError(f"invalid calibrated init geometry: n1={n1}, n2={n2}, rank={rank}")
    return 1.0 / math.sqrt(n1), 1.0 / math.sqrt(3.0 * rank * n2)


def calibrated_triple_scales(n1: int, n2: int, n3: int,
                             rank: int = 1) -> tuple[float, float, float]:
    """Return 3-factor scales matching dense-default product variance."""
    if n1 <= 0 or n2 <= 0 or n3 <= 0 or rank <= 0:
        raise ValueError(
            f"invalid calibrated init geometry: n1={n1}, n2={n2}, n3={n3}, rank={rank}")
    return (1.0 / math.sqrt(n1), 1.0 / math.sqrt(n2),
            1.0 / math.sqrt(3.0 * rank * n3))


def _infer_rank(bank: torch.Tensor) -> int:
    """Number of Kronecker rank slices in a bank ``(..., rank, m, n)``."""
    return int(bank.shape[-3]) if bank.ndim >= 3 else 1


def init_kron_banks(
    A: torch.Tensor,
    B: torch.Tensor,
    mode: str = "asymmetric",
    generator: torch.Generator | None = None,
    rank: int | None = None,
) -> None:
    """Initialize bank pair ``(A: (..., m1, n1), B: (..., m2, n2))`` in place.

    modes:
        asymmetric:  A ~ N(0, 1/sqrt(n1)) (Xavier-ish), B ~ N(0, 1e-3).
        calibrated:  A ~ N(0, 1/sqrt(n1)), B ~ N(0, 1/sqrt(3*rank*n2)) so the
                     effective product matches dense-default entry variance.
        symmetric:   both ~ N(0, 0.02)  -- the scheme the notes warn about.
        kaiming:     each factor gets Kaiming-normal scale sqrt(2 / n_i)
                     (per-factor variance matching; not the 0.02 trap).
    """
    if A.ndim < 2 or B.ndim < 2:
        raise ValueError("banks must be (..., m1, n1) and (..., m2, n2)")
    n1, n2 = A.shape[-1], B.shape[-1]

    if mode == "asymmetric":
        std_a = 1.0 / math.sqrt(n1)
        std_b = 1e-3
    elif mode == "calibrated":
        r = _infer_rank(A) if rank is None else int(rank)
        std_a, std_b = calibrated_bank_scales(n1, n2, r)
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


def init_kron_triple(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    mode: str = "asymmetric",
    generator: torch.Generator | None = None,
    rank: int | None = None,
) -> None:
    """Initialize a 3-factor bank triple ``(…, m1, n1), (…, m2, n2), (…, m3, n3)``.

    Extends the asymmetric-saddle logic to three multiplicands: the two
    upstream factors (A, B) start at Xavier-ish scale so the LAST factor's
    gradient (proportional to A and B signals) is healthy from step 0; C
    starts near zero, so the effective 3-way product ``A (x) B (x) C`` — and
    hence the residual contribution — begins near zero and grows. With all
    three at 0.02 (the symmetric mode), every product-gradient starts ~0.02^2
    and the layer is paralyzed (same trap, cubed).

    modes:
        asymmetric:  A ~ N(0, 1/sqrt(n1)), B ~ N(0, 1/sqrt(n2)), C ~ N(0, 1e-3)
        calibrated:  A, B Xavier-ish; C ~ N(0, 1/sqrt(3*rank*n3)) so the
                     effective product matches dense-default entry variance
                     (Var = rank * (1/n1) * (1/n2) * (1/(3 rank n3))).
        symmetric:   all ~ N(0, 0.02)          -- the trap, for ablations
        kaiming:     each factor gets sqrt(2 / n_i)  -- per-factor Kaiming scale
    """
    if A.ndim < 2 or B.ndim < 2 or C.ndim < 2:
        raise ValueError("each bank must be (…, rows, cols)")
    n1, n2, n3 = A.shape[-1], B.shape[-1], C.shape[-1]
    if mode == "asymmetric":
        scales = (1.0 / math.sqrt(n1), 1.0 / math.sqrt(n2), 1e-3)
    elif mode == "calibrated":
        r = _infer_rank(A) if rank is None else int(rank)
        scales = calibrated_triple_scales(n1, n2, n3, r)
    elif mode == "symmetric":
        scales = (0.02, 0.02, 0.02)
    elif mode == "kaiming":
        scales = (math.sqrt(2.0 / n1), math.sqrt(2.0 / n2), math.sqrt(2.0 / n3))
    else:
        raise ValueError(f"unknown init mode: {mode}")
    with torch.no_grad():
        for bank, std in zip((A, B, C), scales):
            bank.normal_(0.0, std, generator=generator)
