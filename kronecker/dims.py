"""Bank geometry: how to factor (d_out, d_in) and what the banks cost.

See ``kronecker.kron`` for the full reshape convention. In one line:
``A (m1, n1)`` x ``B (m2, n2)`` covers a dense ``W (d_out, d_in)`` with
``d_out = m1 * m2`` and ``d_in = n1 * n2``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isqrt
from typing import Dict, Tuple


def factor_pair(d: int) -> Tuple[int, int]:
    """Split ``d`` into ``(a, b)``, ``a * b == d``, ``a`` the largest divisor <= sqrt(d).

    4096 -> (64, 64); 14336 -> (112, 128); 128 -> (8, 16); primes -> (1, d).
    """
    if d <= 0:
        raise ValueError(f"dimension must be positive, got {d}")
    root = isqrt(d)
    for c in range(root, 0, -1):
        if d % c == 0:
            return c, d // c
    return 1, d


def kron_pair(d_out: int, d_in: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Return ``((m1, n1), (m2, n2))`` such that ``m1*m2 = d_out``, ``n1*n2 = d_in``.

    The factors closest to square minimize the per-block parameter count
    ``m1*n1 + m2*n2`` for a fixed product, so we pick them greedily.
    """
    m1, m2 = factor_pair(d_out)
    n1, n2 = factor_pair(d_in)
    return (m1, n1), (m2, n2)


def kron_triple(
    d_out: int, d_in: int
) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    """Three-factor analogue of ``kron_pair``: return
    ``((m1, n1), (m2, n2), (m3, n3))`` with ``m1*m2*m3 = d_out``,
    ``n1*n2*n3 = d_in``.

    4096 -> 16*16*16; 14336 -> 14*32*32; 64 -> 4*4*4; 128 -> 4*4*8.
    Used by the 3-factor (V1) and hierarchical (V2) extensions; the core
    architecture (``KroneckerMoEMLP``) uses the TWO-factor ``kron_pair``.
    """
    m1, m2, m3 = factor_triple(d_out)
    n1, n2, n3 = factor_triple(d_in)
    return (m1, n1), (m2, n2), (m3, n3)


def factor_triple(d: int) -> Tuple[int, int, int]:
    """Split ``d`` into three factors, first <= cube root, rest near-square.

    Falls back through (1, a, b) so any integer works; primes degrade to
    ``(1, 1, d)``.
    """
    if d <= 0:
        raise ValueError(f"dimension must be positive, got {d}")
    cbrt = round(d ** (1.0 / 3.0))
    while cbrt > 1 and cbrt ** 3 > d:
        cbrt -= 1
    for a in range(cbrt, 0, -1):
        if d % a == 0:
            b, c = factor_pair(d // a)
            return a, b, c
    return 1, 1, d


@dataclass(frozen=True)
class ProjShapes:
    """Block shapes for one projection (e.g. gate/up/down of a SwiGLU FFN)."""

    d_out: int
    d_in: int

    @property
    def m1(self) -> int:
        return kron_pair(self.d_out, self.d_in)[0][0]

    @property
    def n1(self) -> int:
        return kron_pair(self.d_out, self.d_in)[0][1]

    @property
    def m2(self) -> int:
        return kron_pair(self.d_out, self.d_in)[1][0]

    @property
    def n2(self) -> int:
        return kron_pair(self.d_out, self.d_in)[1][1]

    @property
    def bank_params(self) -> int:
        """Params of ONE rank pair (A + B)."""
        return self.m1 * self.n1 + self.m2 * self.n2

    @property
    def dense_params(self) -> int:
        return self.d_out * self.d_in


def swiglu_shapes(d_model: int, d_ff: int) -> Dict[str, ProjShapes]:
    """The three projections of a SwiGLU FFN."""
    return {
        "gate": ProjShapes(d_ff, d_model),
        "up": ProjShapes(d_ff, d_model),
        "down": ProjShapes(d_model, d_ff),
    }


def profile(
    d_model: int,
    d_ff: int,
    n_experts: int,
    rank: int,
    r_shared: int = 0,
    top_k: int = 2,
    factors: int = 2,
) -> Dict[str, float]:
    """Parameter accounting for one Kronecker-MoE FFN vs dense baselines.

    ``factors=2`` is the core architecture (A ⊗ B, ``KroneckerMoEMLP``);
    ``factors=3`` is the flat 3-factor extension (A ⊗ B ⊗ C, V1). The
    hierarchical router (V2) is accounted by ``profile_hier``.
    """
    if factors not in (2, 3):
        raise ValueError("factors must be 2 or 3")
    shapes = swiglu_shapes(d_model, d_ff)

    def per_rank_pair(s: ProjShapes) -> int:
        if factors == 2:
            (m1, n1), (m2, n2) = kron_pair(s.d_out, s.d_in)
            return m1 * n1 + m2 * n2
        (m1, n1), (m2, n2), (m3, n3) = kron_triple(s.d_out, s.d_in)
        return m1 * n1 + m2 * n2 + m3 * n3

    per_rank = sum(per_rank_pair(s) for s in shapes.values())
    bank = n_experts * rank * per_rank
    shared = r_shared * per_rank
    router = d_model * n_experts
    dense_per_expert = sum(s.dense_params for s in shapes.values())
    dense_moe = n_experts * dense_per_expert
    active_kron = top_k * rank * per_rank + shared + router
    return {
        "factors": factors,
        "bank_params": bank,
        "shared_params": shared,
        "router_params": router,
        "kronecker_ffn_params": bank + shared + router,
        "dense_ffn_params_per_expert": dense_per_expert,
        "dense_moe_ffn_params": dense_moe,
        "compression_vs_dense_moe": dense_moe / max(1, bank + shared),
        "block_params_per_rank": per_rank,
        "active_kronecker_params_per_token": active_kron,
        "active_dense_moe_params_per_token": top_k * dense_per_expert,
    }


def profile_hier(
    d_model: int,
    d_ff: int,
    n_domains: int,
    n_specialists: int,
    r_base: int = 1,
    top_k_specialists: int = 2,
) -> Dict[str, float]:
    """Parameter accounting for the hierarchical (V2) FFN.

    W_{i,j} = (sum of r_base shared A slices) o B_i o C_{i,j}  (3-factor
    algebra, hierarchical routing). Parameter cost scales with the number of
    BLOCKS, not virtual experts: n_domains B-slices + n_domains*n_specialists
    C-slices per rank per projection, with A amortized across everything.
    """
    shapes = swiglu_shapes(d_model, d_ff)
    per_proj = 0
    for s in shapes.values():
        (m1, n1), (m2, n2), (m3, n3) = kron_triple(s.d_out, s.d_in)
        per_proj += r_base * m1 * n1 + n_domains * m2 * n2 \
            + n_domains * n_specialists * m3 * n3
    dense_moe = n_domains * n_specialists * sum(s.dense_params for s in shapes.values())
    return {
        "virtual_experts": n_domains * n_specialists,
        "param_blocks": n_domains + n_domains * n_specialists + r_base,
        "hier_ffn_params": per_proj
        + d_model * n_domains + d_model * n_domains * n_specialists,  # routers
        "dense_moe_ffn_params_same_virtual_experts": dense_moe,
        "compression_vs_dense_moe": dense_moe / max(1, per_proj),
        "active_hier_params_per_token": per_proj
        / max(1, n_domains * n_specialists) * top_k_specialists,  # rough
    }


PRESETS: Dict[str, Dict[str, int]] = {
    # Toy scales used by this repo's tests and CI.
    "toy64": dict(d_model=64, d_ff=128, n_experts=8, rank=2, r_shared=1, top_k=2),
    "toy128": dict(d_model=128, d_ff=352, n_experts=8, rank=2, r_shared=1, top_k=2),
    # The PDF's flagship example: 4096 -> 14336 SwiGLU, 64x64 blocks.
    "llama_like": dict(d_model=4096, d_ff=14336, n_experts=64, rank=4, r_shared=4, top_k=2),
}
