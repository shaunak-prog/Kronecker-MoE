"""Step-2 architectural variants over the calibrated two-factor Kronecker core.

All classes here keep the same SwiGLU FFN shape, MoE routing, and calibrated
asymmetric initialization as ``layer4.CalibratedKroneckerMoEMLP``.  They are
separate backends so the locked Phase-4 sweep (and the V3 pilot) stay frozen.

  HybridKroneckerMoEMLP      Kronecker experts + a dense SwiGLU shared branch
  ResidualKroneckerMoEMLP    Kronecker base + per-expert low-rank residual
  MonarchKroneckerMoEMLP     rank-wise fixed Monarch/butterfly permutations
  ScaledKroneckerMoEMLP      learnable per-projection output scales

Every variant exposes the same telemetry contract as the base layer, and all
new stored parameters are counted by the standard ``sum(p.numel())`` path.
"""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn.functional as F
from torch import nn

from .baselines import DenseSwiGLUMLP
from .dims import factor_pair, swiglu_shapes
from .layer import _PROJECTIONS
from .layer4 import CalibratedKroneckerMoEMLP


class HybridKroneckerMoEMLP(CalibratedKroneckerMoEMLP):
    """Kronecker experts plus an always-on dense SwiGLU shared expert.

    The shared branch handles common syntax/features in a dense path while the
    routed Kronecker banks supply cheap specialized capacity.  ``dense_shared_ff``
    is the hidden width of the dense SwiGLU branch (0 disables it).
    """

    lineage = "V4-hybrid-dense-shared"

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_experts: int = 8,
        rank: int = 2,
        r_shared: int = 1,
        top_k: int = 2,
        dense_shared_ff: int = 0,
        renorm_weights: bool = True,
        jitter: float = 0.0,
    ):
        super().__init__(
            d_model, d_ff, n_experts=n_experts, rank=rank,
            r_shared=r_shared, top_k=top_k,
            renorm_weights=renorm_weights, jitter=jitter,
        )
        if dense_shared_ff < 0:
            raise ValueError("dense_shared_ff must be >= 0")
        self.dense_shared_ff = int(dense_shared_ff)
        self.dense_shared = (
            DenseSwiGLUMLP(d_model, self.dense_shared_ff)
            if self.dense_shared_ff > 0 else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = super().forward(x)
        if self.dense_shared is not None:
            y = y + self.dense_shared(x)
        return y

    def param_profile(self) -> Dict[str, float]:
        prof = super().param_profile()
        shared_dense = (
            3 * self.d_model * self.dense_shared_ff
            if self.dense_shared is not None else 0
        )
        prof["dense_shared_params"] = shared_dense
        prof["total_ffn_params"] = prof["kronecker_ffn_params"] + shared_dense
        return prof


class ResidualKroneckerMoEMLP(CalibratedKroneckerMoEMLP):
    """Kronecker base matrix plus a small per-expert low-rank residual.

    For each projection and routed expert, ``W = W_kron + U_r V_r`` where
    ``U_r`` has shape ``(d_out, res_rank)`` and ``V_r`` has shape
    ``(res_rank, d_in)``.  At the benchmark geometry one residual rank per
    expert costs exactly one Kronecker bank rank slice (1,440 params across
    gate/up/down), so ``(rank + res_rank)`` is an exact storage comparison.
    The residual starts small (``res_init_scale``) so the Kronecker base is
    learned first; it remains a full-rank-in-effect exception path.
    """

    lineage = "V4-kronecker-lowrank-residual"

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_experts: int = 8,
        rank: int = 2,
        r_shared: int = 1,
        top_k: int = 2,
        res_rank: int = 0,
        res_init_scale: float = 0.1,
        renorm_weights: bool = True,
        jitter: float = 0.0,
    ):
        super().__init__(
            d_model, d_ff, n_experts=n_experts, rank=rank,
            r_shared=r_shared, top_k=top_k,
            renorm_weights=renorm_weights, jitter=jitter,
        )
        if res_rank < 0:
            raise ValueError("res_rank must be >= 0")
        if res_init_scale < 0:
            raise ValueError("res_init_scale must be >= 0")
        self.res_rank = int(res_rank)
        self.res_init_scale = float(res_init_scale)
        self.res_U = nn.ParameterDict()
        self.res_V = nn.ParameterDict()
        if self.res_rank > 0:
            for pname, shapes in swiglu_shapes(d_model, d_ff).items():
                # Same orientation convention as LowRankLinear: U is
                # (d_out, res_rank), V is (res_rank, d_in).
                self.res_U[pname] = nn.Parameter(
                    torch.empty(n_experts, shapes.d_out, self.res_rank))
                self.res_V[pname] = nn.Parameter(
                    torch.empty(n_experts, self.res_rank, shapes.d_in))
                nn.init.normal_(
                    self.res_U[pname], 0.0,
                    self.res_init_scale / math.sqrt(self.res_rank))
                nn.init.normal_(
                    self.res_V[pname], 0.0,
                    1.0 / math.sqrt(3.0 * shapes.d_in))

    def _residual(self, pname: str, e: int, x: torch.Tensor) -> torch.Tensor:
        V = self.res_V[pname][e]                 # (res_rank, d_in)
        U = self.res_U[pname][e]                 # (d_out, res_rank)
        return F.linear(F.linear(x, V), U)

    def _expert_routed(self, e: int, x: torch.Tensor) -> torch.Tensor:
        A_sel = {p: self.A[p][e] for p in _PROJECTIONS}
        B_sel = {p: self.B[p][e] for p in _PROJECTIONS}

        def proj(pname: str, t: torch.Tensor) -> torch.Tensor:
            out = self._proj(pname, A_sel[pname], B_sel[pname], t)
            if self.res_rank > 0:
                out = out + self._residual(pname, e, t)
            return out

        a = proj("gate", x)
        u = proj("up", x)
        h = F.silu(a) * u
        return proj("down", h)

    def param_profile(self) -> Dict[str, float]:
        prof = super().param_profile()
        residual = (
            self.n_experts * self.res_rank
            * sum(s.d_out + s.d_in for s in swiglu_shapes(
                self.d_model, self.d_ff).values())
            if self.res_rank > 0 else 0
        )
        prof["residual_params"] = residual
        prof["total_ffn_params"] = prof["kronecker_ffn_params"] + residual
        return prof

    def telemetry(self) -> Dict[str, float]:
        t = super().telemetry()
        if self.res_rank > 0:
            with torch.no_grad():
                u_rms = sum(self.res_U[p].pow(2).mean().sqrt().item()
                            for p in _PROJECTIONS) / len(_PROJECTIONS)
                v_rms = sum(self.res_V[p].pow(2).mean().sqrt().item()
                            for p in _PROJECTIONS) / len(_PROJECTIONS)
            t["res_U_rms"] = round(float(u_rms), 6)
            t["res_V_rms"] = round(float(v_rms), 6)
        else:
            t["res_U_rms"] = 0.0
            t["res_V_rms"] = 0.0
        return t


def _fixed_permutations(d: int, rank: int, seed: int) -> torch.Tensor:
    """Deterministic rank-wise permutations of ``range(d)``."""
    gen = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randperm(d, generator=gen) for _ in range(rank)])


class MonarchKroneckerMoEMLP(CalibratedKroneckerMoEMLP):
    """Rank-wise fixed Monarch/butterfly permutations around Kronecker slices.

    Each rank applies ``scatter_out_r((A_r (x) B_r) gather_in_r(x))``.  The
    permutations mix coordinates across the separable blocks, relaxing the
    strict Kronecker block structure at zero extra learned parameters.  They
    are fixed structured index permutations (stored as non-persistent buffers),
    so storage and active MAC accounting match the plain Kronecker layer apart
    from negligible index gathers.
    """

    lineage = "V4-monarch-permuted-kronecker"

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_experts: int = 8,
        rank: int = 2,
        r_shared: int = 1,
        top_k: int = 2,
        renorm_weights: bool = True,
        jitter: float = 0.0,
    ):
        super().__init__(
            d_model, d_ff, n_experts=n_experts, rank=rank,
            r_shared=r_shared, top_k=top_k,
            renorm_weights=renorm_weights, jitter=jitter,
        )
        max_rank = max(self.rank, self.r_shared, 1)
        shapes = swiglu_shapes(d_model, d_ff)
        for idx, (pname, s) in enumerate(shapes.items()):
            (n1, n2) = factor_pair(s.d_in)
            (m1, m2) = factor_pair(s.d_out)
            assert n1 * n2 == s.d_in and m1 * m2 == s.d_out
            in_perm = _fixed_permutations(s.d_in, max_rank, 202401 + 17 * idx)
            out_perm = _fixed_permutations(s.d_out, max_rank, 202451 + 17 * idx)
            self.register_buffer(f"perm_in_{pname}", in_perm, persistent=False)
            self.register_buffer(f"scatter_out_{pname}", out_perm, persistent=False)

    def _proj(self, pname, A_e, B_e, t):
        r, m1, n1 = A_e.shape
        m2, n2 = B_e.shape[1], B_e.shape[2]
        d_out = m1 * m2
        N = t.shape[0]
        pin = getattr(self, f"perm_in_{pname}")[:r]          # (r, d_in)
        pout = getattr(self, f"scatter_out_{pname}")[:r]     # (r, d_out)
        # x_g[r] = x[pin[r]]; then zero-materialization contraction per rank.
        xg = t[:, pin].permute(1, 0, 2).reshape(r, N, n1, n2)
        y = torch.matmul(A_e.unsqueeze(1), xg)               # (r, N, m1, n2)
        y = torch.matmul(y, B_e.unsqueeze(1).transpose(-1, -2))
        y = y.reshape(r, N, d_out).permute(1, 0, 2).reshape(N, r * d_out)
        idx = pout.reshape(1, r * d_out).expand(N, -1)
        out = torch.zeros(N, d_out, dtype=y.dtype, device=y.device)
        return out.scatter_add_(1, idx, y)

    def param_profile(self) -> Dict[str, float]:
        prof = super().param_profile()
        prof["total_ffn_params"] = prof["kronecker_ffn_params"]
        return prof


class ScaledKroneckerMoEMLP(CalibratedKroneckerMoEMLP):
    """Calibrated Kronecker core with learnable per-projection output scales.

    A lightweight ReZero/LayerScale-style conditioning knob: one scalar per
    SwiGLU projection, initialized at 1.0, rescales the branch output while
    leaving the factor geometry unchanged.
    """

    lineage = "V4-projection-output-scale"

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_experts: int = 8,
        rank: int = 2,
        r_shared: int = 1,
        top_k: int = 2,
        renorm_weights: bool = True,
        jitter: float = 0.0,
    ):
        super().__init__(
            d_model, d_ff, n_experts=n_experts, rank=rank,
            r_shared=r_shared, top_k=top_k,
            renorm_weights=renorm_weights, jitter=jitter,
        )
        self.proj_scale = nn.ParameterDict(
            {p: nn.Parameter(torch.ones(1)) for p in _PROJECTIONS})

    def _proj(self, pname, A_e, B_e, t):
        return super()._proj(pname, A_e, B_e, t) * self.proj_scale[pname]

    def param_profile(self) -> Dict[str, float]:
        prof = super().param_profile()
        n_scales = len(self.proj_scale)
        prof["output_scale_params"] = n_scales
        prof["total_ffn_params"] = prof["kronecker_ffn_params"] + n_scales
        return prof

    def telemetry(self) -> Dict[str, float]:
        t = super().telemetry()
        for p in _PROJECTIONS:
            t[f"proj_scale_{p}"] = round(float(self.proj_scale[p].detach()), 6)
        return t


__all__ = [
    "HybridKroneckerMoEMLP",
    "ResidualKroneckerMoEMLP",
    "MonarchKroneckerMoEMLP",
    "ScaledKroneckerMoEMLP",
]
