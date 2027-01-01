"""V3 — Calibrated asymmetric init lineage (next after V2 hierarchical).

The earlier lineages changed the *algebra* or the *routing*:

  CORE  (V0)  W_e = sum_r A_r (x) B_r        flat top-k routing
  V1          W_e = sum_r A_r (x) B_r (x) C_r flat top-k routing
  V2          W_{i,j} = A (x) B_i (x) C_{i,j} tree routing (domain -> specialist)

V3 keeps the CORE two-factor algebra and flat routing, and changes the
*initialization* to the calibrated asymmetric scheme from ``init.py``:

  A ~ N(0, 1/sqrt(n1))
  B ~ N(0, 1/sqrt(3 * rank * n2))     =>  Var(W_ij) = 1/(3 * n1 * n2)

which matches PyTorch ``nn.Linear``'s default dense init variance.  The
factors are still asymmetric (B is not tiny), so the bilinear saddle is
broken, while the initial residual branch has dense-like scale instead of
starting ~100x too small and spending early optimization steps growing B.

The implementation subclasses ``KroneckerMoEMLP`` so the forward math,
routing, and parameter counts are identical to CORE; the only deliberate
change is init.  Extra telemetry records the fixed initial effective product
RMS and current bank/product RMSs so slow-learning probes can see whether the
factors are moving.
"""

from __future__ import annotations

import math
from typing import Dict

import torch

from .layer import _PROJECTIONS, KroneckerMoEMLP


class CalibratedKroneckerMoEMLP(KroneckerMoEMLP):
    """V3: two-factor Kronecker-MoE with calibrated asymmetric init."""

    lineage = "V3-calibrated-asymmetric-init"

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
            r_shared=r_shared, top_k=top_k, init="calibrated",
            renorm_weights=renorm_weights, jitter=jitter,
        )
        self._init_effective_product_rms = self._effective_stats()[
            "effective_product_rms"]

    def _effective_stats(self) -> Dict[str, float]:
        """RMS of bank factors and of the implied effective product W.

        For a random independent pair, ``RMS(W_e) ~ sqrt(rank) * RMS(A) *
        RMS(B)``.  Averaged over gate/up/down projections for routed and
        shared banks; used only for diagnostics/telemetry.
        """
        a_sq, b_sq = [], []
        routed_rms, shared_rms = [], []
        with torch.no_grad():
            for p in _PROJECTIONS:
                A = self.A[p].detach()
                B = self.B[p].detach()
                ra = A.pow(2).mean().sqrt().item()
                rb = B.pow(2).mean().sqrt().item()
                a_sq.append(ra)
                b_sq.append(rb)
                routed_rms.append(math.sqrt(self.rank) * ra * rb)
                if self.r_shared > 0:
                    As = self.A[p + "_shared"].detach()
                    Bs = self.B[p + "_shared"].detach()
                    rs = (math.sqrt(self.r_shared)
                          * As.pow(2).mean().sqrt().item()
                          * Bs.pow(2).mean().sqrt().item())
                    shared_rms.append(rs)
        out = {
            "bank_A_rms": sum(a_sq) / len(a_sq),
            "bank_B_rms": sum(b_sq) / len(b_sq),
            "routed_effective_product_rms": sum(routed_rms) / len(routed_rms),
        }
        if shared_rms:
            out["shared_effective_product_rms"] = (
                sum(shared_rms) / len(shared_rms))
        out["effective_product_rms"] = out["routed_effective_product_rms"]
        return out

    def telemetry(self) -> Dict[str, float]:
        t = super().telemetry()
        stats = self._effective_stats()
        t.update({
            "bank_A_rms": round(float(stats["bank_A_rms"]), 6),
            "bank_B_rms": round(float(stats["bank_B_rms"]), 6),
            "effective_product_rms": round(
                float(stats["effective_product_rms"]), 6),
            "init_effective_product_rms": round(
                float(self._init_effective_product_rms), 6),
        })
        return t
