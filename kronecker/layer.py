"""KroneckerMoEMLP — a SwiGLU MoE FFN whose experts are Kronecker bank slices.

Instead of ``E`` dense ``(d_ff, d_model)`` matrices, the layer stores two
compact banks per projection, ``A: (E, r, m1, n1)`` and ``B: (E, r, m2, n2)``
with ``m1*m2 = d_out``, ``n1*n2 = d_in``. A routed expert's forward pass is
computed with the zero-materialization identity ``y = sum_r A_r X B_r^T``
(``kronecker.kron``), tokens are sorted-and-grouped per expert so each tiny
block is read once, and the non-linearity is applied AFTER summing over the
Kronecker rank (applying it inside the product breaks the bilinear algebra).

Always-on shared ranks (``r_shared > 0``) bypass the router, DeepSeekMoE
style, so routed slices don't waste capacity on common syntax.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from torch import nn

from .dims import kron_pair, profile, swiglu_shapes
from .init import init_kron_banks
from .kron import kronecker_apply
from .router import Gating, load_balance_loss, routing_entropy, topk_gating

_PROJECTIONS = ("gate", "up", "down")


class KroneckerMoEMLP(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_experts: int = 8,
        rank: int = 2,
        r_shared: int = 1,
        top_k: int = 2,
        init: str = "asymmetric",
        renorm_weights: bool = True,
        jitter: float = 0.0,
    ):
        super().__init__()
        self.d_model, self.d_ff = d_model, d_ff
        self.n_experts, self.rank, self.r_shared, self.top_k = (
            n_experts, rank, r_shared, top_k,
        )
        self.renorm_weights, self.jitter = renorm_weights, jitter

        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        self._n2: Dict[str, int] = {}
        shapes = swiglu_shapes(d_model, d_ff)
        for pname, s in shapes.items():
            (m1, n1), (m2, n2) = kron_pair(s.d_out, s.d_in)
            self._n2[pname] = n2
            self.A[pname] = nn.Parameter(torch.empty(n_experts, rank, m1, n1))
            self.B[pname] = nn.Parameter(torch.empty(n_experts, rank, m2, n2))
            init_kron_banks(self.A[pname], self.B[pname], mode=init)
            if r_shared > 0:
                self.A[pname + "_shared"] = nn.Parameter(torch.empty(r_shared, m1, n1))
                self.B[pname + "_shared"] = nn.Parameter(torch.empty(r_shared, m2, n2))
                init_kron_banks(
                    self.A[pname + "_shared"], self.B[pname + "_shared"], mode=init
                )

        self.router = nn.Linear(d_model, n_experts, bias=False)
        nn.init.normal_(self.router.weight, 0.0, 0.02)

        # Telemetry from the most recent forward pass.
        self.last_aux: torch.Tensor = torch.zeros(())
        self.last_entropy: torch.Tensor = torch.zeros(())
        self.last_load: torch.Tensor = torch.zeros(n_experts)

    # ------------------------------------------------------------------ apply

    def _proj(self, pname: str, A_e: torch.Tensor, B_e: torch.Tensor,
              t: torch.Tensor) -> torch.Tensor:
        return kronecker_apply(A_e, B_e, t, self._n2[pname])

    def _expert(self, A_sel, B_sel, x: torch.Tensor) -> torch.Tensor:
        a = self._proj("gate", A_sel["gate"], B_sel["gate"], x)
        u = self._proj("up", A_sel["up"], B_sel["up"], x)
        h = F.silu(a) * u
        return self._proj("down", A_sel["down"], B_sel["down"], h)

    def _expert_routed(self, e: int, x: torch.Tensor) -> torch.Tensor:
        A_sel = {p: self.A[p][e] for p in _PROJECTIONS}
        B_sel = {p: self.B[p][e] for p in _PROJECTIONS}
        return self._expert(A_sel, B_sel, x)

    def _expert_shared(self, x: torch.Tensor) -> torch.Tensor:
        A_sel = {p: self.A[p + "_shared"] for p in _PROJECTIONS}
        B_sel = {p: self.B[p + "_shared"] for p in _PROJECTIONS}
        return self._expert(A_sel, B_sel, x)

    # ---------------------------------------------------------------- forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: ``(..., d_model)`` -> same shape. Output excludes the residual."""
        shape = x.shape
        xz = x.reshape(-1, self.d_model)
        N = xz.shape[0]

        # Router jitter is a training-time load-balancing aid; eval must be
        # deterministic (otherwise validation loss carries router noise).
        g: Gating = topk_gating(
            self.router(xz), self.top_k,
            renorm=self.renorm_weights,
            jitter=self.jitter if self.training else 0.0,
        )
        self.last_aux = load_balance_loss(g.probs, g.mask)
        self.last_entropy = routing_entropy(g.probs, g.mask)
        self.last_load = g.mask.sum(dim=0)

        y = torch.zeros(N, self.d_model, dtype=xz.dtype, device=xz.device)
        # Sort-and-group: one block load per (expert, token-group). On GPU the
        # per-expert loop is replaced by grouped GEMMs / a fused Triton kernel;
        # the math below is identical either way.
        for slot in range(self.top_k):
            ids_slot = g.ids[:, slot]
            for e in ids_slot.unique():
                e = int(e)
                sel = ids_slot == e
                out_e = self._expert_routed(e, xz[sel])
                y[sel] += g.weights[sel, slot].unsqueeze(-1) * out_e
        if self.r_shared > 0:
            y = y + self._expert_shared(xz)
        return y.view(shape[:-1] + (self.d_model,))

    # ------------------------------------------------------------- accounting

    def param_profile(self) -> Dict[str, float]:
        return profile(
            self.d_model, self.d_ff, self.n_experts,
            self.rank, self.r_shared, self.top_k,
        )

    def telemetry(self) -> Dict[str, float]:
        return {
            "aux_loss": float(self.last_aux),
            "routing_entropy": float(self.last_entropy),
            "routing_entropy_max": float(torch.log(torch.tensor(float(self.n_experts)))),
            "min_expert_load": int(self.last_load.min()),
            "max_expert_load": int(self.last_load.max()),
            "dead_experts": int((self.last_load == 0).sum()),
        }
