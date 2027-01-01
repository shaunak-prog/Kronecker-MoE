"""Baselines for apples-to-apples comparison: same SwiGLU shape, same router,
only the expert *storage* differs.

- ``DenseSwiGLUMLP``: one plain FFN (non-MoE reference).
- ``DenseMoEMLP``: what every frontier MoE actually does — ``E`` independent
  dense expert matrices with top-k routing (Mixtral/Llama-4 style).
- ``LowRankSwiGLUMLP`` / ``LowRankMoEMLP``: low-rank dense-matrix control
  (``W = U V`` per projection, ``r_shared`` shared rank optional).  At the
  benchmark geometry (d_model=128, d_ff=352), each projection's rank-r
  factor pair costs ``r * (d_out + d_in) = 480 r`` params -- exactly the
  per-rank bank cost of the 2-factor Kronecker layer -- so matching
  ``(n_experts, rank, r_shared)`` matches stored FFN params exactly while
  using far fewer active MACs (2 r (d_in + d_out) per projection).
"""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn.functional as F
from torch import nn

from .router import load_balance_loss, routing_entropy, topk_gating


class DenseSwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class DenseMoEMLP(nn.Module):
    """Standard dense-expert MoE FFN (the thing Kronecker-MoE compresses)."""

    def __init__(self, d_model: int, d_ff: int, n_experts: int = 8, top_k: int = 2,
                 renorm_weights: bool = True, jitter: float = 0.0):
        super().__init__()
        self.d_model, self.n_experts, self.top_k = d_model, n_experts, top_k
        self.renorm_weights, self.jitter = renorm_weights, jitter
        self.experts = nn.ModuleList(
            DenseSwiGLUMLP(d_model, d_ff) for _ in range(n_experts)
        )
        self.router = nn.Linear(d_model, n_experts, bias=False)
        nn.init.normal_(self.router.weight, 0.0, 0.02)
        self.last_aux = torch.zeros(())
        self.last_entropy = torch.zeros(())
        self.last_load = torch.zeros(n_experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        xz = x.reshape(-1, self.d_model)
        g = topk_gating(self.router(xz), self.top_k,
                        renorm=self.renorm_weights,
                        jitter=self.jitter if self.training else 0.0)
        self.last_aux = load_balance_loss(g.probs, g.mask)
        self.last_entropy = routing_entropy(g.probs, g.mask)
        self.last_load = g.mask.sum(dim=0)
        y = torch.zeros_like(xz)
        for slot in range(self.top_k):
            ids_slot = g.ids[:, slot]
            for e in ids_slot.unique():
                sel = ids_slot == e
                y[sel] += g.weights[sel, slot].unsqueeze(-1) * self.experts[int(e)](xz[sel])
        return y.view(shape[:-1] + (self.d_model,))

    def param_profile(self) -> Dict[str, float]:
        per = sum(p.numel() for p in self.experts[0].parameters())
        return {
            "dense_moe_ffn_params": per * self.n_experts,
            "router_params": self.d_model * self.n_experts,
            "active_dense_moe_params_per_token": self.top_k * per,
        }

    def telemetry(self) -> Dict[str, float]:
        return {
            "aux_loss": float(self.last_aux),
            "routing_entropy": float(self.last_entropy),
            "routing_entropy_max": float(torch.log(torch.tensor(float(self.n_experts)))),
            "min_expert_load": int(self.last_load.min()),
            "max_expert_load": int(self.last_load.max()),
            "dead_experts": int((self.last_load == 0).sum()),
        }


class LowRankLinear(nn.Module):
    """Dense linear factored as ``W = U V``: U ``(d_out, r)``, V ``(r, d_in)``.

    Initialized so the effective matrix has the same entry variance as
    PyTorch's default dense ``nn.Linear`` (``1 / (3 * d_in)``):
    U ~ N(0, 1/r), V ~ N(0, 1/(3*d_in)).
    """

    def __init__(self, d_in: int, d_out: int, rank: int):
        super().__init__()
        if rank <= 0:
            raise ValueError("low-rank rank must be > 0")
        self.d_in, self.d_out, self.rank = d_in, d_out, rank
        self.U = nn.Parameter(torch.empty(d_out, rank))
        self.V = nn.Parameter(torch.empty(rank, d_in))
        nn.init.normal_(self.U, 0.0, 1.0 / math.sqrt(rank))
        nn.init.normal_(self.V, 0.0, 1.0 / math.sqrt(3.0 * d_in))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.V), self.U)


class LowRankSwiGLUMLP(nn.Module):
    """SwiGLU FFN whose shifted projections are low-rank dense matrices."""

    def __init__(self, d_model: int, d_ff: int, rank: int = 2):
        super().__init__()
        self.gate = LowRankLinear(d_model, d_ff, rank)
        self.up = LowRankLinear(d_model, d_ff, rank)
        self.down = LowRankLinear(d_ff, d_model, rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class LowRankMoEMLP(nn.Module):
    """Low-rank dense-expert MoE control with identical storage to 2f Kron.

    Same router, top-k, SwiGLU shape, and (at d_model=128, d_ff=352) exactly
    the same stored FFN param count as ``KroneckerMoEMLP`` at the same
    ``(n_experts, rank, r_shared)``.  This separates "any structured/low-rank
    compression" from "Kronecker product algebra specifically": the low-rank
    model uses much less active compute (2 r (d_in+d_out) per projection vs
    the Kronecker contraction), so Kronecker must beat it on quality to
    justify its extra arithmetic.
    """

    def __init__(self, d_model: int, d_ff: int, n_experts: int = 8,
                 top_k: int = 2, rank: int = 2, r_shared: int = 1,
                 jitter: float = 0.0):
        super().__init__()
        self.d_model, self.d_ff = d_model, d_ff
        self.n_experts, self.top_k = n_experts, top_k
        self.rank, self.r_shared, self.jitter = rank, r_shared, jitter
        self.experts = nn.ModuleList(
            LowRankSwiGLUMLP(d_model, d_ff, rank) for _ in range(n_experts)
        )
        self.shared = (LowRankSwiGLUMLP(d_model, d_ff, 1)
                       if r_shared > 0 else None)
        self.router = nn.Linear(d_model, n_experts, bias=False)
        nn.init.normal_(self.router.weight, 0.0, 0.02)
        self.last_aux = torch.zeros(())
        self.last_entropy = torch.zeros(())
        self.last_load = torch.zeros(n_experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        xz = x.reshape(-1, self.d_model)
        g = topk_gating(self.router(xz), self.top_k, renorm=True,
                        jitter=self.jitter if self.training else 0.0)
        self.last_aux = load_balance_loss(g.probs, g.mask)
        self.last_entropy = routing_entropy(g.probs, g.mask)
        self.last_load = g.mask.sum(dim=0)
        y = torch.zeros_like(xz)
        for slot in range(self.top_k):
            ids_slot = g.ids[:, slot]
            for e in ids_slot.unique():
                e = int(e)
                sel = ids_slot == e
                y[sel] += g.weights[sel, slot].unsqueeze(-1) * self.experts[e](xz[sel])
        if self.shared is not None:
            y = y + self.shared(xz)
        return y.view(shape[:-1] + (self.d_model,))

    def param_profile(self) -> Dict[str, float]:
        per_proj = self.d_model * self.rank + self.d_ff * self.rank
        # Three projections per expert; shared branch is rank 1.
        per_expert = 3 * per_proj
        shared = 3 * (self.d_model + self.d_ff) if self.r_shared > 0 else 0
        active_bank = ((self.top_k * self.rank + self.r_shared)
                       * 3 * (self.d_model + self.d_ff))
        return {
            "lowrank_ffn_params": self.n_experts * per_expert + shared
            + self.d_model * self.n_experts,
            "bank_params": self.n_experts * per_expert + shared,
            "router_params": self.d_model * self.n_experts,
            "active_lowrank_params_per_token": active_bank
            + self.d_model * self.n_experts,
            "active_lowrank_bank_per_token": active_bank,
        }

    def telemetry(self) -> Dict[str, float]:
        return {
            "aux_loss": float(self.last_aux),
            "routing_entropy": float(self.last_entropy),
            "routing_entropy_max": float(torch.log(torch.tensor(float(self.n_experts)))),
            "min_expert_load": int(self.last_load.min()),
            "max_expert_load": int(self.last_load.max()),
            "dead_experts": int((self.last_load == 0).sum()),
        }
