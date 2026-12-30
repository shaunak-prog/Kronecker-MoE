"""Baselines for apples-to-apples comparison: same SwiGLU shape, same router,
only the expert *storage* differs.

- ``DenseSwiGLUMLP``: one plain FFN (non-MoE reference).
- ``DenseMoEMLP``: what every frontier MoE actually does — ``E`` independent
  dense expert matrices with top-k routing (Mixtral/Llama-4 style).
"""

from __future__ import annotations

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
