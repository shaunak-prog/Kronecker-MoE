"""A deliberately tiny decoder-only Transformer used to prove the Kronecker
MoE FFN can train end-to-end. Swap FFN backends with ``ffn=`` to benchmark:

    "kronecker"       -> KroneckerMoEMLP            (CORE: 2-factor banks)
    "kronecker3"      -> Kronecker3MoEMLP           (V1: flat 3-factor)
    "kronecker-hier"  -> HierarchicalKroneckerMoEMLP (V2: A base, B domain,
                                                      C conditioned specialist)
    "kronecker-cal"   -> CalibratedKroneckerMoEMLP  (V3: 2-factor + calibrated
                                                      asymmetric init)
    "kronecker-hybrid" -> HybridKroneckerMoEMLP (V4: + dense shared branch)
    "kronecker-res"    -> ResidualKroneckerMoEMLP (V4: + low-rank residual)
    "kronecker-monarch" -> MonarchKroneckerMoEMLP (V4: permuted Kronecker)
    "kronecker-scale"  -> ScaledKroneckerMoEMLP (V4: per-projection scale)
    "lowrank-moe"     -> LowRankMoEMLP   (iso-storage low-rank dense control)
    "dense-moe"       -> DenseMoEMLP     (Mixtral-style baseline)
    "dense"           -> DenseSwiGLUMLP  (non-MoE reference)

Attention is plain causal multi-head (SDPA); the contribution under test is
entirely in the FFN.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return self.weight * (x * scale)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape

        def split_heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        q, k, v = self.qkv(x).split(self.d_model, dim=-1)
        o = F.scaled_dot_product_attention(
            split_heads(q), split_heads(k), split_heads(v), is_causal=True
        )
        return self.out(o.transpose(1, 2).reshape(B, T, -1))


def _make_ffn(kind: str, d_model: int, d_ff: int, ffn_kwargs: Optional[Dict]) -> nn.Module:
    kw = dict(ffn_kwargs or {})
    if kind == "kronecker":
        from .layer import KroneckerMoEMLP
        return KroneckerMoEMLP(d_model, d_ff, **kw)
    if kind == "kronecker3":
        from .layer3 import Kronecker3MoEMLP
        return Kronecker3MoEMLP(d_model, d_ff, **kw)
    if kind == "kronecker-hier":
        from .layer3 import HierarchicalKroneckerMoEMLP
        return HierarchicalKroneckerMoEMLP(d_model, d_ff, **kw)
    if kind == "kronecker-cal":
        from .layer4 import CalibratedKroneckerMoEMLP
        return CalibratedKroneckerMoEMLP(d_model, d_ff, **kw)
    if kind == "kronecker-hybrid":
        from .variants import HybridKroneckerMoEMLP
        return HybridKroneckerMoEMLP(d_model, d_ff, **kw)
    if kind == "kronecker-res":
        from .variants import ResidualKroneckerMoEMLP
        return ResidualKroneckerMoEMLP(d_model, d_ff, **kw)
    if kind == "kronecker-monarch":
        from .variants import MonarchKroneckerMoEMLP
        return MonarchKroneckerMoEMLP(d_model, d_ff, **kw)
    if kind == "kronecker-scale":
        from .variants import ScaledKroneckerMoEMLP
        return ScaledKroneckerMoEMLP(d_model, d_ff, **kw)
    if kind == "lowrank-moe":
        from .baselines import LowRankMoEMLP
        return LowRankMoEMLP(d_model, d_ff, **kw)
    if kind == "dense-moe":
        from .baselines import DenseMoEMLP
        return DenseMoEMLP(d_model, d_ff, **kw)
    if kind == "dense":
        from .baselines import DenseSwiGLUMLP
        return DenseSwiGLUMLP(d_model, d_ff)
    raise ValueError(f"unknown ffn kind: {kind}")


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int,
                 ffn: str, ffn_kwargs: Optional[Dict]):
        super().__init__()
        self.norm_attn = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.norm_ffn = RMSNorm(d_model)
        self.ffn = _make_ffn(ffn, d_model, d_ff, ffn_kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm_attn(x))
        return x + self.ffn(self.norm_ffn(x))


class MiniLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 128,
        ffn: str = "kronecker",
        ffn_kwargs: Optional[Dict] = None,
        aux_alpha: float = 0.01,
    ):
        super().__init__()
        self.aux_alpha = aux_alpha
        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)
        self.pos = nn.Parameter(torch.randn(1, 512, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            Block(d_model, n_heads, d_ff, ffn, ffn_kwargs) for _ in range(n_layers)
        )
        self.final_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.embed.weight  # tied embeddings

    def forward(self, ids: torch.Tensor,
                targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x = self.embed(ids) + self.pos[:, : ids.shape[1]]
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.final_norm(x))
        losses: Dict[str, torch.Tensor] = {}
        if targets is not None:
            losses["ce"] = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                ignore_index=-100,
            )
            aux_terms = [
                b.ffn.last_aux for b in self.blocks
                if hasattr(b.ffn, "last_aux")
            ]
            losses["aux"] = (sum(aux_terms) / max(1, len(aux_terms))
                             if aux_terms else torch.zeros((), device=logits.device))
            losses["total"] = losses["ce"] + self.aux_alpha * losses["aux"]
        return logits, losses

    def telemetry(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for i, b in enumerate(self.blocks):
            if hasattr(b.ffn, "telemetry"):
                for k, v in b.ffn.telemetry().items():
                    out[f"block{i}_{k}"] = v
        return out

    def num_params(self, trainables_only: bool = True) -> int:
        return sum(
            p.numel() for p in self.parameters()
            if (not trainables_only or p.requires_grad)
        )
