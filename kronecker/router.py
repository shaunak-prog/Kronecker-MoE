"""Top-k router + auxiliary load-balancing loss (Switch/Mixtral style).

Router math runs in FP32 even when activations are BF16: low-precision
logits cause tie/jitter problems in Top-K selection and bias updates.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F


class Gating(NamedTuple):
    weights: torch.Tensor  # (N, k) float32, per-selected-expert mix weights
    ids: torch.Tensor      # (N, k) int64 expert ids
    probs: torch.Tensor    # (N, E) float32 softmax over all experts
    mask: torch.Tensor     # (N, E) float32 one-hot-ish selection mask
    logits: torch.Tensor   # (N, E) float32 raw logits


def topk_gating(
    logits: torch.Tensor,
    k: int,
    renorm: bool = True,
    jitter: float = 0.0,
    generator: torch.Generator | None = None,
) -> Gating:
    """Softmax -> Top-k. ``jitter>0`` adds uniform noise to logits (load
    balancing during early training, as in Switch)."""
    if jitter > 0.0:
        # Switch-Transformer style: MULTIPLICATIVE noise, so routing stays
        # signal-proportional instead of being swamped when logits are small.
        logits = logits * torch.empty_like(logits).uniform_(
            1.0 - jitter, 1.0 + jitter, generator=generator
        )
    probs = F.softmax(logits.float(), dim=-1)
    top_w, top_i = probs.topk(k, dim=-1)
    if renorm:
        weights = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    else:
        weights = top_w
    mask = torch.zeros_like(probs).scatter_(1, top_i, 1.0)
    return Gating(weights=weights, ids=top_i, probs=probs, mask=mask, logits=logits)


def load_balance_loss(probs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Switch-Transformer aux loss: ``E * sum_e f_e * P_e``.

    ``f_e`` = fraction of tokens routed to e, ``P_e`` = mean router prob for e.
    Minimum (perfectly balanced) value is 1.0; collapse onto one expert pushes
    it toward ``E``.
    """
    E = probs.shape[-1]
    f = mask.mean(dim=0)
    P = probs.mean(dim=0)
    return E * (f * P).sum()


def routing_entropy(probs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean entropy over the *selected* expert distribution per token — a cheap
    collapse detector (log(E) = uniform, 0 = total collapse)."""
    sel = mask * probs
    sel = sel / sel.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    ent = -(sel.clamp_min(1e-12).log() * sel).sum(dim=-1)
    return ent.mean()
