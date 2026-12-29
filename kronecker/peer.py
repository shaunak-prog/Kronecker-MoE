"""PEER / Product-Key Memory, lite — the factual-storage half of the hybrid.

Idea (Meta's PKM / DeepMind's PEER): keep a gigantic table of tiny vectors
that lives in cheap CPU RAM, and address it with a *product* of two (or more)
independent sub-key projections. Top-k lookup touches only k rows, so gradients
are sparse (only those rows update) and retrieval is O(1) with no GEMM scan.

Multi-head compositional hashing is what keeps unrelated facts from overwriting
each other: two facts might collide in head 1, but the chance they collide in
ALL heads is ~table^-heads.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn


class ProductKeyMemory(nn.Module):
    """Top-k product-key lookup over an embedding table.

    Args:
        d_model: input/output width.
        n_keys_1, n_keys_2: sub-key grid size (table has n_keys_1*n_keys_2 rows).
        d_mem: per-slot vector width.
        top_k: number of slots fetched per token.
        trainable_table: if True, table uses sparse gradients (SparseAdam).
    """

    def __init__(self, d_model: int, n_keys_1: int = 64, n_keys_2: int = 64,
                 d_mem: int = 64, top_k: int = 4, trainable_table: bool = True):
        super().__init__()
        self.n_keys_1, self.n_keys_2, self.top_k = n_keys_1, n_keys_2, top_k
        self.proj1 = nn.Linear(d_model, n_keys_1, bias=False)
        self.proj2 = nn.Linear(d_model, n_keys_2, bias=False)
        nn.init.normal_(self.proj1.weight, 0.0, 0.5)
        nn.init.normal_(self.proj2.weight, 0.0, 0.5)
        self.table = nn.Embedding(n_keys_1 * n_keys_2, d_mem, sparse=trainable_table)
        nn.init.normal_(self.table.weight, 0.0, 1.0)
        self.table.weight.requires_grad_(trainable_table)
        self.out = nn.Linear(d_mem, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """x: (N, d_model) -> (N, d_model) retrieved/rotated content."""
        s1 = F.logsigmoid(self.proj1(x))                 # (N, n_keys_1)
        s2 = F.logsigmoid(self.proj2(x))                 # (N, n_keys_2)
        k = self.top_k
        a1, i1 = s1.topk(k, dim=-1)                      # (N, k)
        a2, i2 = s2.topk(k, dim=-1)
        idx = (i1.unsqueeze(2) * self.n_keys_2 + i2.unsqueeze(1)).reshape(x.shape[0], k * k)
        scores = (a1.unsqueeze(2) + a2.unsqueeze(1)).reshape(x.shape[0], k * k)
        top_sc, sel = scores.topk(k, dim=-1)             # keep k distinct combos
        top_sc = top_sc - top_sc.max(dim=-1, keepdim=True).values
        weights = F.softmax(top_sc, dim=-1)              # differentiable gate via scores
        flat = sel + (torch.arange(x.shape[0], device=x.device)[:, None] * (k * k))
        vals = self.table(idx.reshape(-1))[flat].view(x.shape[0], k, -1)
        y = (weights.unsqueeze(-1) * vals).sum(dim=1)
        info = {"slots": idx.gather(1, sel), "scores": top_sc, "weights": weights}
        return self.out(y), info


def hash_collisions(queries: torch.Tensor, n_heads: int, rows_per_head: int,
                    seed: int = 0) -> Dict[str, float]:
    """Count facts that share the SAME full compositional key.

    Each head hard-argmaxes an independent random projection into
    ``[0, rows_per_head)``. Returns collision counts for each head used alone
    and for the joint (all heads) key.
    """
    g = torch.Generator().manual_seed(seed)
    n_facts = queries.shape[0]
    keys = torch.empty(n_facts, n_heads, dtype=torch.long)
    for h in range(n_heads):
        W = torch.randn(queries.shape[1], rows_per_head, generator=g)
        keys[:, h] = (queries @ W).argmax(dim=-1)

    def _collisions(sub: torch.Tensor) -> int:
        """#facts that share a full key with at least one other fact."""
        _, counts = torch.unique(sub, dim=0, return_counts=True)
        return int(sub.shape[0] - counts.numel())

    report = {f"head_{h}_alone": _collisions(keys[:, h].unsqueeze(1)) for h in range(n_heads)}
    report["joint_all_heads"] = _collisions(keys)
    report["n_facts"] = n_facts
    report["joint_capacity"] = rows_per_head ** n_heads
    return report
