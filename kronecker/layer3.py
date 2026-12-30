"""Extension layers: 3-factor (V1) and hierarchical (V2) Kronecker MoE FFNs.

KEEP THE TWO LINEAGES STRAIGHT (this is the distinction the docs insist on):

  CORE — TWO-factor (``kronecker.layer.KroneckerMoEMLP``, NOT in this file):
      W_e = sum_r A_er (x) B_er              flat top-k routing over E experts
      2 blocks per rank pair; d_out = m1*m2, d_in = n1*n2.

  V1 — FLAT THREE-factor (``Kronecker3MoEMLP``):
      W_e = sum_r A_er (x) B_er (x) C_er     SAME flat top-k routing
      3 blocks per rank triple; d_out = m1*m2*m3, d_in = n1*n2*n3.
      Changes ONLY the algebra: ~10x more storage compression per rank than
      the 2-factor case, same router. A compression ablation.

  V2 — HIERARCHICAL THREE-factor (``HierarchicalKroneckerMoEMLP``):
      W_{i,j} = A (x) B_i (x) C_{i,j}        routing is a TREE:
        A  -- always-on BASE bank (shared across every expert, r_base ranks)
        B  -- 1st-level experts = DOMAINS, chosen by the coarse router
        C  -- 2nd-level experts = SPECIALISTS, chosen by a fine router whose
              candidate set is conditioned on the chosen domain i
      Same 3-factor algebra as V1, but N_B * N_C virtual experts emerge from
      N_B + N_B*N_C parameter blocks with per-domain conditional selection.

V1 and V2 share ``kronecker.kron.kronecker_apply3`` (mode-product form of the
row-major reshape identity; equivalence to nested ``torch.kron`` is pinned in
``tests/test_math3.py``).
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from torch import nn

from .dims import kron_triple, profile, profile_hier, swiglu_shapes
from .init import init_kron_triple
from .kron import kronecker_apply3
from .router import load_balance_loss, topk_gating

_PROJECTIONS = ("gate", "up", "down")


def _apply3(A: torch.Tensor, B: torch.Tensor, C: torch.Tensor,
            x: torch.Tensor, n2: int, n3: int) -> torch.Tensor:
    """kronecker_apply3 with rank broadcasting: 2-D B/C (rank-1) are expanded
    to A's rank so ``sum_t A_t (x) B (x) C`` works for either form."""
    r = A.shape[0]
    if B.ndim == 2:
        B = B.unsqueeze(0).expand(r, -1, -1)
    if C.ndim == 2:
        C = C.unsqueeze(0).expand(r, -1, -1)
    return kronecker_apply3(A, B, C, x, n2, n3)


class _SwiGLU3Mixin:
    """Shared SwiGLU plumbing for the two 3-factor layers. Expects
    self._n2/_n3 maps and bank dicts keyed by projection name."""

    def _swiglu3(self, A: Dict, B: Dict, C: Dict, x: torch.Tensor) -> torch.Tensor:
        g = _apply3(A["gate"], B["gate"], C["gate"], x, self._n2["gate"], self._n3["gate"])
        u = _apply3(A["up"], B["up"], C["up"], x, self._n2["up"], self._n3["up"])
        h = F.silu(g) * u
        return _apply3(A["down"], B["down"], C["down"], h,
                       self._n2["down"], self._n3["down"])

    def _add_banks(self, name: str, leading_A: tuple, leading_B: tuple,
                   leading_C: tuple, init: str) -> None:
        for pname, s in swiglu_shapes(self.d_model, self.d_ff).items():
            (m1, n1), (m2, n2), (m3, n3) = kron_triple(s.d_out, s.d_in)
            self._n2[pname], self._n3[pname] = n2, n3
            self.A[name(pname)] = nn.Parameter(torch.empty(*leading_A, m1, n1))
            self.B[name(pname)] = nn.Parameter(torch.empty(*leading_B, m2, n2))
            self.C[name(pname)] = nn.Parameter(torch.empty(*leading_C, m3, n3))
            init_kron_triple(self.A[name(pname)], self.B[name(pname)],
                             self.C[name(pname)], mode=init)


# --------------------------------------------------------------------- V1 --


class Kronecker3MoEMLP(nn.Module, _SwiGLU3Mixin):
    """V1: flat top-k MoE whose experts are sums of THREE-factor products."""

    def __init__(self, d_model: int, d_ff: int, n_experts: int = 8,
                 rank: int = 2, r_shared: int = 1, top_k: int = 2,
                 init: str = "asymmetric", jitter: float = 0.0):
        super().__init__()
        self.d_model, self.d_ff = d_model, d_ff
        self.n_experts, self.rank, self.r_shared = n_experts, rank, r_shared
        self.top_k, self.jitter = top_k, jitter
        self.A, self.B, self.C = (nn.ParameterDict(), nn.ParameterDict(),
                                  nn.ParameterDict())
        self._n2, self._n3 = {}, {}
        L = (n_experts, rank)
        self._add_banks(lambda p: p, L, L, L, init)
        if r_shared > 0:
            self._add_banks(lambda p: p + "_shared",
                            (r_shared,), (1,), (1,), init)
        self.router = nn.Linear(d_model, n_experts, bias=False)
        nn.init.normal_(self.router.weight, 0.0, 0.02)
        self.last_aux = torch.zeros(())
        self.last_entropy = torch.zeros(())
        self.last_load = torch.zeros(n_experts)

    def _expert(self, e: int, x: torch.Tensor) -> torch.Tensor:
        A = {p: self.A[p][e] for p in _PROJECTIONS}
        B = {p: self.B[p][e] for p in _PROJECTIONS}
        C = {p: self.C[p][e] for p in _PROJECTIONS}
        return self._swiglu3(A, B, C, x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        xz = x.reshape(-1, self.d_model)
        g = topk_gating(self.router(xz), self.top_k,
                        jitter=self.jitter if self.training else 0.0)
        self.last_aux = load_balance_loss(g.probs, g.mask)
        self.last_entropy = -(
            g.probs * g.probs.clamp_min(1e-12).log()).sum(-1).mean()
        self.last_load = g.mask.sum(dim=0)
        y = torch.zeros(xz.shape[0], self.d_model, dtype=xz.dtype, device=xz.device)
        for slot in range(self.top_k):
            ids_slot = g.ids[:, slot]
            for e in ids_slot.unique():
                sel = ids_slot == e
                y[sel] += g.weights[sel, slot].unsqueeze(-1) * self._expert(int(e), xz[sel])
        if self.r_shared > 0:
            A = {p: self.A[p + "_shared"] for p in _PROJECTIONS}
            B = {p: self.B[p + "_shared"] for p in _PROJECTIONS}
            C = {p: self.C[p + "_shared"] for p in _PROJECTIONS}
            y = y + self._swiglu3(A, B, C, xz)
        return y.view(shape[:-1] + (self.d_model,))

    def param_profile(self) -> Dict[str, float]:
        return profile(self.d_model, self.d_ff, self.n_experts, self.rank,
                       self.r_shared, self.top_k, factors=3)

    def telemetry(self) -> Dict[str, float]:
        return {"aux_loss": float(self.last_aux),
                "routing_entropy": float(self.last_entropy),
                "routing_entropy_max": float(torch.log(torch.tensor(float(self.n_experts)))),
                "dead_experts": int((self.last_load == 0).sum())}


# --------------------------------------------------------------------- V2 --


class HierarchicalKroneckerMoEMLP(nn.Module, _SwiGLU3Mixin):
    """V2: A (base, always-on) (x) B (domain, coarse router) (x) C (specialist,
    fine router conditioned on the domain). ``n_domains * n_specialists``
    virtual experts from ``n_domains + n_domains*n_specialists`` blocks."""

    def __init__(self, d_model: int, d_ff: int, n_domains: int = 4,
                 n_specialists: int = 4, r_base: int = 1, top_k_domains: int = 1,
                 top_k_specialists: int = 2, init: str = "asymmetric",
                 jitter: float = 0.0):
        super().__init__()
        self.d_model, self.d_ff = d_model, d_ff
        self.n_domains, self.n_specialists = n_domains, n_specialists
        self.r_base, self.top_k_domains, self.top_k_specialists = (
            r_base, top_k_domains, top_k_specialists)
        self.jitter = jitter
        self.A, self.B, self.C = (nn.ParameterDict(), nn.ParameterDict(),
                                  nn.ParameterDict())
        self._n2, self._n3 = {}, {}
        # A: (r_base, m1, n1) shared base; B: (N_D, m2, n2) domains;
        # C: (N_D, N_S, m3, n3) per-domain specialists.
        self._add_banks(lambda p: p, (r_base,), (self.n_domains,),
                        (self.n_domains, self.n_specialists), init)
        self.coarse = nn.Linear(d_model, n_domains, bias=False)
        nn.init.normal_(self.coarse.weight, 0.0, 0.02)
        # fine router is PER-DOMAIN: (d_model, n_domains, n_specialists)
        self.fine = nn.Parameter(torch.randn(d_model, n_domains, n_specialists) * 0.02)
        self.last_aux_coarse = torch.zeros(())
        self.last_aux_fine = torch.zeros(())
        self.last_entropy = torch.zeros(())
        self.last_domain_load = torch.zeros(n_domains)
        self.last_specialist_load = torch.zeros(n_domains, n_specialists)

    # ------------------------------------------------------------------ fwd

    def _virtual_expert(self, i: int, j: int, x: torch.Tensor) -> torch.Tensor:
        A = {p: self.A[p] for p in _PROJECTIONS}
        B = {p: self.B[p][i] for p in _PROJECTIONS}       # rank-1 (m2, n2)
        C = {p: self.C[p][i, j] for p in _PROJECTIONS}    # rank-1 (m3, n3)
        return self._swiglu3(A, B, C, x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        xz = x.reshape(-1, self.d_model)
        N = xz.shape[0]
        y = torch.zeros(N, self.d_model, dtype=xz.dtype, device=xz.device)
        # Allocate telemetry on the activation's device: a plain CPU tensor
        # would break the in-place `+=` below the moment the layer runs on CUDA.
        self.last_specialist_load = torch.zeros(
            self.n_domains, self.n_specialists, device=xz.device)

        cg = topk_gating(self.coarse(xz), self.top_k_domains,
                         jitter=self.jitter if self.training else 0.0)
        self.last_aux_coarse = load_balance_loss(cg.probs, cg.mask)
        self.last_domain_load = cg.mask.sum(dim=0)
        self.last_coarse_ids = cg.ids
        self.last_entropy = -(
            cg.probs * cg.probs.clamp_min(1e-12).log()).sum(-1).mean()

        fine_logits = torch.einsum("nd,dbc->nbc", xz.float(), self.fine)
        fine_probs = F.softmax(fine_logits, dim=-1)   # per (token, domain)
        aux_fine_terms, aux_fine_counts = [], []

        for slot in range(self.top_k_domains):
            dom = cg.ids[:, slot]
            for i in dom.unique():
                i = int(i)
                tok = (dom == i).nonzero(as_tuple=True)[0]
                sub = fine_probs[tok, i, :]           # (N_i, n_specialists)
                topv, topj = sub.topk(self.top_k_specialists, dim=-1)
                wj = topv / topv.sum(-1, keepdim=True).clamp_min(1e-9)
                w = cg.weights[tok, slot].unsqueeze(-1) * wj   # (N_i, kC)

                fmask = torch.zeros_like(sub).scatter_(1, topj, 1.0)
                f, P = fmask.mean(dim=0), sub.mean(dim=0)
                aux_fine_terms.append(self.n_specialists * (f * P).sum())
                aux_fine_counts.append(fmask.shape[0])
                self.last_specialist_load[i] += fmask.sum(dim=0)

                virtual = i * self.n_specialists + topj.reshape(-1)
                gidx = tok.unsqueeze(1).expand_as(topj).reshape(-1)
                wflat = w.reshape(-1)
                for v in virtual.unique():
                    v = int(v)
                    sel = virtual == v
                    d_i, s_j = divmod(v, self.n_specialists)
                    out = self._virtual_expert(d_i, s_j, xz[gidx[sel]])
                    y[gidx[sel]] += wflat[sel].unsqueeze(-1) * out

        if aux_fine_terms:
            # weight each domain's balance term by its token share
            wts = torch.tensor([float(c) for c in aux_fine_counts],
                               device=xz.device, dtype=torch.float32) / float(N)
            self.last_aux_fine = (torch.stack(aux_fine_terms) * wts).sum()
        else:
            self.last_aux_fine = torch.zeros((), device=xz.device)
        # alias so MiniLM's generic aux collection works for this layer too
        # (sum of both levels' Switch losses, each normalized to ~1 when balanced)
        self.last_aux = self.last_aux_coarse + self.last_aux_fine
        return y.view(shape[:-1] + (self.d_model,))

    # ------------------------------------------------------------ telemetry

    def aux_loss(self) -> torch.Tensor:
        return self.last_aux_coarse + self.last_aux_fine

    def param_profile(self) -> Dict[str, float]:
        return profile_hier(self.d_model, self.d_ff, self.n_domains,
                            self.n_specialists, self.r_base,
                            self.top_k_specialists)

    def telemetry(self) -> Dict[str, float]:
        load = self.last_specialist_load
        p = load / load.sum(1, keepdim=True).clamp_min(1.0)
        ent = -(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum(-1)
        occupied = load.sum(1) > 0
        return {
            "aux_loss": float(self.aux_loss()),
            "aux_coarse": float(self.last_aux_coarse),
            "aux_fine": float(self.last_aux_fine),
            "dead_specialists": int((load.sum(0) == 0).sum()),
            "empty_domains": int((self.last_domain_load == 0).sum()),
            "specialist_entropy_mean": float(ent[occupied].mean())
            if occupied.any() else 0.0,
            # --- standard contract shared with the 2-factor / V1 layers, so the
            # generic logging in train_toy.py / bench.py works for every backend
            "routing_entropy": float(self.last_entropy),
            "routing_entropy_max": float(torch.log(torch.tensor(float(self.n_domains)))),
            "dead_experts": int((load == 0).sum()),
        }
