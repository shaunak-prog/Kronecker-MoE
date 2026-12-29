#!/usr/bin/env python3
"""PEER / Product-Key memory probes, on CPU:

  Probe A -- collisions: 4096 synthetic facts, fixed 4096-row budget, hashed
  with 1 / 2 / 4 compositional heads. The notes claim multi-head hashing makes
  'catastrophic overwriting' rare; we measure it.

  Probe B -- zero-forgetting injection: train a key->value reader on 64 facts,
  then inject 16 NEW facts by training ONLY the sparse memory table. Original
  accuracy must survive untouched, new facts must be learned: the discrete-
  storage property dense weights don't have.

    python train_peer.py

Writes results/peer.md.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn

from kronecker.peer import ProductKeyMemory, hash_collisions


def probe_collisions() -> str:
    torch.manual_seed(0)
    facts = torch.randn(8192, 64)
    # Fair comparison: SAME table memory (8192 rows total), different structure.
    # Joint-key capacity is rows^heads, so compositional heads should crush
    # catastrophic overwrites at zero extra memory.
    configs = [(1, 8192), (2, 4096), (4, 2048)]
    rows = ["| heads x rows/head (memory = 8192 rows) | joint-key capacity | colliding facts |", "|---|---|---|"]
    results = []
    for h, r in configs:
        res = hash_collisions(facts, n_heads=h, rows_per_head=r)
        results.append(res)
        rows.append(f"| {h} x {r} | {r ** h:.2e} | {res['joint_all_heads']} |")
    return "\n".join(rows), results


class FactReader(nn.Module):
    def __init__(self, n_keys=24, n_values=48, d=64, grid=96):
        super().__init__()
        self.embed = nn.Embedding(n_keys, d)
        self.pkm = ProductKeyMemory(d, grid, grid, d_mem=d, top_k=4,
                                    trainable_table=True)
        self.head = nn.Linear(d, n_values, bias=False)

    def forward(self, keys):  # keys: (N, 2)
        return self.head(self.pkm(self.embed(keys).mean(1))[0])


def make_facts(n, seed):
    """Unique key-pairs per set, so facts are never self-contradictory."""
    g = torch.Generator().manual_seed(seed)
    seen, ks = set(), []
    while len(ks) < n:
        k1, k2 = int(torch.randint(0, 24, (1,), generator=g)), int(torch.randint(0, 24, (1,), generator=g))
        if (k1, k2) not in seen:
            seen.add((k1, k2))
            ks.append((k1, k2))
    k = torch.tensor(ks)
    v = torch.randint(0, 48, (n,), generator=g)
    return k, v


def probe_injection(steps_a=400, steps_b=200) -> tuple:
    torch.manual_seed(0)
    model = FactReader()
    dense_params = [p for n, p in model.named_parameters() if "table" not in n]
    opt_dense = torch.optim.Adam(dense_params, lr=3e-3)
    opt_table = torch.optim.SparseAdam([model.pkm.table.weight], lr=5e-2)

    train_k, train_v = make_facts(64, seed=1)
    held_k, held_v = make_facts(64, seed=2)          # unseen key pairs
    new_k, new_v = make_facts(16, seed=3)            # injected later

    def acc(k, v):
        with torch.no_grad():
            return (model(k).argmax(-1) == v).float().mean().item()

    def slots_of(k):
        with torch.no_grad():
            _, info = model.pkm(model.embed(k).mean(1))
            return info["slots"]

    for _ in range(steps_a):                          # Phase A
        loss = nn.functional.cross_entropy(model(train_k), train_v)
        opt_dense.zero_grad(set_to_none=True)
        opt_table.zero_grad(set_to_none=True)
        loss.backward()
        opt_dense.step(); opt_table.step()
    accA_old = acc(train_k, train_v)
    accA_held = acc(held_k, held_v)
    old_slots = slots_of(train_k)

    for _ in range(steps_b):                          # Phase B: table-only writes
        loss = nn.functional.cross_entropy(model(new_k), new_v)
        opt_table.zero_grad(set_to_none=True)         # freeze everything but the
        loss.backward()                               # sparse memory table
        opt_table.step()

    accB_new = acc(new_k, new_v)
    accB_old = acc(train_k, train_v)
    # Attribute any regression to slot overlap with injected facts:
    written = set(slots_of(new_k).reshape(-1).tolist())
    interfered = torch.tensor([bool(set(s.tolist()) & written) for s in old_slots])
    used = torch.unique(old_slots).numel()
    with torch.no_grad():
        after = model(train_k).argmax(-1)
    clean = ~interfered
    accB_clean = (after[clean] == train_v[clean]).float().mean().item()
    accB_dirty = (after[interfered] == train_v[interfered]).float().mean().item() \
        if interfered.any() else float("nan")
    rows = [
        "| metric | value |", "|---|---|",
        f"| Phase A: accuracy on 64 trained facts | {accA_old*100:.1f}% |",
        f"| Phase A: accuracy on 64 UNSEEN facts (pure hash lookup) | {accA_held*100:.1f}% |",
        f"| Phase B: accuracy on 16 injected facts | {accB_new*100:.1f}% |",
        f"| Phase B: accuracy on original facts, NO slot collision | {accB_clean*100:.1f}% |",
        f"| Phase B: accuracy on original facts WITH collision | {accB_dirty*100:.1f}% |",
        f"| original facts sharing a slot with injected facts | {int(interfered.sum())} / 64 |",
        f"| distinct table slots written by 64 facts (top-4 each) | {used} |",
    ]
    # The honest gate: injection works AND non-colliding memories are untouched.
    ok = accA_old > 0.9 and accB_new > 0.75 and accB_clean >= accA_old - 0.03
    return "\n".join(rows), ok


def main() -> None:
    table, results = probe_collisions()
    inject_rows, inject_ok = probe_injection()
    md = ["# PEER / compositional-hash probes (CPU)",
          "",
          "## Probe A: full-key collisions at FIXED MEMORY (8192 rows total)",
          "(more heads = exponentially larger joint key space, same storage;",
          "collisions should collapse toward zero)",
          "",
          table,
          "",
          f"single-head {results[0]['joint_all_heads']} collisions -> "
          f"four-head {results[-1]['joint_all_heads']} collisions",
          "",
          "## Probe B: train-then-inject (zero-forgetting readout)",
          "(Phase B writes ONLY sparse table rows; any regression must be",
          "attributable to slot collisions with the injected facts)",
          "",
          inject_rows,
          "",
          f"verdict: {'PASS' if inject_ok else 'FAIL'}"]
    out = "\n".join(md) + "\n"
    os.makedirs("results", exist_ok=True)
    with open("results/peer.md", "w") as f:
        f.write(out)
    print(out)


if __name__ == "__main__":
    main()
