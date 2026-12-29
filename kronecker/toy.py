"""Synthetic tasks for the from-scratch trainability gates.

Gate 1 (overfit-one-batch): a 2-layer model must drive loss to ~0 on a single
fixed batch. Proves router gradients, bank gradients and asymmetric init all
flow — the cheapest possible detector for the saddle-point trap.

Gate 2 (factual recall): the model must memorize random key -> value bindings,
which stresses the routed banks' usable capacity, and telemetry must show the
router is not collapsed.
"""

from __future__ import annotations

from typing import Tuple

import torch

PAD = 0
SEP = 1
KEY_LO, KEY_HI = 2, 12       # key tokens occupy [2, 12)
VAL_LO = 12                  # value tokens start at 12

def make_overfit_batch(n_seq: int = 32, seq_len: int = 24, vocab: int = 48,
                       seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Random sequences with a UNIQUE anchor token per sequence.

    Without the anchor, two sequences that happen to share their first token
    make position-0 irreducibly ambiguous (birthday paradox: ~10 colliding
    pairs for 32 seqs over 47 tokens -> CE floor ~0.02 no matter how good the
    model is). The anchor makes every prefix unique, so loss -> 0 iff the
    model actually learns.
    """
    g = torch.Generator().manual_seed(seed)
    assert vocab >= n_seq + 3, "need room for one anchor token per sequence"
    ids = torch.randint(3, vocab, (n_seq, seq_len), generator=g)
    ids[:, 0] = torch.arange(2, 2 + n_seq)
    return ids[:, :-1].contiguous(), ids[:, 1:].contiguous()


def make_fact_task(n_facts: int = 48, val_len: int = 3, n_val_tokens: int = 40,
                   seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Sequences ``[k1, k2, SEP, v1, v2, v3]``; loss only on the value span."""
    g = torch.Generator().manual_seed(seed)
    k1 = torch.randint(KEY_LO, KEY_HI, (n_facts,), generator=g)
    k2 = torch.randint(KEY_LO, KEY_HI, (n_facts,), generator=g)
    vals = torch.randint(VAL_LO, VAL_LO + n_val_tokens, (n_facts, val_len), generator=g)
    seq = torch.cat([
        k1[:, None], k2[:, None],
        torch.full((n_facts, 1), SEP, dtype=torch.long),
        vals,
    ], dim=1)

    inputs, targets = seq[:, :-1], seq[:, 1:].clone()
    # Mask every target that isn't a value token.
    is_val = targets >= VAL_LO
    targets = targets.masked_fill(~is_val, -100)
    vocab = VAL_LO + n_val_tokens
    return inputs.contiguous(), targets.contiguous(), vocab


def fact_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Top-1 accuracy over value positions only (targets == -100 elsewhere)."""
    mask = targets != -100
    if mask.sum() == 0:
        return float("nan")
    preds = logits.argmax(dim=-1)
    return (preds[mask] == targets[mask]).float().mean().item()


# ------------------------------------------------------------ V2 test task --
# NOTE: these are deliberately distinct names from the fact-task constants
# above; the domain task shares the same small vocabulary space.

DOM_TOK_LO = 2                   # domain tokens: [2, 2+n_domains)
SHARED_KEY_LO, KEY_POOL = 8, 4   # SHARED key pool used by ALL domains
DOM_VAL_LO, VALS_PER_DOM = 40, 6 # domain-i value block starts at 40+6i


def make_domain_fact_task(n_domains: int = 4, facts_per_domain: int = 4,
                          seed: int = 0):
    """Multi-domain facts with DOMAIN-AMBIGUOUS keys -- the V2 specialization
    probe.

    Sequences ``[DOM, key, v1, v2]`` where keys come from a POOL SHARED by all
    domains (the same key token appears in every domain with different
    values) and values live in domain-specific ranges. The key alone is
    uninformative, so solving the task REQUIRES the domain signal to reach
    the expert selection somewhere in the stack. (Finding reported in
    README/ARCHITECTURE §10: the tree supplies that capacity cheaply, but the
    hidden state already carries the domain, so semantic router alignment is
    not forced -- measured 25-75% consistency across seeds.)

    Returns inputs, targets (loss masked to value positions), vocab, and the
    ground-truth domain label per sequence (for routing-consistency scoring).
    """
    g = torch.Generator().manual_seed(seed)
    rows, doms = [], []
    for i in range(n_domains):
        keys = torch.randperm(KEY_POOL, generator=g)[:facts_per_domain]
        for kk in keys:
            k_tok = SHARED_KEY_LO + int(kk)
            v = torch.randint(0, VALS_PER_DOM, (2,), generator=g) \
                + DOM_VAL_LO + i * VALS_PER_DOM
            rows.append([DOM_TOK_LO + i, k_tok, int(v[0]), int(v[1])])
            doms.append(i)
    seq = torch.tensor(rows)
    inputs, targets = seq[:, :-1], seq[:, 1:].clone()
    targets = targets.masked_fill(targets < DOM_VAL_LO, -100)
    vocab = DOM_VAL_LO + n_domains * VALS_PER_DOM
    return inputs.contiguous(), targets.contiguous(), vocab, torch.tensor(doms)


def domain_routing_consistency(hier_layer, seq_shape: Tuple[int, int],
                               domains: torch.Tensor) -> float:
    """Fraction of sequences whose coarse (domain) pick — read at the first
    position of each sequence from the layer's LAST forward pass — matches the
    true domain. Direct evidence the B-level of the hierarchy specialized.

    seq_shape: (n_seq, T) of the token batch fed to the model.
    """
    n_seq, T = seq_shape
    chosen = hier_layer.last_coarse_ids.view(n_seq, T, hier_layer.top_k_domains)
    return (chosen[:, 0, 0] == domains).float().mean().item()
