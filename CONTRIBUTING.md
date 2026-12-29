# Contributing

Feedback, critiques, and PRs are the point of this repo — it's a research
prototype published as an open RFC, not a finished model.

## Ground rules

- Every claim in the README/ARCHITECTURE is backed by a runnable script or a
  test. New claims need the same (see `verify_math.py` for the pattern).
- Don't soften a negative result; add a probe that isolates it (see the
  overfit-batch birthday-paradox floor and the slot-collision attribution in
  `train_peer.py` for the style).

## Dev setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                  # 72 tests, ~2 s on CPU
python verify_math.py      # must exit 0
```

Code style: plain PyTorch idioms, type hints on public functions, comments
explain *why* (especially numerics and reshape conventions), not *what*.
The math convention section of ARCHITECTURE.md is normative for any kernel or
layout change: **row-major reshape paired with `torch.kron` block order.**

## Where help is most valuable

1. **Fused Triton forward/backward** for `y = Σ_r A_r X B_rᵀ` — tokens
   pre-sorted by expert, blocks staged in SRAM, backward recomputing `A_r X`
   instead of saving it. `kronecker/kron.py` is a pure functional core; wrap
   it in a `torch.autograd.Function` and the existing test suite is the
   correctness gate (gradcheck already runs to ~1e-15 in FP64).
2. **IsoFLOP scaling runs** (30M–500M active) against a dense-expert MoE
   baseline at equal VRAM — `train_lm.py` is the harness.
3. **Cartesian 2D routing** (independent A/B indices, `N_A×N_B` virtual
   experts) — the sliced-op equivalence exists (`kronecker_apply_sliced`);
   router + load-balancing for two index spaces needs design.
4. **GPU throughput reality check**: any wall-clock claims must come from
   `colab/prototype.ipynb` or better, not CPU timings.

## Reporting

Issues welcome for: wrong math (highest severity), layout confusion (please
say which convention you expected), flaky numbers (pin seeds: everything here
is seedable), and benchmark ideas.
