# Kronecker-MoE

**Mixture-of-Experts whose experts are Kronecker-factorized parameter banks,
trained from scratch — plus two extension lineages — with every claim proven
runnable on a plain CPU.**

![Kronecker-MoE forward pass: zero materialization](assets/architecture_forward.png)

> **TL;DR** — A dense 4096×4096 expert costs 16.7M parameters. Two 64×64
> matrices store the *same shape* in 8,192 (2,048× cheaper), three 16×16
> matrices in 768 (~22,000× cheaper). We build Switch/Mixtral-style MoE FFNs
> on those banks — trained from scratch, not fitted post-hoc — and verify the
> identity, the gradients, the memory, and the trainability in
> `python verify_math.py && python train_toy.py`. No GPU required for any
> number in this README.

---

# Part 1 — The core: a TWO-factor Kronecker-MoE

## 1.1 Why this exists (the problem it attacks)

Modern MoEs (DeepSeek-V3, Qwen3, Llama-4) buy reasoning breadth with hundreds
of **dense** expert matrices: cheap to compute per token, ruinously expensive
to *store*. That's the VRAM wall — a frontier MoE cannot load on a laptop,
phone, or single consumer GPU, no matter how few FLOPs each token uses.

The 2-factor Kronecker-MoE keeps the routing economics of MoE and throws away
the storage:

- **Edge / on-device models**: thousands of routed "micro-experts" whose total
  banks fit in a few hundred MB — the same memory budget that today buys a
  1B dense model can buy a far wider expert mixture.
- **Cheaper serving of knowledge-stable domains**: syntax, code idioms, and
  procedural reasoning are *structured* transformations — exactly where
  Kronecker products stay expressive while unstructured factual memorization
  (their known weakness) is offloaded to sparse key-value memory
  ([Part 3](#part-3--the-memory-tier-peer-lite)).
- **Combinatorial specialization**: mixing A-slices with B-slices yields
  `N_A × N_B` virtual experts from `N_A + N_B` parameter blocks.
- **Where it will NOT win**: raw world-knowledge capacity vs 1T+ dense-expert
  frontier models — a structured low-capacity subspace physically cannot
  memorize millions of arbitrary facts. This repo is explicit about that
  ceiling and probes the hybrid answer.

## 1.2 The math (zero materialization)

For `A ∈ R^{m1×n1}`, `B ∈ R^{m2×n2}`, rank-`r` expert `e`:

```
W_e = Σ_r  A_er ⊗ B_er          (effective matrix: (m1·m2) × (n1·n2), NEVER built)
y   = W_e x = Σ_r  reshape_rowmajor( A_er · reshape(x) · B_erᵀ )
```

Verified **exactly** against PyTorch's own `torch.kron`:

| check (`verify_math.py`, `pytest`) | result |
|---|---|
| identity, FP64 (incl. 14336×4096, r=1..4) | max rel-err **0.0** |
| identity, FP32 | ≤ **5.5e-5** |
| BF16 factored path | within dense-BF16 quantization noise (≤3×) |
| **bank gradients vs dense-path gradients** | match to **~1e-15** |
| grouped vs per-token-sliced gather forms | ≤ **1e-14** |
| 4096×4096 expert bytes (r=4) | **67.1 MB materialized → 0.131 MB banks** |

## 1.3 Training recipe (the four things that make it learn from scratch)

Standard transformer recipes fail on Kronecker layers. All fixes are default-on:

1. **Asymmetric init** — `∇A ∝ B` and `∇B ∝ A`; both-banks-tiny noise starts
   every product-gradient at ~0.02² (saddle paralysis). LoRA-style A
   (Xavier-scale) / B (1e-3) lifts step-0 ∇B by **13.8×** — deterministic
   across seeds, asserted in `tests/test_layer.py`.
2. **FP32 top-k router + Switch aux loss** (+ multiplicative jitter), always-on
   shared ranks bypassing the router.
3. **Nonlinearity placement** — SiLU·up acts on the flattened rank-summed
   vector, never inside the product (breaks bilinear algebra).
4. **AdamW, reduced weight decay (0.02), clip 1.0** — λ‖A‖²+λ‖B‖²
   over-shrinks the product; coupled bilinear gradients spike.

## 1.4 Trainability gates — same code path any reader can run (~2 min, CPU)

| gate (`train_toy.py`) | config | result |
|---|---|---|
| Overfit ONE batch (32×23 random tokens) | 2-layer MiniLM, d=64, E=8, r=2, top-2 | CE **0.0021** |
| Memorize 48 key→value facts | same | **94.4%**, 0 dead experts |

Design-level compression (`bench.py`, FFN experts only):

| config | dense-MoE FFN | Kron FFN (2-factor) | compression |
|---|---|---|---|
| toy128 (d=128, ff=352, E=8, r=2) | 1.08M | 0.026M | 44× |
| llama-like (4096×14336, E=64, r=4) | 11,274M | 12.2M | **941×** |

Trainability **parity** at 300 steps on the overfit task:

| backend | FFN params | CE |
|---|---|---|
| Kronecker-MoE 2-factor | **20.6K** | 0.0061 |
| Dense-expert MoE (Mixtral-style) | 394.2K | 0.0059 |

---

# Part 2 — Extension lineages: THREE-factor Kronecker

Both extensions use the same algebra (`Σ_r A⊗B⊗C`, a multilinear mode-product
`Y = X ×₁A ×₂B ×₃C`, pinned against nested `torch.kron` to FP64 exactness) —
they differ in **routing**, and the repo keeps the lineages strictly separate:

| | algebra | routing | blocks per rank |
|---|---|---|---|
| CORE | Σ_r A⊗B | flat top-k over E | 2 |
| **V1 — flat 3-factor** | Σ_r A⊗B⊗C | flat top-k over E *(unchanged)* | 3 |
| **V2 — hierarchical** | A⊗B_i⊗C_{i,j} | **tree**: domain, then conditioned specialist | 3, shared A |

## 2.1 V1: `Kronecker3MoEMLP` — the compression ablation

4096 = 16³, so a llama-like expert becomes **three 16×16 matrices = 768
params** per rank (~21,845× vs the 16.7M matrix; ~10.7× beyond 2-factor).
Measured end-to-end:

| backend (d=128 mini-LM) | FFN params | fwd+bwd | overfit CE @300 |
|---|---|---|---|
| 2-factor CORE | 0.051M | 81 ms | 0.0061 |
| **V1 flat 3-factor** | **0.016M** | 114 ms | **0.0076** |
| dense-MoE | 2.165M | 47 ms | 0.0059 |

Design tables (llama-like): 2-factor 12.2M → **V1 1.21M** → vs 11,274M
dense-MoE = **11,887× compression**. Caveats measured too: the triple product
shrinks step-0 gradient scale much further (asymmetric init buys ~6 orders of
magnitude — see `tests/test_layer3.py`), and the smaller 16×16 blocks are
even less hardware-friendly. V1 is a *storage/expressivity knob*, and the
iso-parameter loss-vs-rank sweep (Phase R, `ROADMAP.md`) decides where it
pays.

## 2.2 V2: `HierarchicalKroneckerMoEMLP` — combinatorial specialization

Your intuition, formalized: **A is the base** (always-on shared bank — the
"commonsense substrate"), **B is the 1st-level expert** (coarse router picks a
*domain*), **C is the 2nd-level expert** (fine router picks a *specialist*,
and its candidate set is conditioned on the chosen domain):

```
W_{i,j} = (Σ_t A_t) ⊗ B_i ⊗ C_{i,j}        weight = p_B(i) · p_C(j|i)
```

- **1024 virtual experts from 1057 parameter blocks** at llama-like shapes =
  **111,582× storage compression** vs a 1024-dense-expert MoE (`bench.py`).
- Dual auxiliary losses: Switch balance on B + *within-domain* balance on C.
- Trainable end-to-end on the same gates: CE 0.0098 @ 12.1K FFN params; 100%
  on cross-domain-ambiguous key→value facts (the task where the same key
  token maps to different values in different domains).
- **Honest finding**: with the *tree* available, the coarse tier still need
  not align with semantic labels — measured domain-routing consistency ranges
  **25–75% across seeds** while task accuracy stays 100%. Contextualized
  hidden states let any partition solve the task, so utility alone does not
  force semantics (a known MoE-community observation, now reproducible here
  in 40 seconds: `train_toy.py --ffn kronecker-hier --task domainfacts`).
  Hierarchy buys *capacity organization*, not guaranteed interpretability.

## 2.3 How to run all lineages

```bash
python train_toy.py                                        # CORE 2-factor (default)
python train_toy.py --ffn kronecker3                       # V1 flat 3-factor
python train_toy.py --ffn kronecker-hier --task domainfacts  # V2 hierarchy
python bench.py --with-train                               # all tables above
```

---

# Part 3 — The memory tier (PEER-lite)

The hybrid answer to the memorization ceiling, probed on CPU (`train_peer.py`):

Compositional hashing, **fixed 8,192-row budget**, 8,192 facts:

| key structure | joint capacity | colliding facts |
|---|---|---|
| 1 head × 8192 | 8.2e3 | 4,545 |
| 2 heads × 4096 | 1.7e7 | 44 |
| 4 heads × 2048 | 1.8e13 | **0** |

Zero-forgetting injection (train 64 facts, inject 16 with table-only sparse writes):
injected facts **100%** learned; non-colliding originals **95.1% — untouched**;
all regression attributed to facts sharing a slot with an injection. That
attribution *is* the argument for compositional keys.

## Honest limitations

- **No wall-clock win yet, anywhere.** FFN forward at d=128: 2-factor 19ms,
  V1 36ms, V2 36ms vs dense-moe 9ms (CPU). Tiny chained bmm's waste BLAS and
  Tensor Cores alike; the fused Triton kernel (ROADMAP phase 6) is the
  unlock, and it requires CUDA — that's why it's not here.
- **Toy scale.** 0.25–0.8M params total; isoFLOP scaling studies pending
  (ROADMAP phase 4).
- **Deeper factorization = harder optimization.** 3-factor products shrink
  early gradients by orders of magnitude (measured); asymmetric init is
  mandatory, and rank allocation matters — sweeps queued in ROADMAP phase R.
- The overfit gate needed unique sequence anchors; naive random batches carry
  an irreducible ~0.02 CE floor (birthday paradox) — documented because every
  reimplementation will hit it.

## Prior art (read before filing "this exists")

- **Kronecker-in-ML, PEFT lineage**: MoKA ([2508.03527](https://arxiv.org/abs/2508.03527)),
  AdaKron/MAdaKron, Kron-LoRA, CDKA — adapters on frozen models. Here the
  banks **are** the experts, trained from scratch.
- **MoE compression**: MoBE ([inclusionAI](https://github.com/inclusionAI/MoBE)) —
  post-hoc basis-factorization of trained checkpoints.
- **MoE structure**: Switch/Mixtral (flat top-k dense experts), DeepSeekMoE
  (fine-grained + shared), aux-loss-free balancing.
- **Hierarchical routing** (V2 adjacency): Root Networks' dependent-experts,
  TC-MoE, CMoE — dense experts under a tree; V2's novelty is the tree over
  *Kronecker factors*.
- **Sparse memory**: Meta PKM, DeepMind PEER — V2-lite here (`peer.py`).

## Repo map

```
kronecker/
  kron.py         zero-materialization ops: 2-factor + 3-factor (kronecker_apply3)
  dims.py         kron_pair / kron_triple / factor_triple + profile(_hier)
  init.py         asymmetric init, pairs and triples
  router.py       FP32 top-k + Switch aux + entropy telemetry
  layer.py        KroneckerMoEMLP          — CORE, 2-factor
  layer3.py       Kronecker3MoEMLP         — V1, flat 3-factor
                  HierarchicalKroneckerMoEMLP — V2, domain→specialist tree
  baselines.py    DenseMoEMLP / DenseSwiGLUMLP
  transformer.py  MiniLM (all five backends)
  peer.py         product-key memory + compositional hashing
  toy.py          gates incl. domain-ambiguous facts
verify_math.py · train_toy.py · bench.py · train_peer.py · train_lm.py · sweep_lm.py
tests/            94 checks        experiments/  ablation runner
colab/            GPU notebook     ROADMAP.md    phases 4-8 in build detail
ARCHITECTURE.md   conventions & recipes (§9-10: the 3-factor extensions)
```

## Open questions (PRs / critiques welcome)

1. **Fused Triton fwd/bwd** for both lineages (SRAM-resident intermediates,
   recompute-in-backward) — the wall-clock unlock; functional cores are ready.
2. **IsoFLOP scaling**: does 44→11,887× survive at 30M–500M active params?
3. **Rank allocation**: uniform r vs per-expert r vs 2-factor for some
   projections + 3-factor for others (hybrid layouts)?
4. **Can hierarchy alignment be earned?** Contrastive/orthogonality losses
   on the coarse tier, EM-style alternating domain assignment, or
   aux-weight schedules — the 25–75% seed variance above says *something*
   should work.
5. **2D Cartesian routing** (independent A/B indices) — the sliced-op
   equivalence test already supports it.

## License · Roadmap · Contributing

MIT — see [LICENSE](LICENSE). Build plan with per-phase acceptance criteria:
[ROADMAP.md](ROADMAP.md). Conventions and math: [ARCHITECTURE.md](ARCHITECTURE.md).
Help wanted on items 1–2 above: [CONTRIBUTING.md](CONTRIBUTING.md).
