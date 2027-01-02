# Architecture Notes

Design of the Kronecker-MoE block, the conventions we chose (and why), and the
training recipe encoded in this repo. It covers the core 2-factor layer, V1
flat 3-factor, V2 hierarchical routing, V3 calibrated asymmetric init, V4
architecture variants, and the iso-storage low-rank control. Read the
[README](README.md) first for what is proven.

## 1. The core identity and the reshape convention

For `A ∈ R^{m1×n1}`, `B ∈ R^{m2×n2}`:

```
W = kron(A, B) ∈ R^{(m1·m2) × (n1·n2)}      i.e.  d_out = m1·m2,  d_in = n1·n2
```

**Convention (this repo, everywhere):** *row-major* reshape and
`torch.kron(A, B)` block order agree exactly:

```
X = x.reshape(n1, n2)          # row-major
Y = A @ X @ B.T                # (m1, m2)
y = Y.reshape(m1 * m2)         # == W @ x
```

Proof sketch: `torch.kron` places `A[i,j]·B` in block (i,j), so
`y[i·m2+k] = Σ_{j,l} A[i,j] B[k,l] x[j·n2+l] = (A X Bᵀ)[i,k]`. ∎

Indexing convention is the #1 way reimplementations silently produce garbage —
column-major `vec(BXAᵀ)` texts write the identity with a transpose of ours;
both are correct with their own reshape. `tests/test_math.py` pins ours
against `torch.kron` (which is the ground truth PyTorch users get).

For **rank-r experts** we store a sum of Kronecker products
`W_e = Σ_r A_er ⊗ B_er` (r = 2–4 typical) and apply term-by-term, summing
afterwards — still O(m·n) storage/apply, never O(m²n²) materialization.

## 2. Rectangular factorization (SwiGLU FFNs are not square)

Real FFN projections are `(d_ff, d_model)` and `(d_model, d_ff)`. We factor
input and output dims independently, choosing factor pairs nearest to square
(largest divisor ≤ √d): `4096 → (64, 64)`, `14336 → (112, 128)`, exactly the
notes' example. Primes degrade gracefully to `(1, d)` (pure rank-1 factor),
which is a reason to pick friendly dims for new models.

`kronecker/dims.py` owns this; `profile()` returns parameter counts at any
`(d_model, d_ff, E, r, r_shared, top_k)` without building a model.

## 3. Layer structure

```
x ── router (FP32 logits, top-k=2, Mixtral-renormed weights, Switch jitter ×0.1 multiplicative)
    ├── routed: for each selected expert e (tokens sorted-and-grouped):
    │       gate = Σ_r Aᵍ_e · X · Bᵍ_eᵀ
    │       up   = Σ_r Aᵘ_e · X · Bᵘ_eᵀ
    │       h    = SiLU(gate) * up          # activation AFTER rank-sum+flatten
    │       out  = Σ_r Aᵈ_e · H · Bᵈ_eᵀ
    ├── Σ_e w_e · out_e
    └── + shared always-on ranks (r_shared, DeepSeekMoE-style, bypasses router)
```

Rules that matter:

- **Never call `torch.kron` at forward time** — that's the whole point.
- **Non-linearity placement**: SiLU acts on the flattened rank-summed vector.
  Activating inside the Kronecker sum breaks bilinear algebra.
- **Sort-and-group batching**: gather per-expert token groups so each tiny
  block is read once per group (avoids replicating `(r, m1, n1)` banks across
  the batch dim — the per-token form exists only as
  `kronecker_apply_sliced` for equivalence testing / Cartesian routing).
- **Aux loss**: `E · Σ_e f_e·P_e` (Switch) with α=0.01, plus FP32 logits.
- **GQA/MLA, RoPE**: not implemented (attention is not what we're testing);
  `MiniLM` is deliberately boring — pre-norm, RMSNorm, causal SDPA, tied
  embeddings.

## 4. Initialization and the bilinear saddle

`∇_A L ∝ B · ∇_W L` and `∇_B L ∝ Aᵀ · ...`: gradients are multiplicative in
the *other* bank.

- Both banks at std=0.02 → step-0 gradients ~0.02-scale everywhere; the pair
  escapes slowly (Adam hides this at toy scale; at scale it shows up as
  early-training stalls).
- **Asymmetric (locked sweep / default)**: `A ~ N(0, 1/√n1)`, `B ~ N(0, 1e-3)`
  — LoRA-style. `tests/test_layer.py` measures ∇B **13.8×** larger at step 0
  vs symmetric noise. However, Phase-4 diagnostics showed the *effective
  product* then starts at only **1.0% (r2) / 1.8% (r6)** of dense-default RMS
  with bank gradients ≈ 0 (`results/diagnostics/slow_learning_init.json`).
- **Calibrated asymmetric (V3, `init="calibrated"`)**: keeps the asymmetry but
  removes the arbitrary trailing scale. With `A ~ N(0,1/√n1)` and
  `B ~ N(0,1/√(3·r·n2))`, `Var(W_ij)=r·σ_A²σ_B²=1/(3·n1·n2)`, exactly
  PyTorch dense default `1/(3·fan_in)`. Measured effective-RMS ratio to dense:
  **1.007 (r2) / 0.999 (r6)**; step-0 bank gradient L2 rises to 0.039/0.101
  (r2) and 0.043/0.147 (r6). The calibrated 3-factor analogue is
  `A,B ~ N(0,1/√n_i)`, `C ~ N(0,1/√(3·r·n3))`.
- **Weight decay**: halved vs standard toy recipes (0.02 default; locked LM
  uses 0.01): `λ‖A‖²+λ‖B‖²` over-shrinks the *product*. `train_lm.py` exposes
  `--weight-decay`, `--bank-lr-mult`, `--bank-wd`, `--warmup-frac` for
  post-Phase-4 pilots.
- Optimizer: AdamW, lr 3e-4–6e-4 at scale (3e-10× more on toy tasks — small
  models tolerate/run faster at 1.5–3e-3), grad clip 1.0 (coupled bilinear
  gradients spike).

## 5. Numerics

- FP64/FP32 master weights for the banks; BF16 compute acceptable:
  `verify_math.py` shows the factored BF16 path is within 3× of what a dense
  BF16 matmul of the same quantized weights already loses (no *structural*
  error added). FP16 is not (exponent range underflows on the small-variance
  products).
- Router logits, softmax, aux loss, bias updates: **always FP32** — Top-K
  tie-breaking on BF16 logits jitters routing.

## 6. The memory tier (PEER-lite, `kronecker/peer.py`)

- Table of tiny vectors addressed by a **product of sub-key argmaxes**
  (log-sigmoid scores, top-k combos, softmax over fetched rows).
- Multi-head compositional hashing converts per-head birthday collisions into
  a joint key space of `rows^heads` at memory `rows·heads` — measured in
  `train_peer.py` (4545 → 0 collisions at equal budget).
- Sparse gradients (top-k rows only) + `SparseAdam` for tables vs `AdamW` for
  banks/attention: the split-optimizer requirement from the notes, at demo
  scale. Frozen-table injection loses zero non-colliding memories.
- Not implemented (needs real hardware/autograd plumbing): VRAM LRU hot cache,
  async prefetch pipelining, 4KB page-aligned tables, INT4 table quant.

## 7. What's deliberately NOT here

Full transformer training at scale, Triton kernels (no CUDA on the dev
machine — the functional core is kernel-ready by design), RL/GRPO, tokenizer
work, distributed. The README's roadmap and open questions own that gap.

## 8. Reproducing every number in the README

```bash
python verify_math.py && pytest -q                 # claims 1-2
python train_toy.py                                # claim 3 (gates)
python bench.py --with-train                       # claim 3 (tables)
python train_peer.py                               # claim 4 (probes)
python train_toy.py --ffn kronecker3               # V1 overfit gate
python train_toy.py --ffn kronecker-hier --task domainfacts   # V2 gate
python train_toy.py --ffn kronecker-cal            # V3 calibrated asymmetric init gate
python train_toy.py --ffn lowrank-moe              # iso-storage control gate
python diagnose_slow_learning.py --out results/diagnostics/slow_learning_init.json
python analyze_results.py                          # locked report + paper figures
python make_diagnostic_figures.py                  # paper figures + repo diagnostics
python research_sweep.py --preset iso_total_724 --seeds 0,1 --steps 2000 --resume
python research_sweep.py --preset architecture --seeds 0,1 --steps 2000 --resume
python analyze_research.py                         # pilot report/figures (not paper)
```

## 9. Three-factor Kronecker (V1): the multilinear operator

For triples `A (m1,n1), B (m2,n2), C (m3,n3)`:

```
W = Σ_r A_r ⊗ (B_r ⊗ C_r)      d_out = m1·m2·m3,  d_in = n1·n2·n3
```

`torch.kron` is associative, and with our **row-major** convention the
three-mode identity holds exactly as in §1 generalized:

```
X = x.reshape(n1, n2, n3)                  # row-major 3-D tensor
Y = X ×₁A ×₂B ×₃C                          # mode-product per factor
y = Y.reshape(m1·m2·m3)  ==  W @ x
```

Implementation (`kronecker_apply3`): three chained einsums, intermediates
`(N,r,m1,n2,n3) → (N,r,m1,m2,n3) → (N,r,m1,m2,m3)`; the effective matrix is
still never built. FP64 equivalence vs materialized nested kron (and gradient
equivalence) is pinned in `tests/test_math3.py`.

**Storage/FLOP geometry at the flagship size (4096×4096, r=1):**

| factors | block shapes | params | FLOPs/token (MACs) |
|---|---|---|---|
| dense | one (4096,4096) | 16.7M | 16.7M |
| 2-factor | (64,64)+(64,64) | 8,192 | ~2.1M |
| 3-factor | (16,16)×3 | **768** | ~197K |

Two consequences to respect:

1. **Gradient scale cascade.** `∇C ∝ A·B·δ` but `∇A ∝ B·C·δ` — with three
   multiplicands, the "healthy-direction" asymmetry matters even more. Measured
   step-0 `|∇C|`: asymmetric initialization beats symmetric-noise
   initialization by ~**6 orders of magnitude** (`tests/test_layer3.py`), yet
   absolute gradients remain ~1e-8 — deep factorizations are trainable but
   need asymmetric initialization + likely larger effective LR on the last
   factor at scale.
2. **Hardware hostility increases.** 16×16 mode-products are worse Tensor-Core
   fodder than 64×64; V1 is a *memory/expressivity* knob, not a speed knob.
   Rank-1 B/C with rank-r A is supported by the broadcast path in
   `layer3._apply3` (the V2 form; equivalence tested).

`profile(..., factors=3)` and `factor_triple()` do all the accounting;
`dims` picks nearest-cube factorizations (4096→16³, 14336→14·32·32,
primes→(1,1,d) gracefully).

## 10. Hierarchical routing (V2): base × domain × conditioned specialist

`HierarchicalKroneckerMoEMLP` implements `W_{i,j} = (Σ_t A_t) ⊗ B_i ⊗ C_{i,j}`:

| bank | shape | role | routing |
|---|---|---|---|
| A | `(r_base, m1, n1)` | always-on base ("shared substrate") | none |
| B | `(N_D, m2, n2)` | 1st-level experts = domains | coarse Linear router, top-k_D |
| C | `(N_D, N_S, m3, n3)` | 2nd-level experts | fine router `(d, N_D, N_S)`, logits per (token, domain); top-k_S **within the chosen domain only** |

- Gate weight per token = `p_B(i) · p̂_C(j|i)` (fine probs renormalized over
  the domain's children — structurally the candidate set cannot leak across
  domains; asserted in `tests/test_layer3.py`).
- Dual aux losses: Switch balance over domains + token-share-weighted
  within-domain balance over specialists (`last_aux_coarse/fine`), summed for
  the generic `last_aux` interface.
- Virtual-expert economics: `N_D·N_S` behavioral experts from
  `N_D + N_D·N_S + 1` blocks because the expensive factor (C) is 16×16-class
  at llama dims — `bench.py` reports 1024 virtual experts @ 111,582× vs the
  equivalent dense-expert MoE.

**The specialization finding (kept because it's real).** On
cross-domain-ambiguous key→value facts, V2 reaches 100% accuracy, but
coarse-router↔true-domain consistency ranges 25–75% across seeds: the
residual stream already encodes the domain at every position, so *any*
partition of the (domain, key) space solves the task. The tree makes
domain-conditioned capacity cheap and structurally available; it does not, by
itself, make experts semantically interpretable. Alignment mechanisms
(contrastive coarse loss, EM-style assignment, aux schedules) are open
questions — see ROADMAP phase R.

## 11. Choosing a lineage

- Start and baseline with **2-factor CORE** — best-understood gradients,
  biggest blocks, the lineage every phase-4 curve needs as its primary point.
- Use **V1** as the compression ablation knob (same router, r·storage ↓ ~10×)
  and measure the loss-vs-storage Pareto, not assumptions.
- Use **V2** when the goal is expert *count* per byte (routing economics,
  domain-conditioned capacity) — e.g., the edge-deployment pitch — and treat
  semantic alignment as a research target, never a claim.
- Use **calibrated asymmetric initialization (V3)** whenever training from
  scratch under a standard dense-scale initialization assumption: it keeps
  CORE's algebra/routing/params and fixes only the birth-scale gap
  (dense-variance-matched asymmetric initialization). The locked sweep
  intentionally keeps the default asymmetric initialization and stays frozen.
- Use the **low-rank MoE control** (`LowRankMoEMLP`, `rank` = same rank) to
  separate "Kronecker algebra" from "any iso-storage low-rank factorization":
  at `(d_model=128, d_ff=352)` it matches stored FFN params exactly for the
  same `(n_experts, rank, r_shared)`, touches the same 18,720 factor entries
  per token at r=6/top-2 but uses ~13.9× fewer active MACs.
- Use **V4 variants** (`kronecker/variants.py`) as exploratory architecture
  knobs over the calibrated asymmetric core: per-expert low-rank residual
  (`kronecker-res`) trades routed rank for a lower-MAC dense-ish correction and
  led the 2-seed pilot at the ~724K point; Monarch permutations
  (`kronecker-monarch`) improve quality at equal active MACs but add index
  gather/scatter overhead; per-projection scales (`kronecker-scale`) are a
  cheap conditioning knob with mixed seed behavior; the dense-shared hybrid
  (`kronecker-hybrid`) did not help at the tested width. Re-test with more
  seeds and longer horizons before making claims.

## 12. V4 architecture variants

`kronecker/variants.py` implements four separate backends that subclass
`CalibratedKroneckerMoEMLP`, preserving its two-factor Kronecker algebra,
SwiGLU shapes, flat top-k routing, and calibrated asymmetric initialization.
They are deliberately separate from the locked Phase-4 sweep and the V3 pilot;
each exposes the same telemetry contract and its added parameters are counted
by standard `sum(p.numel())`.

| backend | class | change | parameter/MAC accounting at benchmark `d_model=128, d_ff=352, E=8, top_k=2` |
|---|---|---|---|
| `kronecker-hybrid` | `HybridKroneckerMoEMLP` | `r=5` routed banks plus always-on dense SwiGLU shared branch (`dense_shared_ff=30`) | exact iso-storage with `r=6` anchor (724,416 total; shared branch 11,520 params); active MACs 243,456 |
| `kronecker-res` | `ResidualKroneckerMoEMLP` | `r=4` routed banks plus per-expert low-rank residual `W = W_kron + U V` (`res_rank=2`, `res_init_scale=0.1`) | exact iso-storage with `r=6` anchor; one residual rank costs one Kronecker rank slice; active MACs 195,712 |
| `kronecker-monarch` | `MonarchKroneckerMoEMLP` | fixed rank-wise input/output permutations (`scatter_out_r((A_r⊗B_r) gather_in_r(x))`) stored as non-persistent buffers | parameter count and active MAC accounting match anchor; index gather/scatter adds CPU wall-clock overhead |
| `kronecker-scale` | `ScaledKroneckerMoEMLP` | learnable scalar multiplier per projection (`gate`, `up`, `down`), initialized to 1.0 | anchor + 3 params per block (+6 total for 2 blocks); active MACs match anchor |

Residual orientation is `U: (d_out, res_rank)`, `V: (res_rank, d_in)` so
`F.linear(F.linear(x, V), U)` matches the low-rank baseline convention. The
Monarch permutation path is equivalent to plain Kronecker when permutations
are identities (pinned in `tests/test_variants.py`). All variants pass
forward/backward gradient, telemetry, deterministic-eval, parameter-profile,
active-MAC, and MiniLM integration tests.

**Measured 2,000-step, 2-seed pilot (`architecture` preset, protocol 2,
CPU):** against `kron_cal_r6` (35.79 ± 0.39), `res_r4_res2` reaches **35.17 ±
0.85** and `monarch_r6` **35.22 ± 0.53**, both winning on both seeds and
beating the stored-parameter-matched `dense186` (36.52 ± 0.45) and
`dense_moe23` (37.86 ± 0.49) pilots on both seeds. `scale_r6` reaches 35.41 ±
0.28 (mean improves by 0.38 but wins 1/2 seeds) and `hybrid_r5_d30` 36.51 ±
0.70 (mean worse by 0.72, wins 1/2 seeds). These are short-horizon, 2-seed
exploratory results; the paper
reports only the locked 40-run study. See `analysis/research/REPORT.md`.

## 13. Phase-4 measurement notes and initialization diagnostics

- Paper: *Kronecker-Factorized Mixture-of-Experts: Memory Efficiency
  Under Matched Compute Budgets*
  (`paper/`). Locked study: `results/kron_moe_results/` (40 protocol-2
  JSONs), report in `analysis/REPORT.md`, paper figures in `paper/figures/`.
  At equal total params Kronecker has a marginally lower mean ppl than dense
  (−0.08 ppl, 2/4 seeds, paired SE ≈0.18; statistically weak) and sits on the
  low-storage memory/quality frontier. At equal active MACs the order is
  dense-MoE < dense < Kronecker < Kron3 < Hier on every seed (Kronecker
  +1.59 vs dense, +3.30 vs dense-MoE).
- Contributions to the equal-active deficit: capacity asymmetry (3.8× fewer
  FFN params than dense, 15.1× fewer than dense-MoE; 14.4× fewer active weight
  entries touched), asymmetric-init birth scale (~50–100× too small), shared
  optimizer recipe, tiny unfused GEMMs (~2.9× slower on CPU), and an underfit
  horizon
  (39/40 runs still improving at 5k; last-1k gain 0.48–0.59 ppl).
- Routing health: no dead experts in final eval; flat entropy 0.40–0.52 of
  log 8, V1 ~1.0, V2 coarse ~1.38 of log 4 (near-uniform over domains) with
  higher dual aux loss.
- Device hygiene: 4 of the 40 runs used CUDA; validation numbers are
  deterministic/protocol-matched and included, CPU-only timing uses the other
  runs, and artifacts record device class only (not CPU model).
- Calibrated asymmetric init step-0 diagnostics
  (`results/diagnostics/slow_learning_init.json`): asymmetric-init effective
  RMS ratio to dense = 0.010 (r2), 0.018 (r6), bank grads ≈0; calibrated
  asymmetric = 1.007 / 0.999 with bank grads A 0.039/0.043, B 0.101/0.147.
- Research sweep separation: `research_sweep.py` uses its own tags and
  `results/research/`; `analyze_research.py` validates/aggregates them,
  comparing with locked checkpoints at the same optimizer-step boundary.
  Pilot reports/figures live in `analysis/research/` (including the
  calibrated-asymmetric/control diagnostic `init_diagnostics.png`); they are
  intentionally not part of the paper. Never mix pilot JSONs into the locked
  analysis or
  overwrite Phase-4 results.
