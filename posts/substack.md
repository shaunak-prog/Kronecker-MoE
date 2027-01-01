# Kronecker-Factorized Mixture-of-Experts: Memory Efficiency Under Matched Compute Budgets

*This post accompanies an open, reproducible paper and codebase:
<https://github.com/shaunak-prog/Kronecker-MoE>. Every number below is
measured from 40 public run artifacts (protocol 2, deterministic evaluation)
and can be regenerated on CPU. The paper source is CC-BY-4.0; the code is
MIT.*

---

## The idea in one paragraph

Mixture-of-Experts models scale capacity by storing many dense expert
matrices and routing each token to a few of them. That gives cheap per-token
compute but expensive *memory*. A Kronecker-factorized expert replaces each
dense matrix with a rank-`r` sum of Kronecker products, `W = Σ_r A_r ⊗ B_r`,
and never materializes the full matrix. At this two-layer benchmark geometry, this
cuts stored FFN parameters (expert banks plus shared rank, excluding routers)
by **44×** (**42×** including routers) while keeping exact linear algebra.
The question is **when total memory or active compute is matched, does this
structure learn more from the same token budget?**

The short answer, measured on TinyStories with 5 backends, 2 matched regimes,
4 seeds, and 5,000 steps: **a statistically weak equal-total lead and a
systematic equal-active deficit.** The conclusion depends on which resource
is constrained, and multiple measured factors accompany the equal-compute
gap.

## What I built

- A from-scratch Kronecker-MoE language-model stack (2-layer MiniLM,
  `d_model=128`, 4 heads, 3,000-token word vocab, TinyStories 16 MB head).
- Five backends under the same code path:
  - **Kronecker** (2-factor, flat top-k over 8 experts, top-2 routing, shared rank)
  - **Kronecker3** (flat 3-factor ablation)
  - **Hierarchical Kronecker** (domain → specialist tree)
  - **Dense-MoE** (Mixtral-style dense experts)
  - **Dense** (SwiGLU FFN)
- Two matched regimes: **equal total parameters** (~632K) and **equal active
  MACs per token per layer** (~271K).
- A deterministic protocol: validation in `model.eval()`, router jitter off,
  fixed 128-window validation subset, paired batch streams per seed, atomic
  result JSONs, and full-config validation on resume.

## Locked results (5,000 steps, seeds 0–3)

Final validation perplexity, mean ± standard deviation (lower is better):

| Regime | Backend | Total params | FFN params | Active MACs/tok/layer | Val ppl (n=4) |
|---|---|---:|---:|---:|---:|
| Equal total (~632K) | **Kronecker (2f)** | 632,256 | 51,008 | 105,984 | **27.17 ± 0.19** |
| Equal total | Kronecker3 | 629,808 | 48,560 | 194,944 | 27.25 ± 0.33 |
| Equal total | Dense | 631,936 | 50,688 | 25,344 | 27.25 ± 0.18 |
| Equal total | Dense-MoE | 632,448 | 51,200 | 7,168 | 27.99 ± 0.29 |
| Equal total | Hierarchical | 633,312 | 52,064 | 34,560 | 29.53 ± 0.43 |
| Equal active (~271K MACs) | **Dense-MoE** | 2,745,984 | 2,164,736 | 271,360 | **22.16 ± 0.25** |
| Equal active | Dense | 1,121,920 | 540,672 | 270,336 | 23.87 ± 0.14 |
| Equal active | Kronecker (2f) | 724,416 | 143,168 | 273,920 | 25.46 ± 0.21 |
| Equal active | Kronecker3 | 649,392 | 68,144 | 272,512 | 26.74 ± 0.16 |
| Equal active | Hierarchical | 633,696 | 52,448 | 267,264 | 29.53 ± 0.18 |

### What the two regimes say

**Equal total parameters.** Kronecker has the best mean perplexity, but the
paired difference against dense is only **−0.08 ± 0.35** perplexity, winning
**2 of 4 seeds**. With a paired SE of about 0.18, this is statistically weak.
It also has **4.2× more active MACs** than dense at this matched total budget,
so the comparison is not compute-matched.

**Equal active MACs.** All four seeds have exactly the same ordering:
`Dense-MoE < Dense < Kronecker < Kronecker3 < Hierarchical`. Kronecker trails
dense by **+1.59 ± 0.17** and dense-MoE by **+3.30 ± 0.27** perplexity, losing
0/4 seeds to either. Dense-MoE achieves this with **15.1× more stored FFN
parameters** and **14.4× more active weight entries touched per token** than
Kronecker (2.16M vs 143K stored FFN params; 270,336 vs 18,720 active weight
entries). At matched compute, the structure is a memory saver, not a quality
winner.

**Pareto frontier.** On the memory/quality plane, Kronecker is non-dominated
at the low-storage end (629.8K/27.25; 632.3K/27.17; 649.4K/26.74;
724.4K/25.46), while dense and dense-MoE extend the frontier at much higher
storage (1.12M/23.87; 2.75M/22.16). At this scale, the case for Kronecker is memory
efficiency, not a compute-efficiency win.

## Five measured properties behind the equal-compute gap

1. **Initialization scale.** The original asymmetric init sets
   `A ~ N(0, 1/√n1)`, `B ~ N(0, 1e-3)`. Diagnostic measurements show the
   effective product `W = Σ A_r ⊗ B_r` starts at only **1.0% (r=2) / 1.8%
   (r=6)** of PyTorch's dense-default RMS, with step-0 bank gradients near
   zero. The dense default has variance `1/(3·fan_in)`.
2. **Capacity asymmetry at equal compute.** Kronecker uses 3.8× fewer stored
   FFN parameters than dense and 15.1× fewer than dense-MoE when MAC-matched;
   its routed experts touch 18,720 weights per token vs 270,336.
3. **Shared optimizer recipe.** All backends use one LR, weight decay, and
   schedule, though products of two factors have different gradient scales
   from dense matrices.
4. **Kernel overhead.** The unfused Kronecker path runs several small GEMMs;
   on CPU it is roughly **2.9× slower per step** than dense (2.88 vs 8.16
   steps/s in equal-total; 1.75 vs 5.05 in equal-active). Four of the 40
   original runs ran on CUDA; accuracy includes them, CPU timings exclude
   them, and artifacts record device class only.
5. **Underfitting.** 39/40 runs reach their minimum at the final evaluation,
   and every backend still improves by 0.48–0.59 perplexity over the last
   1,000 steps, with validation–train gaps of only +0.20–0.24. This measures
   early/mid optimization, not converged capacity.

Routing is healthy: **zero dead experts** in final evaluation for all 40 runs,
and entropy is far from collapse (0.40–0.52 of `log 8` for the flat routers;
hierarchical coarse routing stays near-uniform at 1.38 of `log 4`).

## V3: a calibrated asymmetric initialization (and controls)

The first factor is directly testable. Keeping CORE's two-factor algebra and
routing unchanged, **V3 calibrated asymmetric init** sets

```
A ~ N(0, 1/√n1),    B ~ N(0, 1/√(3·r·n2))
⇒ Var(W_ij) = r·σ_A²·σ_B² = 1/(3·n1·n2) = dense default
```

while remaining asymmetric (`σ_A/σ_B ≈ 3.5` at r=2, `≈ 6` at r=6). Measured
effective-RMS ratio to dense: **1.007 (r=2) / 0.999 (r=6)**, with healthy
step-0 bank gradients.

I also added an **exact iso-storage low-rank dense-expert control**
(`W = U V` per projection, shared rank) that stores the same
`(8·r + 1)·1440 + 1024` FFN parameters as Kronecker at the same
`(n_experts, rank, r_shared)`, plus matched iso-total dense / dense-MoE
controls. A 2,000-step, 2-seed exploratory pilot on CPU compared these at
~724K total parameters (protocol 2):

- calibrated Kronecker V3 `r=6`: **35.79 ± 0.39** validation ppl;
- total-matched dense (`d_ff=186`): **36.52 ± 0.45**;
- total-matched dense-MoE (`d_ff=23`): **37.86 ± 0.49**;
- exact iso-storage low-rank MoE (`r=6`): **41.07 ± 0.84**.

V3 beat all three stored-parameter-matched controls on both seeds. It still
trailed the locked old-init Kronecker `r=6` run at the same step count
(32.87/32.86) by **+2.92 ± 0.39**; that cross-budget comparison is not
LR-schedule-matched (2,000-step OneCycle vs locked 5,000-step OneCycle), and
the pilot configs are stored-parameter-matched, not compute-matched. The
locked 40-run sweep stays frozen; full details and caveats are in
`analysis/research/REPORT.md`. The paper reports only the locked study.

## What is not claimed

- **No quantized baselines** are in this release; quantization is
  complementary, not compared.
- **No converged scaling claim**: 2-layer 0.6–2.7M-parameter models, 5,000
  steps (5.12M tokens), underfit at the end.
- **No GPU wall-clock claim**: 36/40 runs on CPU, 4 on CUDA; timing is
  descriptive of recorded hosts.
- **No claim beyond one geometry** (`d_model=128`, `d_ff=352`), where factor
  shapes are balanced divisors and the low-rank match is exact.
- The pilot uses fewer seeds/steps and is labeled exploratory; it does not
  replace the locked 40-run sweep.
- **No deployment or systems claims**: CPU/NVMe offloading, external
  compositional memory for continual updates, multi-GPU communication
  schemes, cost-per-capacity comparisons, and edge/robotics/sovereign
  deployments are architectural hypotheses, not results of the locked study.

## Reproduce it

```bash
git clone https://github.com/shaunak-prog/Kronecker-MoE
cd Kronecker-MoE
python verify_math.py && python -m pytest -q
python train_toy.py --task both
python sweep_lm.py --data tinystories --steps 5000 --resume
python analyze_results.py
```

The paper source (arXiv + anonymous double-blind variants) is in `paper/`;
the frozen 40-run artifacts are in `results/kron_moe_results/`; the full
tables, figures, and limitations are in `analysis/REPORT.md`.

## Support

If this honest negative/positive result is useful, support is available
through **GitHub Sponsors only**: <https://github.com/sponsors/shaunak-prog>.
Sponsorship goes to compute for longer multi-seed sweeps, fused kernels, and
isoFLOP scaling; it does not change results or buy favorable claims.

*Comments, replications, and critiques are welcome as GitHub issues.*
