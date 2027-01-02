# Roadmap — Kronecker-MoE, from CPU proof to deployable model

End-to-end engineering plan for the architecture, written so every phase is
checkable: each entry lists **what it is, why it matters, the files that
implement it, acceptance criteria, and where it can run**. Phases 0–4 and the
R-line are **done and verified on CPU** (the locked Phase-4 sweep includes 4
CUDA runs, disclosed in the analysis); everything beyond needs a CUDA box
(free Colab T4 suffices for most).

```
Legend: ✅ done & tested here | 🔜 harness ready, needs compute | 📋 designed, not built
```

| Phase | Deliverable | Status |
|---|---|---|
| 0 | Repo, packaging, CPU-only CI | ✅ |
| 1 | Math proof: identity, gradients, memory | ✅ `verify_math.py` |
| 2 | Core 2-factor layer: banks, router, init, SwiGLU | ✅ `kronecker/layer.py`, 118 tests |
| 3 | Trainability gates + benchmark tables | ✅ `train_toy.py`, `bench.py` |
| R | Extension lineages V1 (flat 3-factor), V2 (hierarchical), V3 (calibrated asymmetric init), V4 architecture variants + low-rank iso-storage control | ✅ implemented + tested; V3/V4 pilots in `analysis/research/` |
| 4 | Mini-LM loss-per-param study (40-run locked sweep + analysis + paper) | ✅ locked results + `analysis/REPORT.md` + `paper/` |
| 4b | Post-Phase-4 research pilots: iso-total dense controls, calibrated asymmetric init (V3), low-rank iso-storage control, V4 architecture variants | ✅ CPU pilot complete (16 new runs, 2k steps, 2 seeds; 18 validated JSONs); longer sweeps need compute |
| 5 | Memory tier v2 (N-gram, outlier S, recursion) | 📋 Colab/CUDA |
| 6 | Fused Triton kernels + custom backward | 📋 CUDA only |
| 7 | Post-training (curriculum, SFT/RL) & serving | 📋 cloud |
| 8 | Publication & community release | 🔄 paper source + posts prepared; submission pending |

---

## Phase 0 — Environment & scaffold ✅

v0/venv, `pyproject.toml` (`pip install torch numpy` = zero friction), MIT,
`.gitignore` (data/checkpoints/transcript excluded), GitHub Actions CI running
everything on free CPU runners, 12-commit semantic history.

## Phase 1 — The math, made executable ✅

**Claim:** `y = (Σ_r A_r ⊗ B_r) x = Σ_r reshape(A_r · reshape(x) · B_rᵀ)`,
never materializing `W`.

Implemented: `kronecker/kron.py` (functional core — deliberately pure so a
Triton kernel can wrap it 1:1 later).

Acceptance (all in `verify_math.py` + `tests/test_math.py`, exit-code gated):
- identity vs `torch.kron`: FP64 **0.0** / FP32 ≤5.5e-5 rel, incl. the
  14336×4096 flagship and non-power-of-two sizes
- grouped vs per-token-sliced gather forms equal (≤1e-14) — enables Cartesian
  routing experiments without math risk
- bank gradients == dense-path gradients (≤1e-15) — the autograd contract any
  future fused backward must meet
- memory: 67.1 MB materialized effective matrix vs **0.131 MB** banks
- BF16: factored path within 3× of dense-BF16 quantization noise (no
  structural error added by the factorization)

## Phase 2 — Core layer, with every known fix built in ✅

Implemented in `kronecker/layer.py` + friends:

| design point (from the blueprint) | where |
|---|---|
| rectangular SwiGLU factorization (m1·m2=d_out, n1·n2=d_in) | `dims.kron_pair` |
| activation AFTER rank-sum + flatten | `layer._expert` |
| asymmetric LoRA-style init (A Xavier-ish, B ~1e-3) | `init.py` + test proving 13.8× step-0 ∇B |
| FP32 router logits, top-k=2, renormed | `router.py` |
| Switch aux loss + multiplicative jitter | `router.py` |
| always-on shared ranks (DeepSeekMoE-style) | `layer.py r_shared` |
| sort-and-group expert batching | `layer.forward` (per-expert groups) |
| per-token sliced form (Cartesian-ready) | `kron.kronecker_apply_sliced` |
| telemetry: entropy, dead experts, load | `layer.telemetry` |

## Phase 3 — Trainability gates & honest benchmarks ✅

`train_toy.py` (all PASS on CPU):
1. **overfit-one-batch**: 2-layer MiniLM, CE → **0.0021** in 600 steps
   (threshold 0.01); note baked into `toy.py`: naive random batches have a
   birthday-paradox CE floor ≈ 0.02 — unique sequence anchors fix the probe
2. **factual recall**: 48 key→value facts → **94.4%**, 0 dead experts
   (deterministic eval, router jitter off; previously 95.1% with eval noise)

`bench.py --with-train`:
- design accounting: 20–44× (toy) → **941×** (llama-like) FFN compression
- trainability parity: Kronecker CE 0.0061 @ 20.6K FFN params vs dense-MoE
  0.0059 @ **394.2K** — ~19× fewer FFN params, same result

## Phase R — Extension lineages (this repo's original research) ✅ implemented, 🔜 extended

**The 2-factor vs 3-factor distinction, kept everywhere:**

| | algebra | routing | file | status |
|---|---|---|---|---|
| CORE | Σ_r A⊗B (2 factors) | flat top-k over E | `layer.py` | ✅ proven (phases 1–3) |
| **V1** | Σ_r A⊗B⊗C (3 factors) | **flat top-k, unchanged** | `layer3.Kronecker3MoEMLP` | ✅ tests + gates |
| **V2** | A⊗B_i⊗C_{i,j} (3 factors) | **tree**: domain → conditioned specialist | `layer3.HierarchicalKroneckerMoEMLP` | ✅ tests + gates |
| **V3** | Σ_r A⊗B (2 factors, unchanged) | flat top-k (unchanged) | `layer4.CalibratedKroneckerMoEMLP` | ✅ tests + init diagnostics + pilot |
| **V4** | calibrated 2-factor core + variant path | flat top-k (unchanged) | `variants.py` (Monarch, scale, hybrid, residual) | ✅ tests + 2-seed pilot |
| **Control** | dense low-rank `W=UV` (iso-storage) | flat top-k / shared | `baselines.LowRankMoEMLP` | ✅ tests + pilot |

Verified on CPU (FP64 vs nested `torch.kron(A, kron(B, C))`):
- `kronecker_apply3` identity + gradients: exact (tests/test_math3.py)
- storage per rank at 4096×4096: 16.7M dense → 8,192 (2-factor) → **768** (3-factor)
- measured: V1 = **11,887×** FFN compression, V2 = **111,582× vs a
  1024-dense-expert MoE** — 1024 virtual experts from 1057 parameter blocks
- trainability: V1 CE 0.0076 @ 7.6K params, V2 CE 0.0098 @ 12.1K, both pass
  the overfit gate; 100% on cross-domain-ambiguous key facts
- finding (negative-leaning, kept honest): coarse-tier routing does NOT
  reliably align with semantic domain labels (seed sweep: 25–75% consistency)
  — hierarchy provides domain-conditioned capacity cheaply, but utility alone
  doesn't force label-aligned specialization. See ARCHITECTURE §10.

**Remaining in R** (CPU-feasible): rank-allocation sweeps r∈{1,2,4} ×
factors∈{2,3} iso-param curves (`train_toy --rank`, `--ffn` flags already
exist); 2-level specialists-per-domain count sweep; top-k_domains>1 (flat
mix of hierarchy, `--top-k-domains` small flag). Calibrated asymmetric
initialization (V3) closes the *birth-scale* issue (below); hierarchy
alignment remains open.

### V3 lineage — calibrated asymmetric initialization

Diagnostic (`diagnose_slow_learning.py`, `results/diagnostics/slow_learning_init.json`)
measured the asymmetric initialization's effective product at **1.0% (r2) /
1.8% (r6)** of PyTorch dense-default RMS, with step-0 bank gradients ≈ 0.
Calibrated asymmetric initialization (V3) keeps CORE's algebra/routing and
sets `A ~ N(0,1/√n1)`, `B ~ N(0,1/√(3·r·n2))`, matching dense entry variance
while remaining asymmetric; measured RMS ratio **1.007 / 0.999** and healthy
bank gradients. Implemented in `kronecker/init.py` + `kronecker/layer4.py`;
tests in `tests/test_layer4_init.py`. The locked 40-run sweep is frozen and
retains the asymmetric initialization; calibrated asymmetric initialization
is evaluated with separate tags/presets in `research_sweep.py` →
`results/research/`.

### V4 lineage — architecture variants

All four variants in `kronecker/variants.py` keep the calibrated asymmetric
two-factor core, SwiGLU shape, and flat top-k routing, changing one
architectural piece each: fixed rank-wise Monarch permutations
(`kronecker-monarch`), three learnable per-projection output scales
(`kronecker-scale`), an always-on dense SwiGLU shared branch
(`kronecker-hybrid`), and a per-expert low-rank residual `W_kron + U V`
(`kronecker-res`). They are separate backends and separate `results/research/`
tags so the locked sweep and V3 pilot stay frozen. Tests in
`tests/test_variants.py` cover forward/backward, telemetry, deterministic eval,
exact parameter and active-MAC accounting, algebra specifics, and MiniLM
integration.

**Measured 2,000-step, 2-seed architecture pilot (protocol 2, CPU):**

| config | total params | FFN params | active MACs/tok/layer | val ppl (n=2) | Δ vs `kron_cal_r6` |
|---|---:|---:|---:|---:|---:|
| `kron_cal_r6` (anchor) | 724,416 | 143,168 | 273,920 | 35.79 ± 0.39 | — |
| `monarch_r6` | 724,416 | 143,168 | 273,920 | **35.22 ± 0.53** | −0.57 ± 0.14 (2/2) |
| `scale_r6` | 724,422 | 143,174 | 273,920 | 35.41 ± 0.28 | −0.38 ± 0.68 (1/2) |
| `hybrid_r5_d30` | 724,416 | 143,168 | 243,456 | 36.51 ± 0.70 | +0.72 ± 1.09 (1/2) |
| `res_r4_res2` | 724,416 | 143,168 | 195,712 | **35.17 ± 0.85** | −0.62 ± 0.46 (2/2) |

`monarch_r6` and `res_r4_res2` beat the calibrated anchor on both seeds and
also beat the stored-parameter-matched `dense186` (36.52 ± 0.45) and
`dense_moe23` (37.86 ± 0.49) pilots on both seeds. `res_r4_res2` reaches the
best mean with 28.6% fewer active MACs; `monarch_r6` matches anchor active
MACs but is slower on CPU (~1.77 vs 2.63 steps/s) due to permutation
gather/scatter. `hybrid_r5_d30` does not improve at this width. These remain
exploratory (2 seeds, 2,000 steps, CPU-only); no paper claim is made.

## Phase 4 — Mini-LM comparison study ✅ (locked 40-run sweep)

**Delivered:** `train_lm.py --ffn <backend> --data tinystories --steps N`;
matched two-regime, multi-seed driver `sweep_lm.py --data tinystories --steps
5000 --resume` (5 backends × 2 regimes × seeds {0,1,2,3} = 40 protocol-2 JSONs
in `results/kron_moe_results/`). Protocol 2 = deterministic eval, jitter off,
fixed 128-window validation subset, paired batch stream per seed; `--resume`
verifies full config and rejects stale protocols/configs; Colab Drive
auto-mirror/restore; seed-major run order; atomic JSON; mixed-device warning.
Analysis: `analyze_results.py` → `analysis/REPORT.md`, JSON/CSV tables, and
`paper/figures/`; diagnostics via `diagnose_slow_learning.py`; lineage/init
figures via `make_diagnostic_figures.py`.

**Measured outcome — paper: *Kronecker-Factorized Mixture-of-Experts:
Memory Efficiency Under Matched Compute Budgets*:**

- Equal total (~632K): Kronecker 2f **27.17 ± 0.19** vs dense 27.25 ± 0.18
  (paired Δ −0.082 ± 0.352, 2/4 seeds; statistically weak), Kron3 27.25 ± 0.33,
  dense-MoE 27.99 ± 0.29 (compute-starved d_ff=8), hier 29.53 ± 0.43.
- Equal active (~271K MACs): dense-MoE **22.16 ± 0.25** < dense **23.87 ± 0.14**
  < Kron **25.46 ± 0.21** (+1.59 vs dense, +3.30 vs dense-MoE, 0/4) < Kron3
  26.74 ± 0.16 < hier 29.53 ± 0.18. Same seed ordering on all 4 seeds.
- Memory/quality Pareto: Kronecker non-dominated at low storage; dense/dense-MoE
  continue the frontier at much higher storage. No dead experts final; all
  runs underfit (last-1k gains 0.48–0.59 ppl); CPU-only timing ~2.9× slower
  than dense; 4/40 runs CUDA (accuracy included, CPU-only timing).
- Verdict gate: memory-efficient at this scale, but no compute-efficiency
  advantage; the contract was “if it loses, say so” — reported with mechanisms.

## Phase 4b — Post-Phase-4 research pilots ✅ (CPU pilot complete)

Separate script `research_sweep.py` (own output dir `results/research/`, tags
prefixed by preset; locked sweep untouched) with presets:

| preset | configs | purpose |
|---|---|---|
| `iso_total_724` | dense186, dense_moe23, kronecker_cal_r6, lowrank_r6 | ~724K total: matched dense controls + calibrated asymmetric init (V3) + exact iso-storage low-rank |
| `iso_total_632` / `calibrated` / `lowrank` | r2/r6 calibrated asymmetric and/or low-rank | calibration and storage controls at the ~632K point |
| `optimizer` | kronecker_cal_r6 with bank LR×3, bank WD 0, 10% warmup | optimizer-knob pilot |
| `architecture` | `kron_cal_r6`, `monarch_r6`, `scale_r6`, `hybrid_r5_d30`, `res_r4_res2` | V4 architecture variants at the ~724K stored-parameter point |

Implemented: `kronecker-cal`, `lowrank-moe`, and the four V4 backends in
`train_lm.py`/`kronecker/variants.py`;
`--weight-decay`, `--bank-lr-mult`, `--bank-wd`, `--warmup-frac`, `--out-dir`;
active-MAC/backend-flag support in `sweep_lm.py`; `diagnose_slow_learning.py`;
`analyze_research.py` → `analysis/research/REPORT.md`, tables, and
`analysis/research/research_pilot.png`. CPU pilot runs are exploratory
(2,000 steps, 2 seeds where compute allows); full 4-seed 5,000-step sweeps
need CPU/GPU credits (see `.github/SPONSORSHIP.md`). These pilot artifacts
and calibrated-asymmetric-init material are deliberately excluded from the
paper, which reports only the locked 40-run sweep.

**Measured pilot (`iso_total_724`, 2,000 steps, 2 seeds, protocol 2, CPU):**
calibrated asymmetric initialization (`kronecker_cal_r6`) reaches
**35.79 ± 0.39** validation ppl, versus **36.52 ± 0.45** (`dense186`),
**37.86 ± 0.49** (`dense_moe23`), and **41.07 ± 0.84** (`lowrank_r6`). It
beats all three stored-parameter-matched controls on both seeds. The locked
asymmetric-init equal-active Kronecker `r=6` run at step 2,000 is
32.87/32.86, so calibrated asymmetric initialization trails by
**+2.92 ± 0.39**; that cross-budget comparison is not LR-schedule-matched
(2,000-step OneCycle vs locked 5,000-step OneCycle). Pilot configs are
stored-parameter-matched, not compute-matched.

**Measured architecture pilot (`architecture`, 2,000 steps, 2 seeds, protocol
2, CPU):** `res_r4_res2` achieved **35.17 ± 0.85** and `monarch_r6` **35.22 ±
0.53** versus the calibrated anchor **35.79 ± 0.39**, both winning on both
seeds and beating `dense186` (36.52 ± 0.45) and `dense_moe23` (37.86 ± 0.49).
`scale_r6` reached 35.41 ± 0.28 (1/2 seeds) and `hybrid_r5_d30` 36.51 ± 0.70.
`res_r4_res2` uses 195,712 active MACs versus 273,920 for the anchor; these
are exploratory 2-seed pilots. Validated across all presets: 18 research
JSONs, 0 errors.

## Phase 5 — Memory tier v2 📋 (Colab + CPU-RAM hybrid)

Built already: PEER-lite product-key memory (`peer.py`) + collision and
zero-forgetting injections probes (`train_peer.py`, CPU). Remaining, in order:

1. **Compositional N-gram hash embeddings** (entity memory at the input layer)
   — CPU-feasible: 4 independent hash tables summed, mmap'd, INT8; acceptance:
   fact-recall eval (TriviaQA-style synthetic entity probes) improves without
   FLOPs increase. Files: `kronecker/ngram.py`, `train_ngram.py`.
2. **Sparse outliers S**: W_eff = Σ_r A⊗B + S per expert. Start **block-sparse
   (16×16 tiles)** not CSR (unstructured CSR is slower than dense on GPUs);
   grow/prune S with RigL-style top-k magnitude moves every N steps.
   Acceptance: +1–2% params recover ≥50% of the equal-param quality gap
   measured in phase 4. CPU-tractable at toy scale: `kronecker/outliers.py`.
3. **Recursive looping block** (2–3 weight-shared passes) with loop-specific
   RMSNorms + step embeddings. Acceptance: GSM8K-style arithmetic toy improves
   at equal params. `kronecker/recurrent.py`.
4. **LRU hot-cache + prefetch** — meaningful only with a GPU + host-RAM split;
   benchmark harness extends `colab/`.

## Phase 6 — Fused Triton kernels 📋 (CUDA-only venue)

The functional core (`kron.kronecker_apply`, rank-broadcast `_apply3`) is the
kernel spec. Work items:

1. forward kernel: per-(expert-group) program id → load A,B[,C] slices once
   into SRAM → two chained dots → rank-sum → scatter; SiLU·up fused at the
   elementwise stage
2. backward kernel with **activation recomputation** (recompute A·X in SRAM;
   never save intermediates to HBM)
3. acceptance (already scaffolded): CPU `torch.autograd.gradcheck`-style
   agreement ≤1e-5 in FP64 vs the tested reference; parity with
   `kronecker_apply` outputs; wall-clock target ≥ dense-MoE at equal active
   FLOPs (the unfused einsum path is currently ~4× slower on CPU — the memory
   win is proven, the speed win is exactly what this phase must deliver)
4. then: optional FP8/bf16 bank storage, INT4/INT8 table quantization

## Phase 7 — Post-training & serving 📋 (cloud territory)

- 2-phase curriculum (structure/code warmup → factual injection), split
  optimizers (AdamW banks + SparseAdam tables — pattern already in
  `train_peer.py`)
- SFT/GRPO with **frozen fact tables** (rationale + injection mechanics tested
  in `train_peer.py` phase B)
- inference runtime: continuous batching + MTP draft decode; KV cache budget
  via GQA (`transformer.py` attention is a swappable slot)
- fault tolerance: async checkpoints + spike rollback (generic, any trainer)

## Phase 8 — Publication 🔄 (paper source + posts prepared; submission pending)

Done: runnable math + gates + honest limitations + prior-art positioning, CI
badge, `ARCHITECTURE.md`, locked 40-run study and `analysis/REPORT.md`,
diagnostic + Pareto + training/lineage figures, CC-BY-4.0 paper source with
author-identified arXiv variant (`paper/arxiv.tex`) and anonymized
double-blind ICLR-style variant (`paper/doubleblind.tex`), reproducibility
statement/commands, Substack/LinkedIn drafts plus a WhatsApp peer-review note
in `posts/`, and GitHub-only funding config (`.github/FUNDING.yml`,
`.github/SPONSORSHIP.md`).
Pending: user pushes via GitHub Desktop and submits arXiv/conference; author
identity for the arXiv block and venue choice remain the maintainer's call
(do not fabricate). Remaining research before a stronger claim: fused Triton
kernels, longer/isoFLOP runs, and quantized baselines (see paper Limitations).

---

## Hardware matrix — what runs where

| task | this Mac (CPU) | Colab T4 | multi-GPU |
|---|---|---|---|
| phases 1–3, R tests, PEER probes | ✅ proven | ✅ | — |
| phase 4 (5M-param LM, 5 backends) | overnight-possible | ✅ comfortable | — |
| phase 5 items 1–3 | toy scale | ✅ | — |
| phase 6 Triton kernels | ✗ (no CUDA) | ✅ | faster dev |
| anything ≥ 500M params | ✗ | ✗ | required |

## Standing rules for every phase

1. new claim ⇒ new runnable check (script exit code or pytest) — no prose-only
   claims in this repo
2. negative results stay in, attributed to mechanism (see the two "finding"
   notes above)
3. wall-clock claims only on the hardware that can earn them (CUDA), never
   extrapolated from CPU
