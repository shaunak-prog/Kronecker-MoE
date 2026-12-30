# Roadmap — Kronecker-MoE, from CPU proof to deployable model

End-to-end engineering plan for the architecture, written so every phase is
checkable: each entry lists **what it is, why it matters, the files that
implement it, acceptance criteria, and where it can run**. Phases 0–3 and the
R-line are **done and verified on a 2019 laptop CPU**; everything beyond needs
a CUDA box (free Colab T4 suffices for most).

```
Legend: ✅ done & tested here | 🔜 harness ready, needs compute | 📋 designed, not built
```

| Phase | Deliverable | Status |
|---|---|---|
| 0 | Repo, packaging, CPU-only CI | ✅ |
| 1 | Math proof: identity, gradients, memory | ✅ `verify_math.py` |
| 2 | Core 2-factor layer: banks, router, init, SwiGLU | ✅ `kronecker/layer.py`, 72 tests |
| 3 | Trainability gates + benchmark tables | ✅ `train_toy.py`, `bench.py` |
| R | Extension lineages V1 (flat 3-factor) & V2 (hierarchical) | ✅ implemented + tested |
| 4 | Mini-LM loss-per-param study | 🔜 runs here overnight / Colab |
| 5 | Memory tier v2 (N-gram, outlier S, recursion) | 📋 Colab/CUDA |
| 6 | Fused Triton kernels + custom backward | 📋 CUDA only |
| 7 | Post-training (curriculum, SFT/RL) & serving | 📋 cloud |
| 8 | Publication & community release | 🔄 partial (this repo) |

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
mix of hierarchy, `--top-k-domains` small flag).

## Phase 4 — Mini-LM comparison study 🔜 (the first real science)

**Goal:** validation-loss-per-parameter and per-active-parameter curves at
equal VRAM: kronecker(2f) vs kronecker3 vs kronecker-hier vs dense-MoE vs
dense, TinyStories word-level.

Harness exists: `train_lm.py --ffn <backend> --data tinystories --steps N`
(verified: 16 MB TinyStories head, ppl 3015→295 in 150 CPU steps; results →
`results/lm_*.json`). Matched two-regime, multi-seed driver:
`sweep_lm.py --data tinystories --steps 5000` (5 backends × 2 regimes ×
seeds {0,1,2,3}; protocol 2 = deterministic eval, jitter off, fixed 128-window
validation subset, paired batch stream per seed; `--resume` skips valid
results and rejects stale protocols/configs). On Colab, mount Drive at
`/content/drive` and `sweep_lm.py --backup-dir auto` (default) mirrors every
run + summary JSON to `/content/drive/MyDrive/kron_moe_results` atomically and
`--resume` restores missing results on a fresh runtime (plain local folders
are never mistaken for a mounted Drive; `--backup-dir none` disables).

Acceptance criteria:
- ≥5k steps × 5 backends on a T4/L4 (Colab) or this Mac overnight at 10× smaller step count
- equal **total** params AND equal **active** FLOPs comparisons, reported separately
- verdict gate: compression wins only if the loss gap at equal *VRAM* is small
  (target: <0.5 ppl vs dense-MoE at 50–100× smaller FFN footprint); if it
  loses, we say so — that IS the finding

Also here: bank-cosine-similarity specialization telemetry over training
(`layer.telemetry` extended with slice-similarity sampling — small CPU task).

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

## Phase 8 — Publication 🔄

Done: this repo (runnable math + gates + honest limitations + prior-art
positioning), CI badge, `ARCHITECTURE.md`. Next: blog post / HN Show / r/LocalLLaMA
after Phase 4 numbers exist; arXiv only once isoFLOP curves are in (per the
blueprint's own advice: unbenchmarked architecture posts get ignored).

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
