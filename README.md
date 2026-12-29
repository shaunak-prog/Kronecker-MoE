# Kronecker-MoE

Mixture-of-Experts whose experts are **Kronecker-factorized parameter banks**,
trained from scratch — and everything in this repo proves the claims on a
plain CPU in minutes.

Instead of storing `E` dense expert matrices `W ∈ R^{d_ff × d_model}`
(Mixtral-style), store two compact banks `A (E, r, m1, n1)`, `B (E, r, m2, n2)`
and let each expert *be* a sum of Kronecker products `W_e = Σ_r A_er ⊗ B_er`.
The router picks experts by index; the forward pass never materializes `W`:

```
y = (Σ_r A_r ⊗ B_r) x   =   Σ_r reshape( A_r · reshape(x) · B_rᵀ )
```

At the notes' flagship size this replaces a **16.7M-parameter** 4096×4096
expert with **8,192 parameters** per rank pair — a 2,048× storage cut for the
weight matrix itself.

[![ci](https://github.com/shaunak-prog/Kronecker-MoE/actions/workflows/ci.yml/badge.svg)](https://github.com/shaunak-prog/Kronecker-MoE/actions)

## Quickstart (no GPU needed)

```bash
pip install torch numpy            # that's it
python verify_math.py              # ~1 min: identity + gradients + memory proof
python train_toy.py                # ~2 min: the two trainability gates
```

Expected on the last line of each: `ALL CLAIMS VERIFIED ✔` and
`RESULTS: {"overfit_one_batch": true, "fact_recall": true}`.

## What is actually proven here

### 1. The identity is exact and gradients flow through it (`verify_math.py`)

| check | result |
|---|---|
| reshape-einsum path vs `torch.kron` (FP64, incl. 14336×4096, r=1..4) | max rel-err **0.0** |
| same in FP32 | ≤ **5.5e-5** |
| BF16 factored path vs exact FP64 | within dense-BF16 quantization noise (≤3×) |
| bank gradients vs dense-materialized gradients (FP64) | match to **~1e-15** |
| grouped vs per-token-sliced gather forms | match to **~1e-14** |
| 4096×4096 expert, r=4: weight bytes | **67.1 MB materialized → 0.131 MB banks** |

### 2. It trains from scratch (`train_toy.py`)

| gate | config | result |
|---|---|---|
| Overfit one batch (32×23 random tokens) | 2-layer MiniLM, d=64, E=8, r=2, top-2, shared r=1 | CE **0.0022** in 600 steps |
| Memorize 48 key→value facts | same | **95.1%** acc, 0 dead experts, router entropy 0.62/2.08 |

The gate data uses unique sequence anchors — with naive random sequences the
birthday paradox puts an irreducible CE floor ≈ 0.02 at position 0, so a
"loss→0" gate would be unachievable for *any* architecture. (Discovered the
hard way; documented because it will bite anyone reimplementing this.)

### 3. Same task, ~19× fewer FFN parameters (`bench.py --with-train`)

| FFN backend | FFN params | overfit-one-batch CE @300 steps |
|---|---|---|
| Kronecker-MoE (E=8, r=2, top-2) | **20.6K** | 0.0061 |
| Dense-expert MoE (E=8, top-2) | 394.2K | 0.0059 |

Design-level compression at realistic shapes:

| config | dense-MoE FFN | Kron FFN | compression |
|---|---|---|---|
| toy128 (d=128, ff=352, E=8, r=2) | 1.08M | 0.026M | 44× |
| llama-like (d=4096, ff=14336, E=64, r=4) | 11,274M | 12.2M | 941× |

### 4. The memory tier behaves as the hybrid design claims (`train_peer.py`)

Compositional hashing (fixed 8,192-row budget, 8,192 facts):

| key structure | joint capacity | colliding facts |
|---|---|---|
| 1 head × 8192 | 8.2e3 | 4,545 |
| 2 heads × 4096 | 1.7e7 | 44 |
| 4 heads × 2048 | 1.8e13 | **0** |

Zero-forgetting injection (train 64 facts → inject 16 more, table-only writes):

| metric | value |
|---|---|
| injected facts learned | **100%** |
| non-colliding original facts, after injection | **95.1%** (unchanged) |
| original facts sharing a slot with an injected fact | 95% → 65% |

Translation: knowledge injection into a sparse key-value memory is *truly*
forgetting-free except exactly where keys collide — which the compositional
hashing table above shows you can drive to zero. This is the property dense
MLP weights cannot offer.

## Honest limitations

- **Slower per token on CPU.** FFN-only forward at d=128: Kronecker ~19ms vs
  dense ~3ms per 8×32 batch. Tiny chained bmm's waste both CPU BLAS and GPU
  Tensor Cores; the fused Triton kernel (SRAM-resident, sort-and-grouped) is
  the planned fix and the main open contribution. Memory/param wins are real
  today; wall-clock wins are a GPU-kernels story.
- **Toy scale.** Gates run at 0.25–0.6M total params; IsoFLOP scaling studies
  (30M–500M) are future work.
- **Memorization ceiling is real.** A rank-r Kronecker expert lives in a
  structured low-capacity subspace; this repo's answer is the hybrid (sparse
  memory tables for facts, banks for reasoning), probed in `train_peer.py`,
  not "more rank".
- TinyStories smoke run (`train_lm.py`) reaches ppl ~295 in 150 CPU steps;
  overnight runs are needed for the apples-to-apples loss-per-param curves.

## How it differs from prior work (read this before filing an issue)

- **MoKA** ([arXiv 2508.03527](https://arxiv.org/abs/2508.03527)),
  **AdaKron/MAdaKron**, **Kron-LoRA**, CDKA: Kronecker products as *PEFT
  adapters* on frozen pretrained models. Here the Kronecker banks **are** the
  experts, trained from scratch, inside a MoE routing stack.
- **MoBE** ([inclusionAI/MoBE](https://github.com/inclusionAI/MoBE)):
  post-hoc factorized *compression* of existing MoE checkpoints.
- **Switch/Mixtral/GShard**: token-level top-k routing over *dense* experts —
  we keep the routing, replace expert storage.
- **DeepSeekMoE / PKM / PEER**: fine-grained + shared experts and product-key
  memories — the ingredients our hybrid tier composes with Kronecker banks.

## Repo map

```
kronecker/
  kron.py         zero-materialization ops (the whole trick, ~90 lines)
  dims.py         rectangular factorization + parameter accounting
  init.py         asymmetric (LoRA-style) bank init
  router.py       FP32 top-k gating + Switch aux loss
  layer.py        KroneckerMoEMLP (SwiGLU, shared ranks, sort-and-group)
  baselines.py    DenseMoEMLP / DenseSwiGLUMLP for comparison
  transformer.py  MiniLM (pre-norm, RMSNorm, causal SDPA, tied head)
  peer.py         product-key memory + compositional hashing
  toy.py          trainability-gate tasks
verify_math.py    claims 1-2 (run this first)
train_toy.py      claim 3 gates + ablation flags
bench.py          claim 3 tables -> results/bench.md
train_peer.py     claim 4 probes -> results/peer.md
train_lm.py       mini-LM harness (synthetic | TinyStories)
tests/            52 pytest checks (identity, grads, invariants)
experiments/      ablation runner
colab/            GPU notebook (same code, T4)
ARCHITECTURE.md   the full design notes: conventions, numerics, recipes
```

## Ablations you can run right now

```bash
bash experiments/run_ablations.sh        # init/rank/aux/top-k grid -> results/ablations.md
python train_toy.py --init symmetric     # saddle-trap context (see ARCHITECTURE.md §4)
python train_toy.py --ffn dense-moe      # the Mixtral-style baseline
```

## Open questions (PRs and critiques welcome)

1. **Fused Triton forward/backward** keeping `B·X` in SRAM + activation
   recomputation — the wall-clock unlock. (CPU/MPS can't be the venue;
   help wanted on T4/4090/H100.)
2. Does 40–900× FFN compression survive **IsoFLOP scaling** at 30M–500M
   active params? The harness (`train_lm.py`) is ready; compute isn't (this
   laptop says no).
3. Best rank allocation: uniform `r` vs per-expert `r` vs learned rank
   budget? `dims.profile()` computes the trade for any choice.
4. Should the router use **2D Cartesian indices** (independent A/B selection,
   `N_A×N_B` virtual experts)? The sliced-op equivalence test
   (`kronecker_apply_sliced`) already supports it.

## License

MIT — see [LICENSE](LICENSE).
