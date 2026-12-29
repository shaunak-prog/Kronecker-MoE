# Architecture Notes

Design of the Kronecker-MoE block, the conventions we chose (and why), and the
training recipe encoded in this repo. Read the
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
- **Asymmetric (default)**: `A ~ N(0, 1/√n1)`, `B ~ N(0, 1e-3)` — LoRA-style.
  Measured effect in `tests/test_layer.py`: ∇B is **13.8×** larger at step 0
  (deterministic across seeds), while ∇A stays intentionally quiet until B
  grows. Phase-ordered learning beats paralysis.
- **Weight decay**: halved vs standard recipes (0.02 default): `λ‖A‖²+λ‖B‖²`
  over-shrinks the *product*; the notes suggest 0.01–0.05.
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
python train_lm.py --ffn kronecker --data tinystories --steps 4000   # overnight
```
