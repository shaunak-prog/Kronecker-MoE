# Benchmark: Kronecker-MoE vs dense-expert MoE vs dense FFN

torch 2.2.2, device: cpu, date: 2026-12-29

## 1. Design-level parameter accounting (FFN experts only)

| config | d_model x d_ff | E | r | top-k | dense-MoE FFN params | Kron FFN params | compression | Kron FLOPs/tok (per proj) | dense FLOPs/tok (per proj) |
|---|---|---|---|---|---|---|---|---|---|
| toy64 | 64 x 128 | 8 | 2 | 2 | 0.20M | 0.010M | 20x | 0.01M | 0.02M |
| toy128 | 128 x 352 | 8 | 2 | 2 | 1.08M | 0.026M | 44x | 0.03M | 0.09M |
| llama_like | 4096 x 14336 | 64 | 4 | 2 | 11274.29M | 12.243M | 941x | 11.01M | 117.44M |

## 2. Measured end-to-end mini-LM (d_model=128, d_ff=352, L=2, batch 8x32)

| FFN backend | total params | FFN params | FFN MB (fp32) | fwd+bwd ms | fwd ms |
|---|---|---|---|---|---|
| dense | 0.992M | 0.270M | 1.08 | 20.2 | 2.9 |
| kronecker | 0.773M | 0.051M | 0.20 | 78.4 | 17.9 |
| dense-moe | 2.886M | 2.165M | 8.66 | 46.8 | 8.8 |

## 3. Trainability parity on the overfit-one-batch task

| FFN backend | final CE (300 steps) | FFN params |
|---|---|---|
| kronecker | 0.0061 | 20.6K |
| dense-moe | 0.0059 | 394.2K |
