# Benchmark: Kronecker-MoE vs dense-expert MoE vs dense FFN

torch 2.2.2, device: cpu, date: 2026-12-29

## 1. Design-level parameter accounting (FFN experts only)

| lineage | config | d_model x d_ff | experts (virtual) | dense-MoE FFN params | Kron FFN params | compression | Kron FLOPs/tok (gate, per rank) | dense FLOPs/tok |
|---|---|---|---|---|---|---|---|---|
| 2-factor (CORE) | toy64 | 64 x 128 | 8 | 0.20M | 0.010M | 20x | 0.01M | 0.02M |
| 3-factor (V1) | toy64 | 64 x 128 | 8 | 0.20M | 0.004M | 60x | 0.00M | 0.02M |
| 2-factor (CORE) | toy128 | 128 x 352 | 8 | 1.08M | 0.026M | 44x | 0.03M | 0.09M |
| 3-factor (V1) | toy128 | 128 x 352 | 8 | 1.08M | 0.008M | 156x | 0.02M | 0.09M |
| 2-factor (CORE) | llama_like | 4096 x 14336 | 64 | 11274.29M | 12.243M | 941x | 11.01M | 117.44M |
| 3-factor (V1) | llama_like | 4096 x 14336 | 64 | 11274.29M | 1.211M | 11887x | 3.28M | 117.44M |
| hier (V2) toy | 64 x 128 | **16 from 21 blocks** | 0.39M | 0.003M | 221x | 0.00M | 0.02M |
| hier (V2) llama-like | 4096 x 14336 | **1024 from 1057 blocks** | 180,388.63M | 5.942M | 111,582x | 0.82M | 117.44M |

## 2. Measured end-to-end mini-LM (d_model=128, d_ff=352, L=2, batch 8x32)

| FFN backend | total params | FFN params | FFN MB (fp32) | fwd+bwd ms | fwd ms |
|---|---|---|---|---|---|
| kronecker (2-factor) | 0.773M | 0.051M | 0.20 | 78.2 | 19.2 |
| kronecker3 (V1 flat) | 0.737M | 0.016M | 0.06 | 110.1 | 31.0 |
| kronecker-hier (V2) | 0.750M | 0.029M | 0.12 | 139.7 | 38.5 |
| dense-moe baseline | 2.886M | 2.165M | 8.66 | 47.1 | 10.6 |
| dense reference | 0.992M | 0.270M | 1.08 | 20.6 | 2.9 |

## 3. Trainability parity on the overfit-one-batch task

| backend | FFN params | overfit CE @300 | domain-fact acc @400 |
|---|---|---|---|
| kronecker (2-factor, CORE) | 20.6K | 0.0061 | 100.0% |
| kronecker3 (V1 flat 3-factor) | 7.6K | 0.0076 | 100.0% |
| kronecker-hier (V2 tree) | 12.1K | 0.0098 | 100.0% |
| dense-moe baseline | 394.2K | 0.0059 | 100.0% |
