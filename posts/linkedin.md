New paper: “Kronecker-Factorized Mixture-of-Experts: Memory Efficiency Under Matched Compute Budgets.”

I built a from-scratch Kronecker-MoE (replace dense expert matrices with rank-r sums of Kronecker products, never materializing the effective matrix; 44× smaller stored FFN excluding routers, 42× including routers, at this geometry) and ran a frozen 40-run TinyStories study: 5 backends × 2 matched regimes × 4 seeds × 5,000 steps, deterministic evaluation.

What came out:

• Equal total parameters (~632K): Kronecker has the lowest mean validation perplexity (27.17 vs 27.25 for dense), but the paired gap is only −0.08 ± 0.35 with 2/4 seeds winning — statistically weak.
• Equal active MACs (~271K/token/layer): dense-MoE wins clearly (22.16), dense is second (23.87), Kronecker is third (25.46; +1.59 vs dense, +3.30 vs dense-MoE). Every seed agrees.
• Kronecker is on the low-storage end of the memory/quality Pareto frontier; dense/dense-MoE extend it at 1.5–3.8× more storage.
• Multiple measured factors accompany the compute-matched gap: the original asymmetric init starts the effective product ~50–100× below dense RMS with near-zero bank gradients; Kronecker touches 14.4× fewer active weight entries and stores 15.1× fewer FFN params than dense-MoE at equal MACs; unfused small GEMMs are ~2.9× slower on CPU; and 39/40 runs are still improving at step 5,000 (underfit).
• Routing is healthy: zero dead experts in final eval across all 40 runs.

I added V3 calibrated asymmetric init (matches dense-default product variance analytically and empirically while staying asymmetric), an exact iso-storage low-rank control, and isolated post-Phase-4 pilots in a separate results directory so the locked study stays frozen. In the 2,000-step, 2-seed iso-total pilot (~724K params), V3 `r=6` scored 35.79 ± 0.39 ppl versus 36.52 ± 0.45 for total-matched dense, 37.86 ± 0.49 for total-matched dense-MoE, and 41.07 ± 0.84 for the iso-storage low-rank control; it beat all three on both seeds but trailed the locked old-init Kronecker at step 2,000 (+2.92 ± 0.39, not LR-schedule-matched). The pilot is stored-parameter-matched, not compute-matched, and is excluded from the paper. Limitations of the locked study: small scale (0.6–2.7M params), 4 seeds, no quantized baselines, mixed CPU/CUDA timing disclosed — no GPU wall-clock claim. Offloading, external memory tables, multi-GPU communication, cost-per-capacity comparisons, and edge/robotics/sovereign deployments remain untested engineering hypotheses, not claims from this study.

Code (MIT): https://github.com/shaunak-prog/Kronecker-MoE
Paper source (CC-BY-4.0, arXiv + double-blind variants) and all 40 run JSONs are in the repo.

If useful, support is GitHub Sponsors only: https://github.com/sponsors/shaunak-prog — it funds compute for longer sweeps and fused kernels, not favorable results.

#MachineLearning #MoE #Kronecker #LLM #Reproducibility #OpenSource
