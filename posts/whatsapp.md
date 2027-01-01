Hi — could I ask for a quick peer-review read of a short, honest ML result?

Repo + paper source: https://github.com/shaunak-prog/Kronecker-MoE

Paper: “Kronecker-Factorized Mixture-of-Experts at Matched Parameter and Compute Budgets: Memory Efficiency without a Compute Advantage.”

What it is: a from-scratch Kronecker-factorized MoE (dense expert matrix W replaced by Σ_r A_r⊗B_r, 44× smaller stored FFN excluding routers / 42× including routers, at this geometry). I ran 40 deterministic TinyStories runs: 5 backends × equal-total (~632K params) vs equal-active (~271K MACs/token/layer) × 4 seeds × 5k steps. Key results:
• equal total: Kronecker 27.17±0.19 vs dense 27.25±0.18 ppl — −0.08±0.35, 2/4 seeds, statistically weak;
• equal active: dense-MoE 22.16 < dense 23.87 < Kronecker 25.46 (+1.59 vs dense, +3.30 vs dense-MoE, 0/4);
• zero dead experts, all models still improving at 5k, no quantized baselines, 4/40 runs CUDA with timing disclosed.

Where I'd value your eyes most: (1) is the equal-total tie framing statistically fair with n=4? (2) does the equal-active capacity accounting make sense to you? (3) any overclaim or missing control you'd flag before submission? The analysis report is analysis/REPORT.md; paper is in paper/. Happy to send the 2-page summary or walk through the code. Thanks!
