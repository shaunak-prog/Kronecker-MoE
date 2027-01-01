Hi — could you take a quick look at a short ML paper I wrote? It tests Kronecker-factorized MoE experts at matched parameter and compute budgets in a 40-run TinyStories study: 44× smaller stored FFN at this geometry, a statistically weak equal-total lead, and a clear equal-active deficit.

Code, 40 run JSONs, and paper source: https://github.com/shaunak-prog/Kronecker-MoE

I'd especially value your feedback on (1) whether the n=4 statistics are framed fairly, (2) the active-MAC capacity accounting, and (3) any overclaim or missing control. No rush — happy to send the PDF or walk through it. Thanks!
