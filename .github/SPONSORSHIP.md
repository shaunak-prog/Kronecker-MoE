# Sponsoring Kronecker-MoE

Kronecker-MoE is an independent, open research project (MIT-licensed code,
CC-BY-4.0 paper). Sponsorship is currently handled **only through GitHub
Sponsors**:

- GitHub Sponsors: <https://github.com/sponsors/shaunak-prog>
- Repository funding config: [`.github/FUNDING.yml`](FUNDING.yml)

No Patreon, Ko-fi, Open Collective, bank transfer, or crypto addresses are
configured — please do not send money through any other channel claiming to
represent this project.

## What sponsorship supports

| Area | Concrete use |
|---|---|
| Compute | CPU hours for reproducible multi-seed sweeps; GPU time for fused-kernel and isoFLOP work (the current local machine has no CUDA/MPS) |
| Reproducibility | Re-running full sweeps on fresh machines, archival storage for result JSONs and paper builds |
| Writing & review | Turning measured results into careful, honestly-scoped papers and posts; external proofreading of statistical claims |

## What sponsorship will not change

- **Results stay honest.** Sponsorship does not buy favorable findings,
  favorable reviews, or omission of negative results. The equal-active loss,
  mixed-device timings, and tiny-GEMM wall-clock overhead stay in the paper
  and repository.
- **License stays open.** Code is MIT; the paper is CC-BY-4.0.
- **No sponsor influence on claims.** Your name is not attached to claims you
  did not review.

## Current needs (honest, prioritized)

1. **CUDA credits** for (a) fused Triton forward/backward kernels and (b)
   isoFLOP scaling runs at 5M–50M parameters. Both are blocked locally by the
   absence of a GPU.
2. **CPU credits** to finish the post-Phase-4 pilot sweeps (calibrated
   asymmetric init, iso-total baselines, low-rank iso-storage controls) across
   all four seeds at the full 5,000-step budget.
3. **No salary requests** at this stage; infrastructure and compute only.

## Enabling GitHub Sponsors (maintainer note)

Repository files can only *configure* the Sponsor button. To make it live,
the account owner (`shaunak-prog`) must:

1. Join GitHub Sponsors at <https://github.com/sponsors>.
2. Complete GitHub's identity/payout and tax steps.
3. Publish at least one sponsor tier (any amount, including $1/month).

Until those account-side steps are complete, the Sponsor button may point to
the profile page without an active tier. GitHub does not allow external
payment links in `FUNDING.yml` for this project; we intentionally keep
sponsorship GitHub-only for now.

## Transparency

Sponsorship received will be reported in the repository's release notes or
README ("Sponsorship" section) without amount details unless the sponsor asks
to be named. No sponsors exist as of this writing.
