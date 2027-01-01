#!/usr/bin/env python3
"""Trainability gates for the Kronecker-MoE FFN, from scratch, on CPU.

Gate 1 -- overfit-one-batch: a 2-layer MiniLM with a Kronecker-MoE FFN must
drive training loss to ~0 on one fixed batch within --steps. This is the
cheapest detector for the saddle-point trap: if asymmetric init or router
gradients are broken, loss stalls near ln(vocab).

Gate 2 -- factual recall: memorize random key->value bindings and keep the
router uncollapsed (entropy + load telemetry printed every block).

Usage (defaults run BOTH gates):
    python train_toy.py
    python train_toy.py --task overfit --steps 200
    python train_toy.py --init symmetric          # ablation the notes predict fails
    python train_toy.py --ffn dense-moe          # Mixtral-style baseline

Exit code 0 == gates passed. Non-zero == something is broken.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch

from kronecker import MiniLM, pick_device, setup_cpu_threads
from kronecker.toy import fact_accuracy, make_fact_task, make_overfit_batch


def build_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--task", choices=["overfit", "facts", "domainfacts", "both"],
                   default="both")
    p.add_argument("--ffn", choices=["kronecker", "kronecker3", "kronecker-hier",
                                     "kronecker-cal", "lowrank-moe",
                                     "dense-moe", "dense"], default="kronecker",
                   help="kronecker = CORE 2-factor; kronecker3 = V1 flat "
                        "3-factor; kronecker-hier = V2 A(base)/B(domain)/"
                        "C(specialist) tree routing; kronecker-cal = V3 "
                        "calibrated asymmetric init; lowrank-moe = iso-storage "
                        "low-rank dense control")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--fact-steps", type=int, default=800)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--aux-alpha", type=float, default=0.01)
    p.add_argument("--init", choices=["asymmetric", "symmetric", "kaiming",
                                      "calibrated"],
                   default="asymmetric")
    p.add_argument("--rank", type=int, default=2)
    p.add_argument("--experts", type=int, default=8)
    p.add_argument("--shared-ranks", type=int, default=1)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--domains", type=int, default=4, help="V2: 1st-level B blocks")
    p.add_argument("--specialists", type=int, default=4, help="V2: 2nd-level C blocks per domain")
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--d-ff", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gate-overfit-loss", type=float, default=0.01)
    p.add_argument("--gate-fact-acc", type=float, default=0.9)
    p.add_argument("--smoke", action="store_true",
                   help="run the loops but always exit 0 (CI smoke, not a gate)")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def make_model(args, vocab: int) -> MiniLM:
    if args.ffn == "kronecker":      # CORE: 2-factor banks
        ffn_kwargs = dict(n_experts=args.experts, rank=args.rank,
                          r_shared=args.shared_ranks, top_k=args.top_k,
                          init=args.init, jitter=0.1)
    elif args.ffn == "kronecker3":   # V1: flat 3-factor
        ffn_kwargs = dict(n_experts=args.experts, rank=args.rank,
                          r_shared=args.shared_ranks, top_k=args.top_k,
                          init=args.init, jitter=0.1)
    elif args.ffn == "kronecker-hier":  # V2: hierarchical 3-factor
        ffn_kwargs = dict(n_domains=args.domains, n_specialists=args.specialists,
                          r_base=max(1, args.shared_ranks),
                          top_k_specialists=args.top_k,
                          init=args.init, jitter=0.1)
    elif args.ffn == "kronecker-cal":   # V3: calibrated asymmetric init
        ffn_kwargs = dict(n_experts=args.experts, rank=args.rank,
                          r_shared=args.shared_ranks, top_k=args.top_k,
                          jitter=0.1)
    elif args.ffn == "lowrank-moe":
        ffn_kwargs = dict(n_experts=args.experts, top_k=args.top_k,
                          rank=args.rank, r_shared=args.shared_ranks,
                          jitter=0.1)
    elif args.ffn == "dense-moe":
        ffn_kwargs = dict(n_experts=args.experts, top_k=args.top_k, jitter=0.1)
    else:
        ffn_kwargs = {}
    torch.manual_seed(args.seed)
    model = MiniLM(
        vocab_size=vocab, d_model=args.d_model, n_layers=2, n_heads=4,
        d_ff=args.d_ff, ffn=args.ffn, ffn_kwargs=ffn_kwargs,
        aux_alpha=args.aux_alpha,
    )
    return model.to(pick_device())


def train(args, inputs, targets, vocab, steps, tag, log_every=50):
    device = pick_device()
    model = make_model(args, vocab=vocab)
    inputs, targets = inputs.to(device), targets.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)

    hist, t0 = [], time.perf_counter()
    for step in range(steps):
        model.train()
        _, losses = model(inputs, targets)
        loss = losses["total"]
        if not math.isfinite(loss.item()):
            print(f"  [{tag}] NaN/Inf loss at step {step} -> FAIL")
            return float("inf"), hist, model
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        scheduler.step()
        hist.append(loss.item())
        if not args.quiet and (step % log_every == 0 or step == steps - 1):
            extra = ""
            if hasattr(model.blocks[0].ffn, "telemetry"):
                t = model.telemetry()
                extra = (f" aux={t['block0_aux_loss']:.2f}"
                         f" H={t['block0_routing_entropy']:.2f}"
                         f" dead={t['block0_dead_experts']}")
            print(f"  [{tag}] step {step:4d}  loss {loss.item():7.4f}{extra}")
    dt = time.perf_counter() - t0
    model.eval()
    with torch.no_grad():
        _, final_losses = model(inputs, targets)
    ce = float(final_losses["ce"])
    print(f"  [{tag}] done in {dt:.1f}s ({steps / max(dt, 1e-6):.0f} steps/s) | "
          f"final CE {ce:.4f} (aux {float(final_losses['aux']):.2f})")
    return ce, hist, model


def gate_overfit(args) -> bool:
    print("\n== Gate 1: overfit ONE batch (loss -> ~%.3g) ==" % args.gate_overfit_loss)
    inputs, targets = make_overfit_batch()
    final, hist, model = train(args, inputs, targets, vocab=48, steps=args.steps,
                               tag="overfit")
    ok = final < args.gate_overfit_loss
    print(f"  final loss {final:.4f} -> {'PASS' if ok else 'FAIL'}"
          f" (threshold {args.gate_overfit_loss})")
    return ok


def gate_facts(args) -> bool:
    print("\n== Gate 2: memorize key->value facts (acc -> %.0f%%) ==" % (args.gate_fact_acc * 100))
    inputs, targets, vocab = make_fact_task()
    _, hist, model = train(args, inputs, targets, vocab=vocab,
                           steps=args.fact_steps, tag="facts")
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        logits, _ = model(inputs.to(device))
    acc = fact_accuracy(logits.cpu(), targets)
    t = model.telemetry()
    print(f"  fact accuracy {acc * 100:5.1f}%  "
          f"routing entropy {t['block0_routing_entropy']:.2f}/{t['block0_routing_entropy_max']:.2f}  "
          f"dead experts {t['block0_dead_experts']}")
    ok = acc >= args.gate_fact_acc
    print(f"  -> {'PASS' if ok else 'FAIL'} (threshold {args.gate_fact_acc * 100:.0f}%)")
    return ok


def gate_domainfacts(args) -> bool:
    """V2 showcase: multi-domain facts; hierarchical routing must SPECIALIZE
    (coarse picks match true domains) while learning the bindings."""
    print("\n== Gate 3: multi-domain facts"
          + (" (domain-routing telemetry shown)" if args.ffn == "kronecker-hier" else "")
          + " ==")
    from kronecker.toy import (domain_routing_consistency, make_domain_fact_task)
    inputs, targets, vocab, domains = make_domain_fact_task(args.domains, 4)
    _, hist, model = train(args, inputs, targets, vocab=vocab,
                           steps=args.fact_steps, tag="domainfacts")
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        logits, _ = model(inputs.to(device))
    acc = fact_accuracy(logits.cpu(), targets)
    print(f"  fact accuracy {acc * 100:5.1f}%")
    ok = acc >= args.gate_fact_acc
    if args.ffn == "kronecker-hier":
        layer = model.blocks[-1].ffn
        cons = domain_routing_consistency(layer, tuple(inputs.shape), domains)
        # TELEMETRY, not a gate: seeds range 25-75% here. The hierarchy makes
        # domain-conditioned capacity available, but task utility alone does
        # not force the coarse tier to align with the semantic domain labels
        # (contextualized hidden states let any partition solve this task).
        # Matches published MoE findings that expert identity != task semantics.
        print(f"  domain routing consistency {cons * 100:.1f}% (telemetry, seed-dependent)")
    print(f"  -> {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> int:
    args = build_args()
    setup_cpu_threads()
    print(f"ffn={args.ffn} init={args.init} d_model={args.d_model} d_ff={args.d_ff} "
          f"E={args.experts} r={args.rank} r_shared={args.shared_ranks} top_k={args.top_k}"
          + (f" domains={args.domains} specialists={args.specialists}"
             if args.ffn == "kronecker-hier" else ""))
    results = {}
    if args.task in ("overfit", "both"):
        results["overfit_one_batch"] = gate_overfit(args)
    if args.task in ("facts", "both"):
        results["fact_recall"] = gate_facts(args)
    if args.task == "domainfacts":
        results["domain_facts"] = gate_domainfacts(args)
    print("\nRESULTS:", json.dumps(results))
    if args.smoke:
        print("(smoke mode: gate thresholds ignored, exit 0)")
        return 0
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
