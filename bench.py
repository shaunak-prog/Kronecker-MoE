#!/usr/bin/env python3
"""Claim 3 benchmark: Kronecker-MoE vs standard dense-expert MoE vs dense,
at matched shapes. Reports parameter, FLOP and wall-clock numbers.

    python bench.py            # fast, CPU, ~1 minute
    python bench.py --with-train   # + 300-step trainability parity probe

Writes results/bench.md (the README table's data source).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from kronecker import MiniLM, KroneckerMoEMLP, pick_device, setup_cpu_threads
from kronecker.dims import PRESETS, kron_pair, profile
from kronecker.toy import make_overfit_batch

MB = lambda t: t.numel() * t.element_size() / 1e6


def kron_flops_per_token(d_out, d_in, rank):
    (m1, n1), (m2, n2) = kron_pair(d_out, d_in)
    return 2 * rank * (m1 * n1 * n2 + m1 * m2 * n2)


def dense_flops_per_token(d_out, d_in):
    return 2 * d_out * d_in


def design_table() -> str:
    rows = ["| config | d_model x d_ff | E | r | top-k | dense-MoE FFN params | Kron FFN params | compression | Kron FLOPs/tok (per proj) | dense FLOPs/tok (per proj) |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for name, c in PRESETS.items():
        p = profile(c["d_model"], c["d_ff"], c["n_experts"], c["rank"],
                    c["r_shared"], c["top_k"])
        kf = kron_flops_per_token(c["d_ff"], c["d_model"], c["rank"])
        df = dense_flops_per_token(c["d_ff"], c["d_model"])
        rows.append(
            f"| {name} | {c['d_model']} x {c['d_ff']} | {c['n_experts']} | {c['rank']} | "
            f"{c['top_k']} | {p['dense_moe_ffn_params']/1e6:.2f}M | "
            f"{p['kronecker_ffn_params']/1e6:.3f}M | {p['compression_vs_dense_moe']:.0f}x | "
            f"{kf/1e6:.2f}M | {df/1e6:.2f}M |")
    return "\n".join(rows)


def measured_table(args) -> str:
    device = pick_device()
    cfg = dict(vocab_size=4096, d_model=128, n_layers=2, n_heads=4, d_ff=352)
    ffn_kwargs = {
        "kronecker": dict(n_experts=8, rank=2, r_shared=1, top_k=2),
        "dense-moe": dict(n_experts=8, top_k=2),
        "dense": {},
    }
    inputs = torch.randint(2, 4000, (8, 32), device=device)
    rows = ["| FFN backend | total params | FFN params | FFN MB (fp32) | fwd+bwd ms | fwd ms |",
            "|---|---|---|---|---|---|"]
    for kind in ("dense", "kronecker", "dense-moe"):
        torch.manual_seed(0)
        kw = dict(ffn_kwargs[kind])
        if kind != "dense":
            kw["jitter"] = 0.0
        model = MiniLM(ffn=kind, ffn_kwargs=kw, **cfg).to(device)
        ffn_params = sum(p.numel() for n, p in model.named_parameters()
                         if ".ffn." in n)
        # warmup
        for _ in range(3):
            logits, losses = model(inputs, inputs)
            losses["total"].backward()
        t0 = time.perf_counter()
        for _ in range(args.repeats):
            logits, losses = model(inputs, inputs)
            losses["total"].backward()
            model.zero_grad(set_to_none=True)
        bw_ms = (time.perf_counter() - t0) * 1e3 / args.repeats
        with torch.no_grad():
            t0 = time.perf_counter()
            for _ in range(args.repeats):
                model(inputs)
            fw_ms = (time.perf_counter() - t0) * 1e3 / args.repeats
        rows.append(
            f"| {kind} | {model.num_params()/1e6:.3f}M | {ffn_params/1e6:.3f}M | "
            f"{ffn_params * 4 / 1e6:.2f} | {bw_ms:.1f} | {fw_ms:.1f} |")
        del model
    return "\n".join(rows)


def train_parity(args) -> str:
    """Same task, same steps, same trunk: does the compressed FFN learn too?"""
    from kronecker.transformer import MiniLM as M
    inputs, targets = make_overfit_batch()
    rows = ["| FFN backend | final CE (300 steps) | FFN params |", "|---|---|---|"]
    for kind, kw in [("kronecker", dict(n_experts=8, rank=2, r_shared=1, top_k=2, jitter=0.1)),
                     ("dense-moe", dict(n_experts=8, top_k=2, jitter=0.1))]:
        torch.manual_seed(0)
        model = M(vocab_size=48, d_model=64, n_layers=2, n_heads=4, d_ff=128,
                  ffn=kind, ffn_kwargs=kw)
        ffn_params = sum(p.numel() for n, p in model.named_parameters() if ".ffn." in n)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=300,
                                                  pct_start=0.1)
        for _ in range(300):
            _, losses = model(inputs, targets)
            opt.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
        rows.append(f"| {kind} | {float(losses['ce']):.4f} | {ffn_params/1e3:.1f}K |")
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--with-train", action="store_true")
    args = ap.parse_args()
    setup_cpu_threads()

    md = ["# Benchmark: Kronecker-MoE vs dense-expert MoE vs dense FFN",
          "",
          f"torch {torch.__version__}, device: {pick_device()}, "
          f"date: {time.strftime('%Y-%m-%d')}",
          "",
          "## 1. Design-level parameter accounting (FFN experts only)",
          "",
          design_table(),
          "",
          "## 2. Measured end-to-end mini-LM (d_model=128, d_ff=352, L=2, batch 8x32)",
          "",
          measured_table(args)]
    if args.with_train:
        md += ["", "## 3. Trainability parity on the overfit-one-batch task",
               "", train_parity(args)]
    out = "\n".join(md) + "\n"
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "bench.md"), "w") as f:
        f.write(out)
    print(out)


if __name__ == "__main__":
    main()
