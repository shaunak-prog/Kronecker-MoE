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
from kronecker.dims import (PRESETS, kron_pair, kron_triple, profile,
                            profile_hier)
from kronecker.toy import make_overfit_batch

MB = lambda t: t.numel() * t.element_size() / 1e6


def kron_flops_per_token(d_out, d_in, rank, factors=2):
    if factors == 2:
        (m1, n1), (m2, n2) = kron_pair(d_out, d_in)
        return 2 * rank * (m1 * n1 * n2 + m1 * m2 * n2)
    (m1, n1), (m2, n2), (m3, n3) = kron_triple(d_out, d_in)
    return 2 * rank * (m1 * n1 * n2 * n3 + m1 * m2 * n2 * n3 + m1 * m2 * m3 * n3)


def dense_flops_per_token(d_out, d_in):
    return 2 * d_out * d_in


def design_table() -> str:
    rows = ["| lineage | config | d_model x d_ff | experts (virtual) | dense-MoE FFN params | Kron FFN params | compression | Kron FLOPs/tok (gate, per rank) | dense FLOPs/tok |",
            "|---|---|---|---|---|---|---|---|---|"]
    for name, c in PRESETS.items():
        for label, factors in [("2-factor (CORE)", 2), ("3-factor (V1)", 3)]:
            p = profile(c["d_model"], c["d_ff"], c["n_experts"], c["rank"],
                        c["r_shared"], c["top_k"], factors=factors)
            kf = kron_flops_per_token(c["d_ff"], c["d_model"], c["rank"], factors)
            df = dense_flops_per_token(c["d_ff"], c["d_model"])
            rows.append(
                f"| {label} | {name} | {c['d_model']} x {c['d_ff']} | {c['n_experts']} | "
                f"{p['dense_moe_ffn_params']/1e6:.2f}M | "
                f"{p['kronecker_ffn_params']/1e6:.3f}M | {p['compression_vs_dense_moe']:.0f}x | "
                f"{kf/1e6:.2f}M | {df/1e6:.2f}M |")
    for label, cfg in [
        ("hier (V2) toy", dict(d_model=64, d_ff=128, n_domains=4, n_specialists=4)),
        ("hier (V2) llama-like", dict(d_model=4096, d_ff=14336, n_domains=32, n_specialists=32)),
    ]:
        ph = profile_hier(cfg["d_model"], cfg["d_ff"], cfg["n_domains"],
                          cfg["n_specialists"])
        rows.append(
            f"| {label} | {cfg['d_model']} x {cfg['d_ff']} | "
            f"**{ph['virtual_experts']} from {ph['param_blocks']} blocks** | "
            f"{ph['dense_moe_ffn_params_same_virtual_experts']/1e6:,.2f}M | "
            f"{ph['hier_ffn_params']/1e6:.3f}M | {ph['compression_vs_dense_moe']:,.0f}x | "
            f"{kron_flops_per_token(cfg['d_ff'], cfg['d_model'], 1, 3)/1e6:.2f}M | "
            f"{dense_flops_per_token(cfg['d_ff'], cfg['d_model'])/1e6:.2f}M |")
    return "\n".join(rows)


def measured_table(args) -> str:
    device = pick_device()
    cfg = dict(vocab_size=4096, d_model=128, n_layers=2, n_heads=4, d_ff=352)
    ffn_kwargs = {
        "kronecker (2-factor)": dict(n_experts=8, rank=2, r_shared=1, top_k=2),
        "kronecker3 (V1 flat)": dict(n_experts=8, rank=2, r_shared=1, top_k=2),
        "kronecker-hier (V2)": dict(n_domains=8, n_specialists=4, r_base=1,
                                    top_k_specialists=2),
        "dense-moe baseline": dict(n_experts=8, top_k=2),
        "dense reference": {},
    }
    kind_of = {"kronecker (2-factor)": "kronecker",
               "kronecker3 (V1 flat)": "kronecker3",
               "kronecker-hier (V2)": "kronecker-hier",
               "dense-moe baseline": "dense-moe",
               "dense reference": "dense"}
    inputs = torch.randint(2, 4000, (8, 32), device=device)
    rows = ["| FFN backend | total params | FFN params | FFN MB (fp32) | fwd+bwd ms | fwd ms |",
            "|---|---|---|---|---|---|"]
    for label, kw0 in ffn_kwargs.items():
        kind = kind_of[label]
        device = pick_device()
        torch.manual_seed(0)
        kw = dict(kw0)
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
            f"| {label} | {model.num_params()/1e6:.3f}M | {ffn_params/1e6:.3f}M | "
            f"{ffn_params * 4 / 1e6:.2f} | {bw_ms:.1f} | {fw_ms:.1f} |")
        del model
    return "\n".join(rows)


def train_parity(args) -> str:
    """Same task, same steps, same trunk: does each compressed lineage learn?

    Two tasks: the overfit batch (trainability) and multi-domain facts with
    cross-domain ambiguous keys (usable capacity of each bank layout).
    """
    from kronecker.transformer import MiniLM as M
    from kronecker.toy import fact_accuracy, make_domain_fact_task
    archs = [
        ("kronecker (2-factor, CORE)", "kronecker",
         dict(n_experts=8, rank=2, r_shared=1, top_k=2, jitter=0.1)),
        ("kronecker3 (V1 flat 3-factor)", "kronecker3",
         dict(n_experts=8, rank=2, r_shared=1, top_k=2, jitter=0.1)),
        ("kronecker-hier (V2 tree)", "kronecker-hier",
         dict(n_domains=8, n_specialists=4, r_base=1, top_k_specialists=2, jitter=0.1)),
        ("dense-moe baseline", "dense-moe", dict(n_experts=8, top_k=2, jitter=0.1)),
    ]
    ov_in, ov_t = make_overfit_batch()
    df_in, df_t, df_vocab, _ = make_domain_fact_task(4, 4)
    rows = ["| backend | FFN params | overfit CE @300 | domain-fact acc @400 |",
            "|---|---|---|---|"]
    for label, kind, kw in archs:
        torch.manual_seed(0)
        model = M(vocab_size=48, d_model=64, n_layers=2, n_heads=4, d_ff=128,
                  ffn=kind, ffn_kwargs=kw)
        ffn_params = sum(p.numel() for n, p in model.named_parameters() if ".ffn." in n)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=300,
                                                  pct_start=0.1)
        for _ in range(300):
            _, losses = model(ov_in, ov_t)
            opt.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
        ov_ce = float(losses["ce"])
        torch.manual_seed(0)
        model = M(vocab_size=df_vocab, d_model=64, n_layers=2, n_heads=4,
                  d_ff=128, ffn=kind, ffn_kwargs=kw)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=400,
                                                  pct_start=0.1)
        for _ in range(400):
            _, losses = model(df_in, df_t)
            opt.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
        with torch.no_grad():
            lg, _ = model(df_in)
        acc = fact_accuracy(lg, df_t)
        rows.append(f"| {label} | {ffn_params/1e3:.1f}K | {ov_ce:.4f} | {acc*100:.1f}% |")
        del model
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
