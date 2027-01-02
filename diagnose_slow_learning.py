#!/usr/bin/env python3
"""Diagnose the slow-start hypothesis for Kronecker banks.

The asymmetric initialization deliberately shrinks the trailing bank B to
std=1e-3, so the effective product W = sum_r A_r (x) B_r starts ~100-150x
smaller than PyTorch's default dense Linear initialization.  The calibrated
asymmetric initialization keeps A Xavier-ish and scales B so the effective
product matches dense default entry variance (1/(3 fan_in)).

This script measures, without training by default:
  * effective product RMS of every projection vs dense default RMS,
  * step-0 gradient norm split by parameter group,
  * optionally a short training probe (--steps) with validation loss telemetry.

Usage:
    python diagnose_slow_learning.py
    python diagnose_slow_learning.py --steps 300 --configs kronecker_cal_r6,kronecker_r6
    python diagnose_slow_learning.py --out results/diagnostics/slow_learning.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from kronecker import MiniLM, pick_device, setup_cpu_threads
from kronecker.dims import swiglu_shapes
from kronecker.init import dense_default_std
from train_lm import (
    AUX_ALPHA,
    GRAD_CLIP,
    WEIGHT_DECAY,
    VAL_EVAL_WINDOWS,
    VAL_SUBSET_SEED,
    build_vocab,
    encode,
    load_tinystories,
    synth_corpus,
)


def build_configs(model: str = "kronecker-cal") -> dict:
    """Return the diagnostic config table keyed by readable name."""
    base = dict(n_experts=8, rank=2, r_shared=1, top_k=2, jitter=0.1)
    cfg = {
        "dense_66": ("dense", 66, {}),
        "dense_186": ("dense", 186, {}),
        "dense_704": ("dense", 704, {}),
        "dense_moe_8": ("dense-moe", 8, dict(n_experts=8, top_k=2, jitter=0.1)),
        "dense_moe_23": ("dense-moe", 23, dict(n_experts=8, top_k=2, jitter=0.1)),
        "dense_moe_352": ("dense-moe", 352, dict(n_experts=8, top_k=2, jitter=0.1)),
        "kronecker_r2": ("kronecker", 352, dict(base, rank=2)),
        "kronecker_r6": ("kronecker", 352, dict(base, rank=6)),
        "kronecker_cal_r2": ("kronecker-cal", 352, dict(base, rank=2)),
        "kronecker_cal_r6": ("kronecker-cal", 352, dict(base, rank=6)),
        "lowrank_r2": ("lowrank-moe", 352, dict(base, rank=2)),
        "lowrank_r6": ("lowrank-moe", 352, dict(base, rank=6)),
    }
    if model and model != "all":
        wanted = [x.strip() for x in model.split(",") if x.strip()]
        keep = {}
        for name in wanted:
            if name in cfg:
                keep[name] = cfg[name]
            else:
                # allow backend:rank shorthand
                alias = {
                    "kronecker": "kronecker_r2", "kronecker-cal": "kronecker_cal_r2",
                    "lowrank-moe": "lowrank_r2", "dense": "dense_66",
                    "dense-moe": "dense_moe_8",
                }
                if name in alias:
                    keep[alias[name]] = cfg[alias[name]]
                else:
                    raise SystemExit(f"unknown config {name!r}; known: {sorted(cfg)}")
        cfg = keep
    return cfg


def _rms(t: torch.Tensor) -> float:
    return t.detach().pow(2).mean().sqrt().item()


def _effective_rms(ffn: torch.nn.Module, pname: str,
                   d_model: int = 128, d_ff: int = 352) -> tuple[float, float]:
    """Return (effective product RMS, dense-default reference RMS) for a projection."""
    shapes = swiglu_shapes(d_model, d_ff)
    s = shapes[pname]
    ref = dense_default_std(s.d_in)
    if hasattr(ffn, "A") and pname in ffn.A:
        rank = getattr(ffn, "rank", ffn.A[pname].shape[-3])
        return (math.sqrt(rank) * _rms(ffn.A[pname]) * _rms(ffn.B[pname]), ref)
    if hasattr(ffn, "experts") and hasattr(ffn.experts[0], pname) \
            and hasattr(getattr(ffn.experts[0], pname), "U"):
        lin = getattr(ffn.experts[0], pname)
        return (math.sqrt(lin.rank) * _rms(lin.U) * _rms(lin.V), ref)
    if hasattr(ffn, "experts"):
        w = getattr(ffn.experts[0], pname).weight
        return (_rms(w), ref)
    w = getattr(ffn, pname).weight
    return (_rms(w), ref)


def init_stats(model: MiniLM, d_model: int = 128, d_ff: int = 352) -> dict:
    out = {}
    for pname in ("gate", "up", "down"):
        eff, ref = _effective_rms(model.blocks[0].ffn, pname, d_model, d_ff)
        out[f"rms_{pname}"] = eff
        out[f"dense_ref_{pname}"] = ref
        out[f"ratio_{pname}"] = eff / max(ref, 1e-12)
    out["rms_mean"] = sum(out[f"rms_{p}"] for p in ("gate", "up", "down")) / 3
    out["dense_ref_mean"] = sum(
        out[f"dense_ref_{p}"] for p in ("gate", "up", "down")) / 3
    out["ratio_mean"] = out["rms_mean"] / out["dense_ref_mean"]
    ffn = model.blocks[0].ffn
    if hasattr(ffn, "A"):
        out["bank_A_rms"] = sum(_rms(ffn.A[p]) for p in ("gate", "up", "down")) / 3
        out["bank_B_rms"] = sum(_rms(ffn.B[p]) for p in ("gate", "up", "down")) / 3
    return out


def _param_group(name: str) -> str:
    if ".res_U." in name:
        return "res_U"
    if ".res_V." in name:
        return "res_V"
    if ".A." in name:
        return "bank_A"
    if ".B." in name:
        return "bank_B"
    if ".C." in name:
        return "bank_C"
    if name.endswith(".U"):
        return "lowrank_U"
    if name.endswith(".V"):
        return "lowrank_V"
    if "router" in name or ".coarse." in name or ".fine" in name:
        return "router"
    if ".ffn." in name:
        return "ffn_other"
    return "trunk_embed"


def grad_group_norms(model: MiniLM) -> dict:
    groups: dict[str, list[float]] = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        groups.setdefault(_param_group(name), []).append(
            float(p.grad.detach().pow(2).sum()))
    return {k: math.sqrt(sum(v)) for k, v in sorted(groups.items())}


def param_group_rms(model: MiniLM) -> dict:
    """Current per-group parameter RMS (factor/product scale telemetry)."""
    groups: dict[str, list[float]] = {}
    for name, p in model.named_parameters():
        groups.setdefault(_param_group(name), []).append(
            float(p.detach().pow(2).sum()))
    return {k: math.sqrt(sum(v) / max(1, sum(
        q.numel() for n, q in model.named_parameters()
        if _param_group(n) == k))) for k, v in sorted(groups.items())}


def _make_model(ffn: str, d_ff: int, kw: dict, vocab_size: int) -> MiniLM:
    torch.manual_seed(0)
    return MiniLM(vocab_size=vocab_size, d_model=128, n_layers=2, n_heads=4,
                  d_ff=d_ff, ffn=ffn, ffn_kwargs=kw, aux_alpha=AUX_ALPHA)


def run_init_and_grad(name: str, ffn: str, d_ff: int, kw: dict) -> dict:
    model = _make_model(ffn, d_ff, kw, vocab_size=3000)
    stats = {"config": {"ffn": ffn, "d_ff": d_ff, "ffn_kwargs": kw},
             "total_params": model.num_params(),
             "ffn_params": sum(p.numel() for n, p in model.named_parameters()
                               if ".ffn." in n),
             "init": init_stats(model, d_ff=d_ff)}
    # step-0 gradient probe on a fixed random batch (no data download needed)
    torch.manual_seed(123)
    ids = torch.randint(2, 3000, (16, 65))
    model.train()
    _, losses = model(ids[:, :-1], ids[:, 1:])
    losses["total"].backward()
    stats["grad_groups_l2"] = grad_group_norms(model)
    stats["step0_loss"] = float(losses["total"].detach())
    return stats, model


def probe_train(model: MiniLM, steps: int, data: str = "tinystories",
                lr: float = 1.5e-3, eval_every: int = 100) -> dict:
    device = pick_device()
    model.to(device)
    if data == "tinystories":
        words = load_tinystories()
    else:
        words = synth_corpus(60_000, seed=0)
    vocab_map, vocab_list = build_vocab(words, 3000)
    data_t = encode(words, vocab_map, stride=64, seq=64)
    n_val = max(16, data_t.shape[0] // 10)
    train_set, val_set = data_t[n_val:], data_t[:n_val]
    n_eval = min(VAL_EVAL_WINDOWS, val_set.shape[0])
    eg = torch.Generator().manual_seed(VAL_SUBSET_SEED)
    idx = torch.randperm(val_set.shape[0], generator=eg)[:n_eval]
    val_eval = val_set[idx].to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    # Capture residual-branch output scale without changing the model forward.
    branch_rms: dict[str, float] = {}
    hooks = []
    for bi, block in enumerate(model.blocks):
        def _hook(mod, inp, out, bi=bi):
            with torch.no_grad():
                branch_rms[f"block{bi}_ffn_output_rms"] = float(
                    out.pow(2).mean().sqrt())
        hooks.append(block.ffn.register_forward_hook(_hook))
    gen = torch.Generator().manual_seed(0)
    curve = []
    t0 = time.perf_counter()
    for step in range(steps):
        model.train()
        bidx = torch.randint(0, train_set.shape[0], (16,), generator=gen)
        win = train_set[bidx].to(device)
        _, losses = model(win[:, :-1], win[:, 1:])
        opt.zero_grad(set_to_none=True)
        losses["total"].backward()
        is_eval = (step % eval_every == 0 or step == steps - 1)
        gnorms = grad_group_norms(model) if is_eval else None
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        sch.step()
        if is_eval:
            train_ce = float(losses["ce"].detach())
            train_branch = dict(branch_rms)
            model.eval()
            with torch.no_grad():
                _, vl = model(val_eval[:, :-1], val_eval[:, 1:])
                val_ce = float(vl["ce"])
            eval_branch = dict(branch_rms)
            curve.append({
                "step": step, "train_ce": train_ce,
                "val_ce": val_ce, "val_ppl": math.exp(val_ce),
                "grad_groups_l2": gnorms,
                "param_group_rms": param_group_rms(model),
                "branch_rms_train": train_branch,
                "branch_rms_eval": eval_branch,
            })
    for h in hooks:
        h.remove()
    return {"curve": curve, "secs": time.perf_counter() - t0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="dense_66,kronecker_r2,kronecker_cal_r2,"
                    "dense_704,kronecker_r6,kronecker_cal_r6,lowrank_r6",
                    help="comma list or 'all'; see build_configs()")
    ap.add_argument("--steps", type=int, default=0,
                    help="run a short training probe for this many steps")
    ap.add_argument("--data", choices=["tinystories", "synthetic"],
                    default="tinystories")
    ap.add_argument("--out", default="results/diagnostics/slow_learning.json")
    args = ap.parse_args()
    setup_cpu_threads()
    configs = build_configs(args.configs)
    results = {}
    for name, (ffn, d_ff, kw) in configs.items():
        stats, model = run_init_and_grad(name, ffn, d_ff, kw)
        if args.steps > 0:
            stats["probe"] = probe_train(model, args.steps, data=args.data)
        results[name] = stats
        init = stats["init"]
        print(f"{name:18s} total={stats['total_params']:>9,d} "
              f"ffn={stats['ffn_params']:>8,d} "
              f"init_ratio={init['ratio_mean']:.3f} "
              f"rms={init['rms_mean']:.4f} (dense ref {init['dense_ref_mean']:.4f})")
        print("   grad_l2:", {k: round(v, 4) for k, v in stats["grad_groups_l2"].items()})
        if args.steps > 0:
            c = stats["probe"]["curve"]
            print(f"   probe {args.steps} steps: train {c[-1]['train_ce']:.3f} "
                  f"val {c[-1]['val_ce']:.3f} ppl {c[-1]['val_ppl']:.2f} "
                  f"({stats['probe']['secs']:.1f}s)")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, indent=1, allow_nan=False)
    os.replace(tmp, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    raise SystemExit(main())
