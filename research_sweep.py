#!/usr/bin/env python3
"""Research sweep (post-Phase-4): iso-total baselines, calibrated asymmetric
init (V3), iso-storage low-rank control, and optimizer pilots.

This is deliberately SEPARATE from the locked Phase-4 sweep in ``sweep_lm.py``:
the five-backend x two-regime x seeds{0..3} protocol-2 results stay frozen for
comparability.  New experiments use their own tags, output directory
(``results/research/``), and config table below.

Presets
-------
  iso_total_724 : same ~724K total params as equal_active Kronecker r=6
                  - dense d_ff=186
                  - dense-moe d_ff=23
                  - kronecker-cal r=6  (V3 lineage, calibrated asymmetric init)
                  - lowrank-moe r=6    (exact same FFN storage as kron r=6)
  iso_total_632 : ~632K total params (equal_total point) controls
                  - kronecker-cal r=2
                  - lowrank-moe r=2
  calibrated    : calibrated asymmetric init (V3) at r=2 and r=6
                  (seeds 0..3 if desired)
  lowrank       : iso-storage low-rank controls at r=2 and r=6
  optimizer     : pilot calibrated asymmetric init (V3) r=6 with bank LR x3,
                  bank weight decay 0, longer warmup (10%) — optional knob test
  architecture  : V4 architecture variants at the ~724K iso-storage point:
                  calibrated Kron r=6 anchor, rank-wise Monarch permutations,
                  per-projection output scales, dense shared branch, and
                  per-expert low-rank residual

Examples:
    python research_sweep.py --preset iso_total_724 --seeds 0,1,2,3 --steps 5000 --resume
    python research_sweep.py --preset calibrated --seeds 0 --steps 2000 --resume
    python research_sweep.py --preset architecture --seeds 0 --steps 2000 --resume
    python research_sweep.py --preset iso_total_724 --dry
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys

import sweep_lm
import train_lm

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SEEDS = [0, 1, 2, 3]

_KW = dict(n_experts=8, rank=2, r_shared=1, top_k=2, jitter=0.1)


def _cfg(name, ffn, d_ff, kw, extra=None):
    return {"name": name, "ffn": ffn, "d_ff": d_ff, "ffn_kwargs": dict(kw),
            "extra": list(extra or [])}


PRESETS = {
    "iso_total_724": {
        "goal": "compare at ~724K total params (equal_active Kronecker r=6)",
        "anchor": "kronecker_cal_r6",
        "configs": [
            _cfg("dense186", "dense", 186, {}),
            _cfg("dense_moe23", "dense-moe", 23,
                 dict(n_experts=8, top_k=2, jitter=0.1)),
            _cfg("kronecker_cal_r6", "kronecker-cal", 352, dict(_KW, rank=6)),
            _cfg("lowrank_r6", "lowrank-moe", 352, dict(_KW, rank=6)),
        ],
    },
    "iso_total_632": {
        "goal": "compare at ~632K total params (equal_total point)",
        "anchor": "kronecker_cal_r2",
        "configs": [
            _cfg("kronecker_cal_r2", "kronecker-cal", 352, dict(_KW, rank=2)),
            _cfg("lowrank_r2", "lowrank-moe", 352, dict(_KW, rank=2)),
        ],
    },
    "calibrated": {
        "goal": "calibrated asymmetric init (V3) at r=2 (632K) and r=6 (724K)",
        "anchor": "kronecker_cal_r2",
        "configs": [
            _cfg("kronecker_cal_r2", "kronecker-cal", 352, dict(_KW, rank=2)),
            _cfg("kronecker_cal_r6", "kronecker-cal", 352, dict(_KW, rank=6)),
        ],
    },
    "lowrank": {
        "goal": "iso-storage low-rank dense-expert MoE controls",
        "anchor": "lowrank_r2",
        "configs": [
            _cfg("lowrank_r2", "lowrank-moe", 352, dict(_KW, rank=2)),
            _cfg("lowrank_r6", "lowrank-moe", 352, dict(_KW, rank=6)),
        ],
    },
    "optimizer": {
        "goal": "optimizer/schedule pilots for calibrated asymmetric init (V3) r6 at matched ~724K geometry",
        "anchor": "kronecker_cal_r6_base",
        "configs": [
            _cfg("kronecker_cal_r6_base", "kronecker-cal", 352,
                 dict(_KW, rank=6)),
            _cfg("kronecker_cal_r6_opt", "kronecker-cal", 352,
                 dict(_KW, rank=6),
                 extra=["--bank-lr-mult", "3.0", "--bank-wd", "0.0",
                        "--warmup-frac", "0.1"]),
            _cfg("kron_lr2_wd0", "kronecker-cal", 352,
                 dict(_KW, rank=6),
                 extra=["--bank-lr-mult", "2.0", "--bank-wd", "0.0"]),
            _cfg("kron_lr5_wd0", "kronecker-cal", 352,
                 dict(_KW, rank=6),
                 extra=["--bank-lr-mult", "5.0", "--bank-wd", "0.0"]),
            _cfg("kron_lr10_wd0", "kronecker-cal", 352,
                 dict(_KW, rank=6),
                 extra=["--bank-lr-mult", "10.0", "--bank-wd", "0.0"]),
            _cfg("kron_lr3_wd005_warm10", "kronecker-cal", 352,
                 dict(_KW, rank=6),
                 extra=["--bank-lr-mult", "3.0", "--bank-wd", "0.005",
                        "--warmup-frac", "0.1"]),
        ],
    },
    "capacity_total": {
        "goal": "capacity allocation at fixed ~51K FFN budget (~632K total)",
        "anchor": "e8_r2_rs1_k2",
        "configs": [
            _cfg("e8_r2_rs1_k2", "kronecker-cal", 352,
                 dict(_KW, n_experts=8, rank=2, r_shared=1, top_k=2)),
            _cfg("e4_r4_rs1_k2", "kronecker-cal", 352,
                 dict(_KW, n_experts=4, rank=4, r_shared=1, top_k=2)),
            _cfg("e2_r8_rs1_k2", "kronecker-cal", 352,
                 dict(_KW, n_experts=2, rank=8, r_shared=1, top_k=2)),
            _cfg("e1_r16_rs1_k1", "kronecker-cal", 352,
                 dict(_KW, n_experts=1, rank=16, r_shared=1, top_k=1)),
            _cfg("e1_r17_rs0_k1", "kronecker-cal", 352,
                 dict(_KW, n_experts=1, rank=17, r_shared=0, top_k=1)),
            _cfg("e8_r1_rs9_k2", "kronecker-cal", 352,
                 dict(_KW, n_experts=8, rank=1, r_shared=9, top_k=2)),
            _cfg("e4_r2_rs9_k2", "kronecker-cal", 352,
                 dict(_KW, n_experts=4, rank=2, r_shared=9, top_k=2)),
        ],
    },
    "capacity_active": {
        "goal": "capacity allocation at fixed ~143K FFN budget (~724K total)",
        "anchor": "e8_r6_rs1_k2",
        "configs": [
            _cfg("e8_r6_rs1_k2", "kronecker-cal", 352,
                 dict(_KW, n_experts=8, rank=6, r_shared=1, top_k=2)),
            _cfg("e4_r12_rs1_k2", "kronecker-cal", 352,
                 dict(_KW, n_experts=4, rank=12, r_shared=1, top_k=2)),
            _cfg("e2_r24_rs1_k2", "kronecker-cal", 352,
                 dict(_KW, n_experts=2, rank=24, r_shared=1, top_k=2)),
            _cfg("e1_r48_rs1_k1", "kronecker-cal", 352,
                 dict(_KW, n_experts=1, rank=48, r_shared=1, top_k=1)),
            _cfg("e1_r49_rs0_k1", "kronecker-cal", 352,
                 dict(_KW, n_experts=1, rank=49, r_shared=0, top_k=1)),
            _cfg("e8_r4_rs17_k2", "kronecker-cal", 352,
                 dict(_KW, n_experts=8, rank=4, r_shared=17, top_k=2)),
            _cfg("e4_r6_rs25_k2", "kronecker-cal", 352,
                 dict(_KW, n_experts=4, rank=6, r_shared=25, top_k=2)),
        ],
    },
    "factor_aligned": {
        "goal": "factor-friendly d_ff (352 vs 384/512) at ~632K total controls",
        "anchor": "kron352_r2",
        "configs": [
            _cfg("kron352_r2", "kronecker-cal", 352, dict(_KW, rank=2)),
            _cfg("kron384_r2", "kronecker-cal", 384, dict(_KW, rank=2)),
            _cfg("kron512_r2", "kronecker-cal", 512, dict(_KW, rank=2)),
            _cfg("dense66", "dense", 66, {}),
            _cfg("dense72", "dense", 72, {}),
            _cfg("dense88", "dense", 88, {}),
            _cfg("dense_moe8", "dense-moe", 8,
                 dict(n_experts=8, top_k=2, jitter=0.1)),
            _cfg("dense_moe9", "dense-moe", 9,
                 dict(n_experts=8, top_k=2, jitter=0.1)),
            _cfg("dense_moe11", "dense-moe", 11,
                 dict(n_experts=8, top_k=2, jitter=0.1)),
        ],
    },
    "longer": {
        "goal": "long-horizon check (use --steps 20000): equal-active and equal-total",
        "anchor": "kronecker_cal_r6",
        "configs": [
            _cfg("kronecker_cal_r6", "kronecker-cal", 352,
                 dict(_KW, rank=6)),
            _cfg("dense_moe352", "dense-moe", 352,
                 dict(n_experts=8, top_k=2, jitter=0.1)),
            _cfg("kronecker_cal_r2", "kronecker-cal", 352,
                 dict(_KW, rank=2)),
            _cfg("dense66", "dense", 66, {}),
        ],
    },
    "architecture": {
        "goal": "Step-2 architecture variants at the ~724K iso-storage point",
        "anchor": "kron_cal_r6",
        "configs": [
            _cfg("kron_cal_r6", "kronecker-cal", 352, dict(_KW, rank=6)),
            _cfg("monarch_r6", "kronecker-monarch", 352,
                 dict(_KW, rank=6)),
            _cfg("scale_r6", "kronecker-scale", 352, dict(_KW, rank=6)),
            _cfg("hybrid_r5_d30", "kronecker-hybrid", 352,
                 dict(_KW, rank=5, dense_shared_ff=30)),
            _cfg("res_r4_res2", "kronecker-res", 352,
                 dict(_KW, rank=4, res_rank=2, res_init_scale=0.1)),
        ],
    },
}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--preset", choices=sorted(PRESETS), default="iso_total_724")
    ap.add_argument("--data", choices=["synthetic", "tinystories"],
                    default="tinystories")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--seeds", type=str, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--vocab", type=int, default=3000)
    ap.add_argument("--out-dir", type=str, default="results/research")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--only", action="append", default=None,
                    help="restrict to config name (repeatable)")
    ap.add_argument("--dry", action="store_true")
    return ap


def _resolve_seeds(args) -> list[int]:
    if args.seeds is not None and args.seed is not None:
        raise ValueError("use either --seeds or --seed, not both")
    if args.seeds is not None:
        return sweep_lm.parse_seeds(args.seeds)
    if args.seed is not None:
        if args.seed < 0:
            raise ValueError("seed must be >= 0")
        return [args.seed]
    return list(DEFAULT_SEEDS)


def _selected_configs(args):
    preset = PRESETS[args.preset]
    cfgs = preset["configs"]
    if args.only:
        keep = set(args.only)
        cfgs = [c for c in cfgs if c["name"] in keep]
        if not cfgs:
            raise ValueError(f"--only matched no config in {args.preset}")
    return cfgs


def run_tag(preset: str, name: str, seed: int) -> str:
    return f"{preset}_{name}_s{seed}"


def run_path(args, cfg, seed: int) -> str:
    tag = run_tag(args.preset, cfg["name"], seed)
    return os.path.join(args.out_dir,
                        f"lm_{cfg['ffn']}_{args.data}_{tag}.json")


def summary_path(args) -> str:
    return os.path.join(args.out_dir, f"sweep_research_{args.preset}.json")


def _dry(args) -> None:
    print(f"preset={args.preset}: {PRESETS[args.preset]['goal']}\n")
    print(f"{'name':22s} {'backend':15s} {'d_ff':>4s} {'total':>9s} "
          f"{'ffn':>8s} {'activeMAC':>10s} {'extra'}")
    for c in _selected_configs(args):
        st = sweep_lm.model_stats(c["ffn"], c["d_ff"], c["ffn_kwargs"],
                                  vocab_size=args.vocab)
        print(f"{c['name']:22s} {c['ffn']:15s} {c['d_ff']:4d} "
              f"{st['total_params']:9,d} {st['ffn_params']:8,d} "
              f"{st['active_macs_per_token_layer']:10,d} "
              f"{' '.join(c['extra'])}")


def _expected_extra(args, cfg) -> dict:
    """Config fields written by train_lm for the extra CLI flags."""
    out = {"weight_decay": train_lm.WEIGHT_DECAY,
           "bank_lr_mult": 1.0, "bank_wd": None, "warmup_frac": 0.05}
    flags = cfg["extra"]
    i = 0
    while i < len(flags):
        k = flags[i]
        v = flags[i + 1] if i + 1 < len(flags) else None
        if k == "--bank-lr-mult":
            out["bank_lr_mult"] = float(v)
        elif k == "--bank-wd":
            out["bank_wd"] = float(v)
        elif k == "--warmup-frac":
            out["warmup_frac"] = float(v)
        elif k == "--weight-decay":
            out["weight_decay"] = float(v)
        i += 2
    return out


def _matches(res: dict, args, cfg: dict, seed: int) -> bool:
    c = res.get("config") or {}
    ex = _expected_extra(args, cfg)
    return (
        res.get("protocol") == train_lm.PROTOCOL
        and res.get("ffn") == cfg["ffn"]
        and res.get("data") == args.data
        and res.get("steps") == args.steps
        and res.get("seed") == seed
        and c.get("d_ff") == cfg["d_ff"]
        and c.get("ffn_kwargs") == cfg["ffn_kwargs"]
        and c.get("batch") == args.batch
        and c.get("seq") == args.seq
        and c.get("lr") == args.lr
        and c.get("eval_every") == args.eval_every
        and c.get("vocab_cap") == args.vocab
        and c.get("d_model") == sweep_lm.BASE_MODEL["d_model"]
        and c.get("layers") == sweep_lm.BASE_MODEL["n_layers"]
        and c.get("heads") == sweep_lm.BASE_MODEL["n_heads"]
        and abs(float(c.get("weight_decay", train_lm.WEIGHT_DECAY))
                - ex["weight_decay"]) < 1e-12
        and abs(float(c.get("bank_lr_mult", 1.0)) - ex["bank_lr_mult"]) < 1e-12
        and c.get("warmup_frac", 0.05) == ex["warmup_frac"]
        and _bank_wd_matches(c, ex)
    )


def _bank_wd_matches(c, ex):
    want = ex["bank_wd"]
    if want is None:
        return c.get("bank_wd") is None
    got = c.get("bank_wd")
    return got is not None and abs(float(got) - float(want)) < 1e-12


def _load(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _aggregate(chunk, anchor_name):
    anchor = chunk.get("_anchor")
    seeds = sorted(k for k in chunk if isinstance(k, int))
    recs = [chunk[s] for s in seeds]
    ppls = [r["final_val_ppl"] for r in recs]
    n = len(ppls)
    mean = sum(ppls) / n
    std = (math.sqrt(sum((x - mean) ** 2 for x in ppls) / (n - 1))
           if n > 1 else None)
    deltas = None
    if anchor is not None:
        ds = [chunk[s]["final_val_ppl"] - anchor[s] for s in seeds
              if s in anchor]
        if ds:
            dm = sum(ds) / len(ds)
            dstd = (math.sqrt(sum((x - dm) ** 2 for x in ds) / (len(ds) - 1))
                    if len(ds) > 1 else None)
            deltas = {"mean": dm, "std": dstd, "n": len(ds), "min": min(ds),
                      "max": max(ds)}
    first = recs[0]
    return {
        "name": first["name"],
        "ffn": first["ffn"],
        "d_ff": first["d_ff"],
        "ffn_kwargs": first["ffn_kwargs"],
        "extra": first.get("extra", []),
        "total_params": first["total_params"],
        "ffn_params": first["ffn_params"],
        "active_macs_per_token_layer": first["active_macs_per_token_layer"],
        "seeds": seeds,
        "n_seeds": n,
        "devices": sorted({r["device"] for r in recs if r.get("device")}),
        "final_val_ppl": {"mean": mean, "std": std, "min": min(ppls),
                          "max": max(ppls), "n": n},
        "final_val_ce": {
            "mean": sum(r["final_val_ce"] for r in recs) / n,
            "n": n,
        },
        "steps_per_s": {
            "mean": sum(r["steps"] / r["secs"] for r in recs if r.get("secs")) / n
            if all(r.get("secs") for r in recs) else None
        },
        "delta_ppl_vs_anchor": deltas,
        "per_seed": {str(s): chunk[s] for s in seeds},
    }


def build_summary(args, cfgs, records, failures):
    anchor_name = PRESETS[args.preset]["anchor"]
    anchor_recs = records.get(anchor_name, {})
    anchor_map = {s: r["final_val_ppl"] for s, r in anchor_recs.items()}
    cells = {}
    for c in cfgs:
        recs = records.get(c["name"], {})
        if not recs:
            continue
        recs = dict(recs)
        recs["_anchor"] = anchor_map
        cells[c["name"]] = _aggregate(recs, anchor_name)
    return {
        "protocol": train_lm.PROTOCOL,
        "preset": args.preset,
        "goal": PRESETS[args.preset]["goal"],
        "anchor": anchor_name,
        "data": args.data,
        "steps": args.steps,
        "seeds": list(args.seeds),
        "batch": args.batch,
        "seq": args.seq,
        "lr": args.lr,
        "eval_every": args.eval_every,
        "vocab": args.vocab,
        "cells": cells,
        "failures": failures,
    }


def _write_summary(path, summary):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(summary, f, indent=1, allow_nan=False)
    os.replace(tmp, path)


def _print_summary(summary):
    print(f"\n== research sweep [{summary['preset']}] "
          f"data={summary['data']} steps={summary['steps']} "
          f"seeds={summary['seeds']} anchor={summary['anchor']} ==")
    print(f"{'config':22s} {'ffn':15s} {'total':>9s} {'ffnP':>8s} "
          f"{'activeMAC':>10s} {'ppl':>8s} {'std':>6s} {'dppl':>7s} {'n':>2s}")
    for name, cell in summary["cells"].items():
        p = cell["final_val_ppl"]
        std = f"{p['std']:6.2f}" if p["std"] is not None else f"{'n/a':>6s}"
        d = cell["delta_ppl_vs_anchor"]
        ds = f"{d['mean']:+7.2f}" if d else f"{'n/a':>7s}"
        print(f"{name:22s} {cell['ffn']:15s} {cell['total_params']:9,d} "
              f"{cell['ffn_params']:8,d} "
              f"{cell['active_macs_per_token_layer']:10,d} "
              f"{p['mean']:8.2f} {std} {ds} {cell['n_seeds']:2d}")
    if summary.get("failures"):
        print(f"failures: {summary['failures']}")


def main() -> None:
    args = build_parser().parse_args()
    try:
        args.seeds = _resolve_seeds(args)
    except ValueError as e:
        raise SystemExit(str(e))
    cfgs = _selected_configs(args)
    if args.dry:
        _dry(args)
        return
    os.makedirs(args.out_dir, exist_ok=True)
    failures: list[dict] = []
    records: dict[str, dict[int, dict]] = {}

    def discover():
        recs: dict[str, dict[int, dict]] = {}
        for cfg in cfgs:
            for seed in args.seeds:
                path = run_path(args, cfg, seed)
                res = _load(path)
                if res is None or not _matches(res, args, cfg, seed):
                    continue
                st = sweep_lm.model_stats(cfg["ffn"], cfg["d_ff"],
                                          cfg["ffn_kwargs"],
                                          vocab_size=args.vocab)
                recs.setdefault(cfg["name"], {})[seed] = {
                    "name": cfg["name"],
                    "ffn": cfg["ffn"],
                    "d_ff": cfg["d_ff"],
                    "ffn_kwargs": cfg["ffn_kwargs"],
                    "extra": cfg["extra"],
                    "total_params": res.get("total_params", st["total_params"]),
                    "ffn_params": res.get("ffn_params", st["ffn_params"]),
                    "active_macs_per_token_layer":
                        st["active_macs_per_token_layer"],
                    "steps": res.get("steps"),
                    "device": res.get("device"),
                    "secs": res.get("secs"),
                    "final_val_ce": res.get("final_val_ce"),
                    "final_val_ppl": res.get("final_val_ppl"),
                    "result_path": path,
                }
        return recs

    records = discover()
    spath = summary_path(args)
    _write_summary(spath, build_summary(args, cfgs, records, failures))

    for seed in args.seeds:
        for cfg in cfgs:
            path = run_path(args, cfg, seed)
            res = _load(path) if args.resume else None
            if res is not None and _matches(res, args, cfg, seed):
                print(f"[resume] {path} matches config, skipping")
                continue
            tag = run_tag(args.preset, cfg["name"], seed)
            cmd = [
                sys.executable, "-u", os.path.join(ROOT, "train_lm.py"),
                "--ffn", cfg["ffn"], "--data", args.data,
                "--steps", str(args.steps), "--seed", str(seed),
                "--eval-every", str(args.eval_every),
                "--batch", str(args.batch), "--seq", str(args.seq),
                "--lr", str(args.lr), "--vocab", str(args.vocab),
                "--d-ff", str(cfg["d_ff"]), "--tag", tag,
                "--out-dir", args.out_dir,
            ] + sweep_lm.backend_flags(cfg["ffn"], cfg["ffn_kwargs"]) \
              + cfg["extra"]
            print(f"\n>>> [{args.preset}] {cfg['name']} seed={seed} "
                  f"(ffn={cfg['ffn']} d_ff={cfg['d_ff']})", flush=True)
            print("$ " + shlex.join(cmd), flush=True)
            try:
                subprocess.run(cmd, cwd=ROOT, check=True)
            except subprocess.CalledProcessError as e:
                failures.append({"config": cfg["name"], "seed": seed,
                                 "error": f"exit {e.returncode}"})
                records = discover()
                _write_summary(spath, build_summary(args, cfgs, records, failures))
                continue
            res = _load(path)
            if res is None or not _matches(res, args, cfg, seed):
                failures.append({"config": cfg["name"], "seed": seed,
                                 "error": "missing/invalid result JSON"})
            records = discover()
            _write_summary(spath, build_summary(args, cfgs, records, failures))

    records = discover()
    summary = build_summary(args, cfgs, records, failures)
    _write_summary(spath, summary)
    _print_summary(summary)
    print(f"summary -> {spath}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    raise SystemExit(main())
