#!/usr/bin/env python3
"""Phase 4 matched-comparison sweep: 5 FFN backends x 2 compute regimes.

The question (ROADMAP Phase 4): at a matched budget, does the Kronecker
factorization buy validation loss for the same memory and/or the same
compute?  We hold the transformer trunk, data, optimizer, lr, batch, seq,
seed, eval cadence and step count fixed and vary only the FFN backend.

Two separate regimes (reported separately, never mixed):

  equal_total   Match TOTAL model parameters (embedding + attention + FFN)
                to the 2-factor reference config (632,256 at vocab=3000).
                Asks: at equal VRAM / param count, who learns more?

  equal_active  Match ACTIVE FORWARD FLOPs per token per layer to the default
                dense-expert MoE (E=8, top_k=2, d_ff=352: 271,360 MACs,
                router included).  Asks: at equal compute, who learns more,
                and what did the storage cost?

"Active" = the work actually performed per token in `forward()`:
  dense       3 * d_model * d_ff
  dense-moe   top_k * 3 * d_model * d_ff + router (d_model * E)
  2f MoE      (top_k * rank + r_shared) * MACs_2f_per_rank + router
  3f MoE      (top_k * rank + r_shared) * MACs_3f_per_rank + router
  hier        top_k_domains * top_k_specialists * r_base * MACs_3f_per_rank
              + coarse router (d_model * N_D)
              + fine router   (d_model * N_D * N_S; computed for all domains)

MACs per rank come from the exact contractions in kronecker/kron.py:
  2-factor: m1*n1*n2 + m1*m2*n2                        (per projection)
  3-factor: m1*n1*n2*n3 + m1*m2*n2*n3 + m1*m2*m3*n3    (per projection)
summed over gate/up/down.

Configs are matched with the repo's own geometry (kronecker/dims.py) and
validated by `python sweep_lm.py --dry` (no training, prints the table at
vocab=3000, which is what TinyStories uses; the synthetic corpus's built
vocabulary is tiny, so its actual total params are smaller -- the matched
FFN geometry and active-MAC column are unchanged).

Each run is a separate `train_lm.py` subprocess that writes
`results/lm_<ffn>_<data>_<regime>.json` immediately on completion, so a Colab
disconnect keeps finished runs (`--resume` skips matching finished files).
A rolled-up `results/sweep_<data>.json` is rewritten after every run.

Examples:
    python sweep_lm.py --dry
    python sweep_lm.py --data tinystories --steps 5000            # ~10 runs
    python sweep_lm.py --data tinystories --steps 5000 --resume   # continue
    python sweep_lm.py --data synthetic --steps 200 --tag smoke \\
        --only kronecker3 --only kronecker-hier                   # local smoke
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys

from kronecker.dims import kron_pair, kron_triple, swiglu_shapes
from kronecker.transformer import MiniLM

ROOT = os.path.dirname(os.path.abspath(__file__))
BACKENDS = ["kronecker", "kronecker3", "kronecker-hier", "dense-moe", "dense"]

# Trunk geometry shared by every run (train_lm.py defaults).
BASE_MODEL = dict(d_model=128, n_layers=2, n_heads=4, vocab_size=3000)


def _kron_kw(**overrides) -> dict:
    kw = dict(n_experts=8, rank=2, r_shared=1, top_k=2, jitter=0.1)
    kw.update(overrides)
    return kw


# --------------------------------------------------------------------------
# Locked config table.  Validated by `python sweep_lm.py --dry` at vocab=3000:
#   equal_total  : every backend within +-0.4% of 632,256 total params
#   equal_active : every backend within +-1.5% of 271,360 MACs/token/layer
# --------------------------------------------------------------------------
_TOTAL_RUNS = [
    ("kronecker", 352, _kron_kw()),
    ("kronecker3", 352, _kron_kw(rank=7)),
    ("kronecker-hier", 352, dict(
        n_domains=4, n_specialists=16, r_base=1,
        top_k_domains=1, top_k_specialists=2, jitter=0.1)),
    ("dense-moe", 8, dict(n_experts=8, top_k=2, jitter=0.1)),
    ("dense", 66, {}),
]
_ACTIVE_RUNS = [
    ("kronecker", 352, _kron_kw(rank=6)),
    ("kronecker3", 352, _kron_kw(rank=10)),
    ("kronecker-hier", 352, dict(
        n_domains=4, n_specialists=16, r_base=5,
        top_k_domains=1, top_k_specialists=4, jitter=0.1)),
    ("dense-moe", 352, dict(n_experts=8, top_k=2, jitter=0.1)),
    ("dense", 704, {}),
]

REGIMES = {
    "equal_total": {
        "goal": "match TOTAL params to 2f reference (632,256 @ vocab=3000)",
        "anchor": ("kronecker", 352, _kron_kw()),
        "match": "total_params",
        "runs": _TOTAL_RUNS,
    },
    "equal_active": {
        "goal": "match ACTIVE MACs/token/layer to dense-MoE default (271,360)",
        "anchor": ("dense-moe", 352, dict(n_experts=8, top_k=2, jitter=0.1)),
        "match": "active_macs_per_token_layer",
        "runs": _ACTIVE_RUNS,
    },
}


# ---------------------------------------------------------------- accounting
def _pair_macs_per_rank(d_model: int, d_ff: int) -> int:
    """MACs for one rank of all three 2-factor projections (gate/up/down)."""
    total = 0
    for s in swiglu_shapes(d_model, d_ff).values():
        (m1, n1), (m2, n2) = kron_pair(s.d_out, s.d_in)
        total += m1 * n1 * n2 + m1 * m2 * n2
    return total


def _triple_macs_per_rank(d_model: int, d_ff: int) -> int:
    """MACs for one rank of all three 3-factor projections (gate/up/down)."""
    total = 0
    for s in swiglu_shapes(d_model, d_ff).values():
        (m1, n1), (m2, n2), (m3, n3) = kron_triple(s.d_out, s.d_in)
        total += (m1 * n1 * n2 * n3
                  + m1 * m2 * n2 * n3
                  + m1 * m2 * m3 * n3)
    return total


def active_macs_per_token(ffn: str, d_model: int, d_ff: int, kw: dict) -> int:
    """Forward MACs per token for one FFN block (router(s) included)."""
    if ffn == "dense":
        return 3 * d_model * d_ff
    if ffn == "dense-moe":
        e, k = kw.get("n_experts", 8), kw.get("top_k", 2)
        return k * 3 * d_model * d_ff + d_model * e
    if ffn == "kronecker":
        e, r = kw.get("n_experts", 8), kw.get("rank", 2)
        k, rs = kw.get("top_k", 2), kw.get("r_shared", 1)
        return (k * r + rs) * _pair_macs_per_rank(d_model, d_ff) + d_model * e
    if ffn == "kronecker3":
        e, r = kw.get("n_experts", 8), kw.get("rank", 2)
        k, rs = kw.get("top_k", 2), kw.get("r_shared", 1)
        return (k * r + rs) * _triple_macs_per_rank(d_model, d_ff) + d_model * e
    if ffn == "kronecker-hier":
        nd, ns = kw["n_domains"], kw["n_specialists"]
        rb = kw.get("r_base", 1)
        kd, ks = kw.get("top_k_domains", 1), kw.get("top_k_specialists", 2)
        expert = kd * ks * rb * _triple_macs_per_rank(d_model, d_ff)
        # coarse router + fine router computed for every domain in forward()
        return expert + d_model * nd + d_model * nd * ns
    raise ValueError(f"unknown ffn backend: {ffn}")


def model_stats(ffn: str, d_ff: int, kw: dict,
                vocab_size: int = BASE_MODEL["vocab_size"]) -> dict:
    """Instantiate the MiniLM on CPU and return param + active-MAC counts."""
    model = MiniLM(
        vocab_size=vocab_size, d_model=BASE_MODEL["d_model"],
        n_layers=BASE_MODEL["n_layers"], n_heads=BASE_MODEL["n_heads"],
        d_ff=d_ff, ffn=ffn, ffn_kwargs=kw,
    )
    total = model.num_params()
    ffn_params = sum(p.numel() for n, p in model.named_parameters()
                     if ".ffn." in n)
    active = active_macs_per_token(ffn, BASE_MODEL["d_model"], d_ff, kw)
    return {"total_params": total, "ffn_params": ffn_params,
            "active_macs_per_token_layer": active}


# ------------------------------------------------------------------- CLI glue
def backend_flags(ffn: str, kw: dict) -> list[str]:
    """Translate an FFN-layer kwargs dict into train_lm.py CLI flags."""
    flags: list[str] = []
    if ffn in ("kronecker", "kronecker3"):
        flags += ["--n-experts", str(kw["n_experts"]),
                  "--rank", str(kw["rank"]),
                  "--r-shared", str(kw["r_shared"]),
                  "--top-k", str(kw["top_k"]),
                  "--jitter", str(kw["jitter"])]
    elif ffn == "kronecker-hier":
        flags += ["--n-domains", str(kw["n_domains"]),
                  "--n-specialists", str(kw["n_specialists"]),
                  "--r-base", str(kw["r_base"]),
                  "--top-k-domains", str(kw["top_k_domains"]),
                  "--top-k-specialists", str(kw["top_k_specialists"]),
                  "--jitter", str(kw["jitter"])]
    elif ffn == "dense-moe":
        flags += ["--n-experts", str(kw["n_experts"]),
                  "--top-k", str(kw["top_k"]),
                  "--jitter", str(kw["jitter"])]
    elif ffn == "dense":
        pass
    else:
        raise ValueError(f"unknown ffn backend: {ffn}")
    return flags


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Phase 4 matched sweep: 5 backends x 2 regimes")
    ap.add_argument("--data", choices=["synthetic", "tinystories"],
                    default="tinystories")
    ap.add_argument("--steps", type=int, default=5000,
                    help="training steps per run (Phase 4 gate: >= 5000)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--vocab", type=int, default=3000,
                    help="vocab cap passed to train_lm.py; also the size used "
                         "by --dry for the param-match table")
    ap.add_argument("--regime", choices=["both", "equal_total", "equal_active"],
                    default="both")
    ap.add_argument("--only", action="append", choices=BACKENDS, default=None,
                    help="restrict to a backend (repeatable; order preserved)")
    ap.add_argument("--tag", type=str, default="",
                    help="extra suffix for filenames (e.g. smoke)")
    ap.add_argument("--resume", action="store_true",
                    help="skip runs whose result JSON already matches config")
    ap.add_argument("--dry", action="store_true",
                    help="print the matched config table and exit (no training)")
    return ap


def _selected_regimes(args: argparse.Namespace) -> list[str]:
    if args.regime == "both":
        return ["equal_total", "equal_active"]
    return [args.regime]


def _selected_runs(args: argparse.Namespace, regime: str):
    runs = REGIMES[regime]["runs"]
    if args.only:
        keep = set(args.only)
        runs = [r for r in runs if r[0] in keep]
    return runs


def run_out_path(args: argparse.Namespace, regime: str, ffn: str) -> str:
    """Per-run result path (relative to ROOT), matching train_lm.py's --tag."""
    base_tag = f"{regime}_{args.tag}" if args.tag else regime
    return f"results/lm_{ffn}_{args.data}_{base_tag}.json"


def summary_out_path(args: argparse.Namespace) -> str:
    name = f"sweep_{args.data}_{args.tag}.json" if args.tag \
        else f"sweep_{args.data}.json"
    return f"results/{name}"


def dry_report(args: argparse.Namespace) -> None:
    print(f"FFN param/FLOP match table (vocab={args.vocab}, "
          f"d_model={BASE_MODEL['d_model']}, layers={BASE_MODEL['n_layers']}, "
          f"d_ff per run)\n")
    for regime in _selected_regimes(args):
        spec = REGIMES[regime]
        runs = _selected_runs(args, regime)
        if not runs:
            continue
        afn, adff, akw = spec["anchor"]
        anchor = model_stats(afn, adff, akw, vocab_size=args.vocab)
        target_key = spec["match"]
        target = anchor[target_key]
        print(f"== {regime}: {spec['goal']} ==")
        print(f"   anchor = {afn} d_ff={adff} -> "
              f"total {anchor['total_params']:,}  "
              f"ffn {anchor['ffn_params']:,}  "
              f"active {anchor['active_macs_per_token_layer']:,} MACs/tok/layer")
        hdr = (f"   {'backend':16s} {'d_ff':>4s} {'total':>9s} {'d_total':>8s} "
               f"{'ffn':>8s} {'activeMAC':>10s} {'d_active':>8s}")
        print(hdr)
        for ffn, d_ff, kw in runs:
            st = model_stats(ffn, d_ff, kw, vocab_size=args.vocab)
            dt = (st["total_params"] - anchor["total_params"]) / anchor["total_params"] * 100
            da = (st["active_macs_per_token_layer"]
                  - anchor["active_macs_per_token_layer"]) \
                / anchor["active_macs_per_token_layer"] * 100
            mark = ""
            if target_key == "total_params" and abs(dt) > 2.0:
                mark = "  <-- OUT OF TOLERANCE"
            if target_key == "active_macs_per_token_layer" and abs(da) > 2.5:
                mark = "  <-- OUT OF TOLERANCE"
            print(f"   {ffn:16s} {d_ff:4d} {st['total_params']:9,d} "
                  f"{dt:+7.2f}% {st['ffn_params']:8,d} "
                  f"{st['active_macs_per_token_layer']:10,d} {da:+7.2f}%{mark}")
        print(f"   match metric ({target_key}) target = {target:,}\n")


def _load_existing(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _matches(res: dict, args: argparse.Namespace, ffn: str, d_ff: int,
             kw: dict) -> bool:
    cfg = res.get("config") or {}
    return (res.get("ffn") == ffn
            and res.get("data") == args.data
            and res.get("steps") == args.steps
            and res.get("seed") == args.seed
            and cfg.get("d_ff") == d_ff
            and cfg.get("ffn_kwargs") == kw)


def _summary_record(res: dict, ffn: str, d_ff: int, kw: dict, path: str) -> dict:
    curve = res.get("curve") or [{}]
    secs = res.get("secs")
    return {
        "ffn": ffn,
        "d_ff": d_ff,
        "ffn_kwargs": kw,
        "total_params": res.get("total_params"),
        "ffn_params": res.get("ffn_params"),
        "active_macs_per_token_layer":
            active_macs_per_token(ffn, BASE_MODEL["d_model"], d_ff, kw),
        "steps": res.get("steps"),
        "seed": res.get("seed"),
        "device": res.get("device"),
        "secs": secs,
        "steps_per_s": (res.get("steps") / secs) if secs else None,
        "final_val_ce": curve[-1].get("val_ce"),
        "final_val_ppl": res.get("final_val_ppl"),
        "result_path": path,
    }


def _write_summary(summary_path: str, args: argparse.Namespace,
                   records: dict[str, list[dict]]) -> None:
    devices = sorted({r["device"] for runs in records.values()
                      for r in runs if r.get("device")})
    summary = {
        "data": args.data,
        "steps": args.steps,
        "seed": args.seed,
        "batch": args.batch,
        "seq": args.seq,
        "lr": args.lr,
        "vocab": args.vocab,
        "devices": devices,
        "regimes": records,
    }
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    tmp = summary_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(summary, f, indent=1)
    os.replace(tmp, summary_path)


def _print_summary(records: dict[str, list[dict]]) -> None:
    print("\n== sweep results ==")
    print(f"{'regime':13s} {'backend':16s} {'total':>9s} {'ffn':>8s} "
          f"{'activeMAC':>10s} {'val_ppl':>9s} {'steps/s':>8s} {'device':>6s}")
    for regime, runs in records.items():
        for r in runs:
            ppl = r["final_val_ppl"]
            ppl_s = f"{ppl:9.2f}" if ppl is not None else f"{'n/a':>9s}"
            sps = r["steps_per_s"]
            sps_s = f"{sps:8.2f}" if sps else f"{'n/a':>8s}"
            print(f"{regime:13s} {r['ffn']:16s} {r['total_params']:9,d} "
                  f"{r['ffn_params']:8,d} "
                  f"{r['active_macs_per_token_layer']:10,d} {ppl_s} {sps_s} "
                  f"{str(r.get('device', '?')):>6s}")


def main() -> None:
    args = build_parser().parse_args()
    if args.dry:
        dry_report(args)
        return

    records: dict[str, list[dict]] = {}
    summary_rel = summary_out_path(args)
    for regime in _selected_regimes(args):
        records[regime] = []
        for ffn, d_ff, kw in _selected_runs(args, regime):
            run_path = run_out_path(args, regime, ffn)
            abs_run = os.path.join(ROOT, run_path)
            res = _load_existing(abs_run) if args.resume else None
            if res is not None and _matches(res, args, ffn, d_ff, kw):
                print(f"[resume] {run_path} matches config, skipping")
            else:
                tag = f"{regime}_{args.tag}" if args.tag else regime
                cmd = [
                    sys.executable, os.path.join(ROOT, "train_lm.py"),
                    "--ffn", ffn, "--data", args.data,
                    "--steps", str(args.steps), "--seed", str(args.seed),
                    "--eval-every", str(args.eval_every),
                    "--batch", str(args.batch), "--seq", str(args.seq),
                    "--lr", str(args.lr), "--vocab", str(args.vocab),
                    "--d-ff", str(d_ff), "--tag", tag,
                ] + backend_flags(ffn, kw)
                print(f"\n>>> [{regime}] {ffn} (d_ff={d_ff})", flush=True)
                print("$ " + shlex.join(cmd), flush=True)
                subprocess.run(cmd, cwd=ROOT, check=True)
                res = _load_existing(abs_run)
                if res is None:
                    raise RuntimeError(f"train_lm.py did not write {run_path}")
            records[regime].append(
                _summary_record(res, ffn, d_ff, kw, run_path))
            _write_summary(os.path.join(ROOT, summary_rel), args, records)

    _print_summary(records)
    print(f"summary -> {summary_rel}")


if __name__ == "__main__":
    raise SystemExit(main())
