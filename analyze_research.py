#!/usr/bin/env python3
"""Analyze post-Phase-4 research-sweep runs (``results/research/``).

Reads research-run JSONs for the presets defined in ``research_sweep.py``,
validates every run against its preset (protocol, config, seed, finite
curves, parameter accounting), aggregates final validation perplexity and
curves across seeds, compares against frozen locked-sweep checkpoints at the
same number of optimizer steps, and writes:

    analysis/research/research_summary.json
    analysis/research/summary_table.csv
    analysis/research/per_seed.csv
    analysis/research/curves.csv
    analysis/research/REPORT.md
    analysis/research/research_pilot.{png,svg}
    analysis/research/research_architecture.{png,svg} (if variants available)
    analysis/research/research_init_r2.{png,svg}   (if calibrated r=2 available)
    analysis/research/pilot_results.tex            (with --write-tex)

The locked Phase-4 artifacts are read-only inputs: this script never modifies
``results/kron_moe_results/`` or the locked analysis. These pilot artifacts
are exploratory repository notes and are intentionally kept outside
``paper/``.

Usage:
    python analyze_research.py
    python analyze_research.py --results-dir results/research \
        --out-dir analysis/research --fig-dir analysis/research --write-tex
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

import analyze_results as base
import research_sweep
import sweep_lm

PRESET_ORDER = ["iso_total_724", "calibrated", "iso_total_632",
                "lowrank", "optimizer", "capacity_total",
                "capacity_active", "factor_aligned", "longer", "architecture"]
LOCKED_DIR_DEFAULT = "results/kron_moe_results"
MAX_SEED = 3

# Locked references that frame the research runs without mixing accounting
# regimes: only exact-parameter matches or the asymmetric-initialization
# lineage at the same shape.
LOCKED_REFS = {
    "kronecker_cal_r6": [
        ("locked_asymmetric_kron_equal_active", "equal_active", "kronecker")],
    "kronecker_cal_r2": [
        ("locked_asymmetric_kron_equal_total", "equal_total", "kronecker")],
    "kron_cal_r6": [
        ("locked_asymmetric_kron_equal_active", "equal_active", "kronecker")],
    "lowrank_r6": [
        ("locked_kron_equal_active", "equal_active", "kronecker")],
    "lowrank_r2": [
        ("locked_kron_equal_total", "equal_total", "kronecker")],
}

CFG_LABELS = {
    "dense186": "Dense\n(d_ff=186)",
    "dense_moe23": "Dense-MoE\n(d_ff=23)",
    "kronecker_cal_r6": "Kron calibrated\n(r=6)",
    "lowrank_r6": "Low-rank\n(r=6)",
    "kronecker_cal_r2": "Kron calibrated\n(r=2)",
    "lowrank_r2": "Low-rank\n(r=2)",
    "kronecker_cal_r6_opt": "Kron calibrated opt\n(r=6)",
    "kronecker_cal_r6_base": "Kron calibrated base\n(r=6)",
    "monarch_r6": "Monarch\n(r=6)",
    "scale_r6": "Scaled\n(r=6)",
    "hybrid_r5_d30": "Hybrid\n(r=5+d30)",
    "res_r4_res2": "Residual\n(r=4+res2)",
}


def _mean(vals):
    vals = list(vals)
    return sum(vals) / len(vals)


def _std(vals):
    vals = list(vals)
    if len(vals) < 2:
        return None
    m = _mean(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))


def _finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _namespace(results_dir: str, preset: str, steps: int, res: dict):
    cfg = res.get("config", {})
    return argparse.Namespace(
        preset=preset, data="tinystories", steps=steps,
        eval_every=cfg.get("eval_every", 200), batch=cfg.get("batch", 16),
        seq=cfg.get("seq", 64), lr=cfg.get("lr", 1.5e-3),
        vocab=cfg.get("vocab_cap", 3000), out_dir=results_dir)


def collect(results_dir: str):
    """Discover and validate research runs for every preset/config/seed."""
    runs = defaultdict(lambda: defaultdict(dict))  # (preset,steps)->cfg->seed
    errors = []
    checked = 0
    for preset in PRESET_ORDER:
        for cfg in research_sweep.PRESETS[preset]["configs"]:
            for seed in range(MAX_SEED + 1):
                path = research_sweep.run_path(
                    argparse.Namespace(preset=preset, out_dir=results_dir,
                                       data="tinystories"),
                    cfg, seed)
                if not os.path.exists(path):
                    continue
                checked += 1
                try:
                    with open(path) as f:
                        res = json.load(f)
                except (OSError, json.JSONDecodeError) as e:
                    errors.append(f"{path}: unreadable ({e})")
                    continue
                steps = res.get("steps")
                if not isinstance(steps, int) or steps <= 0:
                    errors.append(f"{path}: invalid steps {steps!r}")
                    continue
                ns = _namespace(results_dir, preset, steps, res)
                if not research_sweep._matches(res, ns, cfg, seed):
                    errors.append(f"{path}: config/preset mismatch")
                    continue
                if res.get("steps") != steps or res.get("seed") != seed:
                    errors.append(f"{path}: steps/seed mismatch")
                    continue
                if res.get("data") != "tinystories":
                    errors.append(f"{path}: data {res.get('data')!r}")
                    continue
                if not _finite(res.get("final_val_ppl")):
                    errors.append(f"{path}: non-finite final_val_ppl")
                    continue
                cfg_res = res.get("config", {})
                eval_every = cfg_res.get("eval_every", 200)
                expected_pts = steps // eval_every + 1
                curve = res.get("curve", [])
                if len(curve) != expected_pts:
                    errors.append(
                        f"{path}: {len(curve)} eval points, expected {expected_pts}")
                    continue
                bad_pt = any(
                    not _finite(p.get("train_ce")) or
                    not _finite(p.get("val_ce")) or
                    not _finite(p.get("val_ppl"))
                    for p in curve)
                if bad_pt:
                    errors.append(f"{path}: non-finite curve value")
                    continue
                st = sweep_lm.model_stats(
                    cfg["ffn"], cfg["d_ff"], cfg["ffn_kwargs"],
                    vocab_size=cfg_res.get("vocab_cap", 3000))
                if res.get("total_params") != st["total_params"] or \
                        res.get("ffn_params") != st["ffn_params"]:
                    errors.append(f"{path}: parameter accounting mismatch")
                    continue
                tel = base.telemetry_at(curve[-1])
                if tel["dead_experts_total"] > 0:
                    errors.append(
                        f"{path}: {tel['dead_experts_total']} dead experts at final eval")
                    continue
                runs[(preset, steps)][cfg["name"]][seed] = res
    return runs, errors, checked


def load_locked_step(locked_dir: str, locked_data, regime: str, ffn: str,
                     seed: int, steps: int):
    """Final/per-step validation ppl for a locked run at a matching step."""
    res = locked_data.get(regime, {}).get(ffn, {}).get(seed)
    if res is None:
        return None, None
    curve = res.get("curve", [])
    target = 4999 if steps >= res.get("steps", 5000) else steps
    exact = [p for p in curve if p.get("step") == target]
    if exact:
        return exact[0]["val_ppl"], target
    le = [p for p in curve if p.get("step", -1) <= target]
    if not le:
        return None, None
    pt = max(le, key=lambda p: p["step"])
    return pt["val_ppl"], pt["step"]


def _aggregate_cell(cfg, runs_by_seed, steps, anchor_by_seed, locked_data):
    seeds = sorted(runs_by_seed)
    recs = [runs_by_seed[s] for s in seeds]
    ppls = [r["final_val_ppl"] for r in recs]
    ces = [r["final_val_ce"] for r in recs]
    secs = [r.get("secs") for r in recs]
    devices = [r.get("device") for r in recs]
    st = sweep_lm.model_stats(
        cfg["ffn"], cfg["d_ff"], cfg["ffn_kwargs"], vocab_size=3000)
    by_step = defaultdict(list)
    train_by_step = defaultdict(list)
    for r in recs:
        for pt in r["curve"]:
            by_step[pt["step"]].append(pt["val_ppl"])
            train_by_step[pt["step"]].append(pt["train_ce"])
    curve = []
    for stp in sorted(by_step):
        v = by_step[stp]
        curve.append({
            "step": stp,
            "val_ppl_mean": _mean(v),
            "val_ppl_std": _std(v),
            "train_ce_mean": _mean(train_by_step[stp]),
        })
    tele = [base.telemetry_at(r["curve"][-1]) for r in recs]
    tele_curve = [base.telemetry_at(pt) for r in recs for pt in r["curve"]]
    delta_anchor = None
    if anchor_by_seed:
        common = [s for s in seeds if s in anchor_by_seed]
        if common:
            diffs = [runs_by_seed[s]["final_val_ppl"]
                     - anchor_by_seed[s] for s in common]
            delta_anchor = {
                "means": diffs,
                "mean": _mean(diffs), "std": _std(diffs),
                "min": min(diffs), "max": max(diffs),
                "wins": sum(1 for d in diffs if d < 0),
                "n": len(diffs), "seeds": common,
            }
    locked_refs = {}
    for ref_name, regime, ffn in LOCKED_REFS.get(cfg["name"], []):
        ref_by_seed = {}
        for s in seeds:
            val, _ = load_locked_step(
                "", locked_data, regime, ffn, s, steps)
            if val is not None:
                ref_by_seed[s] = val
        if not ref_by_seed:
            continue
        common = [s for s in seeds if s in ref_by_seed]
        ref_vals = [ref_by_seed[s] for s in common]
        diffs = [runs_by_seed[s]["final_val_ppl"] - ref_by_seed[s]
                 for s in common]
        locked_refs[ref_name] = {
            "regime": regime, "ffn": ffn,
            "ppl_mean": _mean(ref_vals), "ppl_std": _std(ref_vals),
            "per_seed": {str(s): ref_by_seed[s] for s in common},
            "delta_mean": _mean(diffs), "delta_std": _std(diffs),
            "wins": sum(1 for d in diffs if d < 0),
            "n": len(common), "seeds": common,
        }
    return {
        "name": cfg["name"], "ffn": cfg["ffn"], "d_ff": cfg["d_ff"],
        "ffn_kwargs": cfg["ffn_kwargs"], "extra": cfg["extra"],
        "total_params": st["total_params"],
        "ffn_params": st["ffn_params"],
        "active_macs_per_token_layer":
            st["active_macs_per_token_layer"],
        "seeds": seeds, "n_seeds": len(seeds),
        "devices": sorted({d for d in devices if d}),
        "final_val_ppl": {
            "mean": _mean(ppls), "std": _std(ppls),
            "min": min(ppls), "max": max(ppls),
            "values": ppls, "n": len(ppls)},
        "final_val_ce": {"mean": _mean(ces), "std": _std(ces)},
        "secs_mean": _mean(secs) if all(s is not None for s in secs) else None,
        "steps_per_s_mean": (
            _mean([steps / s for s in secs])
            if all(s for s in secs) else None),
        "curve": curve,
        "final_telemetry": {
            "aux_loss_mean": _mean(t["aux_loss"] for t in tele),
            "routing_entropy_mean": _mean(
                t["routing_entropy"] for t in tele),
            "dead_experts_final_max": max(
                int(t["dead_experts_total"]) for t in tele),
            "dead_experts_curve_max": max(
                int(t["dead_experts_total"]) for t in tele_curve),
        },
        "delta_ppl_vs_anchor": delta_anchor,
        "locked_refs": locked_refs,
        "per_seed": {
            str(s): {
                "final_val_ppl": runs_by_seed[s]["final_val_ppl"],
                "final_val_ce": runs_by_seed[s]["final_val_ce"],
                "device": runs_by_seed[s].get("device"),
                "secs": runs_by_seed[s].get("secs"),
            } for s in seeds},
    }


def analyze_research(results_dir: str, locked_dir: str = LOCKED_DIR_DEFAULT):
    runs, errors, checked = collect(results_dir)
    locked_data = {}
    if os.path.isdir(locked_dir):
        try:
            locked_data = base.load_locked(locked_dir)
        except SystemExit:
            # keep research analysis usable even if locked data is absent
            locked_data = {}
    groups = {}
    for preset in PRESET_ORDER:
        step_keys = sorted(s for (p, s) in runs if p == preset)
        if not step_keys:
            continue
        groups[preset] = {}
        cfg_by_name = {c["name"]: c
                       for c in research_sweep.PRESETS[preset]["configs"]}
        for steps in step_keys:
            cell_runs = runs[(preset, steps)]
            anchor_name = research_sweep.PRESETS[preset]["anchor"]
            anchor_by_seed = {
                s: r["final_val_ppl"]
                for s, r in cell_runs.get(anchor_name, {}).items()}
            cells = {}
            for cfg in research_sweep.PRESETS[preset]["configs"]:
                if cfg["name"] in cell_runs:
                    cells[cfg["name"]] = _aggregate_cell(
                        cfg_by_name[cfg["name"]], cell_runs[cfg["name"]],
                        steps, anchor_by_seed, locked_data)
            groups[preset][str(steps)] = {
                "goal": research_sweep.PRESETS[preset]["goal"],
                "anchor": anchor_name,
                "cells": cells,
            }
    return {
        "validation": {
            "checked_files": checked,
            "errors": errors,
            "all_passed": not errors,
            "note": (
                "Research runs validated against research_sweep.PRESETS: "
                "protocol 2, config, seed, finite curve, parameter accounting, "
                "zero final dead experts."),
        },
        "results_dir": results_dir,
        "presets": groups,
    }


def write_csvs(analysis, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    summary_rows = []
    per_seed_rows = []
    curve_rows = []
    for preset in PRESET_ORDER:
        for steps_s, group in analysis["presets"].get(preset, {}).items():
            steps = int(steps_s)
            for name, c in group["cells"].items():
                da = c["delta_ppl_vs_anchor"] or {}
                locked_ref = (
                    c["locked_refs"].get("locked_asymmetric_kron_equal_active")
                    or c["locked_refs"].get("locked_asymmetric_kron_equal_total")
                    or {})
                summary_rows.append({
                    "preset": preset, "steps": steps, "config": name,
                    "ffn": c["ffn"], "d_ff": c["d_ff"],
                    "total_params": c["total_params"],
                    "ffn_params": c["ffn_params"],
                    "active_macs_per_token_layer":
                        c["active_macs_per_token_layer"],
                    "n_seeds": c["n_seeds"],
                    "ppl_mean": c["final_val_ppl"]["mean"],
                    "ppl_std": c["final_val_ppl"]["std"],
                    "delta_vs_anchor_mean": da.get("mean"),
                    "delta_vs_anchor_std": da.get("std"),
                    "wins_vs_anchor": da.get("wins"),
                    "delta_vs_locked_asymmetric_mean":
                        locked_ref.get("delta_mean"),
                    "wins_vs_locked_asymmetric": locked_ref.get("wins"),
                    "device": ",".join(c["devices"]),
                    "secs_mean": c["secs_mean"],
                    "steps_per_s_mean": c["steps_per_s_mean"],
                })
                for s, rec in c["per_seed"].items():
                    per_seed_rows.append({
                        "preset": preset, "steps": steps, "config": name,
                        "seed": s,
                        "final_val_ppl": rec["final_val_ppl"],
                        "final_val_ce": rec["final_val_ce"],
                        "device": rec["device"], "secs": rec["secs"]})
                for pt in c["curve"]:
                    curve_rows.append({
                        "preset": preset, "steps": steps, "config": name,
                        "step": pt["step"],
                        "val_ppl_mean": pt["val_ppl_mean"],
                        "val_ppl_std": pt["val_ppl_std"],
                        "train_ce_mean": pt["train_ce_mean"]})
    for fn, rows in [
        ("summary_table.csv", summary_rows),
        ("per_seed.csv", per_seed_rows),
        ("curves.csv", curve_rows),
    ]:
        if not rows:
            continue
        with open(os.path.join(out_dir, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def _pm(mean, std, sign=False, sep="±"):
    """Format mean±std; omit the ± term when fewer than two seeds exist."""
    spec = ("+" if sign else "") + ".2f"
    m = format(mean, spec)
    if std is None:
        return m
    return f"{m}{sep}{format(std, '.2f')}"


def _pm_tex(mean, std, sign=False):
    spec = ("+" if sign else "") + ".2f"
    m = format(mean, spec)
    if std is None:
        return f"${m}$"
    return f"${m} \\pm {format(std, '.2f')}$"


def _cell_line(c, anchor_name):
    p = c["final_val_ppl"]
    sps = c.get("steps_per_s_mean")
    sps_s = f", steps/s={sps:.2f}" if sps is not None else ""
    s = (f"{c['name']}: {_pm(p['mean'], p['std'], sep='±')} "
         f"(n={c['n_seeds']}) "
         f"[total={c['total_params']:,}, FFN={c['ffn_params']:,}, "
         f"MACs={c['active_macs_per_token_layer']:,}{sps_s}]")
    da = c["delta_ppl_vs_anchor"]
    if da and c["name"] != anchor_name:
        s += (f"; Δ vs {anchor_name} = "
              f"{_pm(da['mean'], da['std'], sign=True)} "
              f"({da['wins']}/{da['n']} wins)")
    return s


def write_report(analysis, out_dir):
    lines = []
    a = lines.append
    a("# Research-sweep analysis (post-Phase-4 pilots)\n")
    a("Generated by `python analyze_research.py`. Locked Phase-4 results "
      "stay frozen; these runs live in `results/research/` with separate "
      "tags and are **exploratory** (short horizons and/or pilot seeds).\n")
    v = analysis["validation"]
    a(f"- Files validated: **{v['checked_files']}**; validation errors: "
      f"**{len(v['errors'])}**")
    for err in v["errors"]:
        a(f"  - ERROR: {err}")
    if not analysis["presets"]:
        a("\nNo research runs found yet.")
    for preset in PRESET_ORDER:
        for steps_s, group in analysis["presets"].get(preset, {}).items():
            a(f"\n## Preset `{preset}` — {group['goal']} "
              f"(steps={steps_s}, anchor=`{group['anchor']}`)\n")
            for c in group["cells"].values():
                a(f"- {_cell_line(c, group['anchor'])}")
            a("\n| Config | Backend | Total | FFN | Active MACs | "
              "Val ppl (mean±sd) | n | Steps/s | Δ vs anchor | "
              "Locked asymmetric-init Kron Δ |")
            a("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for name, c in group["cells"].items():
                p = c["final_val_ppl"]
                da = c["delta_ppl_vs_anchor"]
                ds = (_pm(da["mean"], da["std"], sign=True)
                      + f" ({da['wins']}/{da['n']})" if da else "–")
                locked_ref = None
                for key in ("locked_asymmetric_kron_equal_active",
                            "locked_asymmetric_kron_equal_total"):
                    if key in c["locked_refs"]:
                        locked_ref = c["locked_refs"][key]
                os_ = (_pm(locked_ref["delta_mean"],
                           locked_ref["delta_std"], sign=True)
                       + f" ({locked_ref['wins']}/{locked_ref['n']})"
                       if locked_ref and locked_ref.get("n", 0) > 0
                       else "–")
                sps = c.get("steps_per_s_mean")
                sps_s = f"{sps:.2f}" if sps is not None else "–"
                a(f"| {name} | {c['ffn']} d_ff={c['d_ff']} | "
                  f"{c['total_params']:,} | {c['ffn_params']:,} | "
                  f"{c['active_macs_per_token_layer']:,} | "
                  f"{_pm(p['mean'], p['std'])} | {c['n_seeds']} | {sps_s} | "
                  f"{ds} | {os_} |")
            a("")
            # per-seed + locked asymmetric-init reference
            a("Per-seed final validation perplexity (and matching locked "
              "asymmetric-init reference at the same step count):\n")
            ref_key = None
            for key in ("locked_asymmetric_kron_equal_active",
                        "locked_asymmetric_kron_equal_total"):
                if any(key in c["locked_refs"]
                       for c in group["cells"].values()):
                    ref_key = key
                    break
            header = "| Config | " + " | ".join(
                f"s{s}" for s in range(MAX_SEED + 1)) + " |"
            a(header)
            a("|---|" + "---:|" * (MAX_SEED + 1))
            for name, c in group["cells"].items():
                ps = c["per_seed"]
                vals = [f"{ps[str(s)]['final_val_ppl']:.2f}"
                        if str(s) in ps else "–"
                        for s in range(MAX_SEED + 1)]
                a(f"| {name} | " + " | ".join(vals) + " |")
            if ref_key:
                ref = next((c["locked_refs"][ref_key]
                            for c in group["cells"].values()
                            if ref_key in c["locked_refs"]), None)
                if ref:
                    vals = [f"{ref['per_seed'][str(s)]:.2f}"
                            if str(s) in ref["per_seed"] else "–"
                            for s in range(MAX_SEED + 1)]
                    a(f"| locked {ref['regime']}/{ref['ffn']} "
                      f"({ref_key}) | " + " | ".join(vals) + " |")
            a("")
    if not analysis["presets"]:
        pass
    a("\n## Notes\n")
    a("- Locked asymmetric-init Kron references are read at the same "
      "optimizer-step "
      "boundary (locked curves evaluate every 200 steps; the pilot's last "
      "point is logged at step `steps-1`, so e.g. pilot 2,000 steps is "
      "compared with locked step 2,000).")
    a("- **LR schedule caveat:** locked runs used a 5,000-step OneCycle "
      "schedule, while pilot runs use an OneCycle schedule over their own "
      "step budget (e.g., 2,000). Cross-budget comparisons against locked "
      "checkpoints at the same step are therefore not schedule-matched and "
      "are indicative only; comparisons among pilot configs share one "
      "schedule.")
    a("- `n` less than 4 or steps less than 5,000 marks an exploratory "
      "pilot; do not treat these numbers as replacing the locked sweep.")
    a("- All comparisons are protocol 2 (deterministic eval, jitter off, "
      "fixed 128-window validation subset).")
    a("")
    with open(os.path.join(out_dir, "REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def _cfg_color(name):
    if name.startswith("dense_moe"):
        return "#D55E00"
    if name.startswith("dense"):
        return "#333333"
    if name.startswith("lowrank"):
        return "#CC79A7"
    if name.startswith(("kron_cal", "kronecker_cal")):
        return "#009E73"
    if name.startswith("monarch"):
        return "#0072B2"
    if name.startswith("scale"):
        return "#56B4E9"
    if name.startswith("hybrid"):
        return "#E69F00"
    if name.startswith("res"):
        return "#8E44AD"
    if name.startswith("kronecker"):
        return "#009E73"
    return "#666666"


def _bar_panel(ax, cells, order, title, refs=None):
    import numpy as np
    xs = np.arange(len(order))
    vals = [cells[n]["final_val_ppl"]["mean"] for n in order]
    sds = [cells[n]["final_val_ppl"]["std"] or 0.0 for n in order]
    colors = [_cfg_color(n) for n in order]
    ax.bar(xs, vals, yerr=sds, color=colors, alpha=0.85, capsize=3,
           edgecolor="white")
    for i, n in enumerate(order):
        ps = cells[n]["per_seed"]
        pvals = [ps[s]["final_val_ppl"] for s in sorted(ps)]
        jitter = np.linspace(-0.16, 0.16, len(pvals)) if len(pvals) > 1 else [0]
        ax.scatter(xs[i] + np.asarray(jitter), pvals, color="black", s=14,
                   zorder=4)
        if sds[i]:
            ax.text(xs[i], vals[i] + sds[i] + 0.35,
                    f"{vals[i]:.1f}", ha="center", va="bottom", fontsize=7)
        else:
            ax.text(xs[i], vals[i] + 0.35,
                    f"{vals[i]:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(xs)
    ax.set_xticklabels([CFG_LABELS.get(n, n) for n in order], fontsize=7)
    ax.set_ylabel("Final validation perplexity (lower is better)")
    ax.set_title(title, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    if refs:
        for label, val, color, style in refs:
            ax.axhline(val, color=color, linestyle=style, linewidth=1.1,
                       label=label)
        ax.legend(frameon=False, fontsize=6.4, loc="upper right")
    top = max([v + s for v, s in zip(vals, sds)] +
              [r[1] for r in (refs or [])])
    ax.set_ylim(0, top * (1.38 if refs else 1.12))


def make_figures(analysis, fig_dir):
    if not analysis["presets"]:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "legend.fontsize": 7.0, "figure.dpi": 160, "savefig.dpi": 200,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    os.makedirs(fig_dir, exist_ok=True)
    written = []

    iso = analysis["presets"].get("iso_total_724", {})
    if iso:
        steps_s = sorted(iso, key=int)[-1]
        steps = int(steps_s)
        group = iso[steps_s]
        cells = group["cells"]
        order = [n for n in ("dense186", "dense_moe23", "kronecker_cal_r6",
                             "lowrank_r6") if n in cells]
        if cells:
            fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
            refs = []
            locked_ref = None
            for key in ("locked_asymmetric_kron_equal_active",
                        "locked_kron_equal_active"):
                for name in ("kronecker_cal_r6", "lowrank_r6"):
                    if name in cells and key in cells[name]["locked_refs"]:
                        locked_ref = cells[name]["locked_refs"][key]
                        break
                if locked_ref:
                    break
            if locked_ref:
                refs.append((f"locked asymmetric-init Kron r6 @{steps} "
                             f"({locked_ref['ppl_mean']:.2f})",
                             locked_ref["ppl_mean"], "#0072B2", "--"))
            _bar_panel(axes[0], cells, order,
                       f"Iso-total ~724K: final ppl @ {steps} steps",
                       refs=refs)
            for name in order:
                c = cells[name]
                cur = c["curve"]
                xs = [p["step"] for p in cur]
                ys = [p["val_ppl_mean"] for p in cur]
                sd = [p["val_ppl_std"] or 0.0 for p in cur]
                col = _cfg_color(name)
                axes[1].plot(xs, ys, marker="o", markersize=2.5, linewidth=1.4,
                             color=col, label=CFG_LABELS.get(name, name)
                             .replace("\n", " "))
                axes[1].fill_between(
                    xs, [a - b for a, b in zip(ys, sd)],
                    [a + b for a, b in zip(ys, sd)], color=col, alpha=0.10,
                    linewidth=0)
            # locked asymmetric-init Kron active curve up to pilot steps
            if locked_data_curves := _locked_curve_for(
                    analysis, cells, steps, "locked_asymmetric_kron_equal_active",
                    "equal_active", "kronecker"):
                lx, ly = locked_data_curves
                axes[1].plot(lx, ly, linestyle="--", linewidth=1.2,
                             color="#0072B2",
                             label="locked asymmetric-init Kron r6")
            axes[1].set_yscale("log")
            axes[1].set_xlabel("Training step")
            axes[1].set_ylabel("Validation perplexity (mean ± s.d.)")
            axes[1].set_title(f"Iso-total ~724K curves (log scale)")
            axes[1].grid(alpha=0.25, which="both")
            axes[1].legend(frameon=False, fontsize=6.2, loc="upper right")
            fig.tight_layout()
            png = os.path.join(fig_dir, "research_pilot.png")
            svg = os.path.join(fig_dir, "research_pilot.svg")
            fig.savefig(png)
            fig.savefig(svg)
            plt.close(fig)
            written.extend([png, svg])

    arch = analysis["presets"].get("architecture", {})
    if arch:
        steps_s = sorted(arch, key=int)[-1]
        steps = int(steps_s)
        group = arch[steps_s]
        cells = group["cells"]
        order = [n for n in ("kron_cal_r6", "monarch_r6", "scale_r6",
                             "hybrid_r5_d30", "res_r4_res2") if n in cells]
        if cells:
            fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
            refs = []
            locked_ref = None
            anchor = cells.get("kron_cal_r6")
            if anchor:
                for key in ("locked_asymmetric_kron_equal_active",):
                    if key in anchor["locked_refs"]:
                        locked_ref = anchor["locked_refs"][key]
                        break
            if locked_ref:
                refs.append((f"locked asymmetric-init Kron r6 @{steps} "
                             f"({locked_ref['ppl_mean']:.2f})",
                             locked_ref["ppl_mean"], "#0072B2", "--"))
            _bar_panel(axes[0], cells, order,
                       f"Architecture variants @ {steps} steps", refs=refs)
            for name in order:
                c = cells[name]
                cur = c["curve"]
                xs = [p["step"] for p in cur]
                ys = [p["val_ppl_mean"] for p in cur]
                sd = [p["val_ppl_std"] or 0.0 for p in cur]
                col = _cfg_color(name)
                axes[1].plot(xs, ys, marker="o", markersize=2.5, linewidth=1.4,
                             color=col, label=CFG_LABELS.get(name, name)
                             .replace("\n", " "))
                axes[1].fill_between(
                    xs, [a - b for a, b in zip(ys, sd)],
                    [a + b for a, b in zip(ys, sd)], color=col, alpha=0.10,
                    linewidth=0)
            if locked_data_curves := _locked_curve_for(
                    analysis, cells, steps,
                    "locked_asymmetric_kron_equal_active",
                    "equal_active", "kronecker"):
                lx, ly = locked_data_curves
                axes[1].plot(lx, ly, linestyle="--", linewidth=1.2,
                             color="#0072B2",
                             label="locked asymmetric-init Kron r6")
            axes[1].set_yscale("log")
            axes[1].set_xlabel("Training step")
            axes[1].set_ylabel("Validation perplexity (mean ± s.d.)")
            axes[1].set_title("Architecture variants (log scale)")
            axes[1].grid(alpha=0.25, which="both")
            axes[1].legend(frameon=False, fontsize=6.2, loc="upper right")
            fig.tight_layout()
            png = os.path.join(fig_dir, "research_architecture.png")
            svg = os.path.join(fig_dir, "research_architecture.svg")
            fig.savefig(png)
            fig.savefig(svg)
            plt.close(fig)
            written.extend([png, svg])

    cal = analysis["presets"].get("calibrated", {})
    cal_r2 = None
    for steps_s in sorted(cal, key=int, reverse=True):
        if "kronecker_cal_r2" in cal[steps_s]["cells"]:
            cal_r2 = (steps_s, cal[steps_s]["cells"]["kronecker_cal_r2"],
                      cal[steps_s])
            break
    if cal_r2 is not None:
        steps_s, cell, group = cal_r2
        steps = int(steps_s)
        locked_ref = cell["locked_refs"].get(
            "locked_asymmetric_kron_equal_total")
        fig, ax = plt.subplots(figsize=(4.6, 3.3))
        _bar_panel(ax, {cell["name"]: cell}, [cell["name"]],
                   f"Calibrated asymmetric init r=2 @ {steps} steps",
                   refs=[(f"locked asymmetric-init Kron r2 @{steps} "
                          f"({locked_ref['ppl_mean']:.2f})"
                          if locked_ref else "locked asymmetric-init Kron r2",
                          locked_ref["ppl_mean"] if locked_ref else 0.0,
                          "#0072B2", "--")] if locked_ref else None)
        fig.tight_layout()
        png = os.path.join(fig_dir, "research_init_r2.png")
        svg = os.path.join(fig_dir, "research_init_r2.svg")
        fig.savefig(png)
        fig.savefig(svg)
        plt.close(fig)
        written.extend([png, svg])
    return written


def _locked_curve_for(analysis, cells, steps, ref_key, regime, ffn):
    """Mean locked reference curve up to ``steps`` if locked data available."""
    # Re-read locked curves from the locked directory recorded in analysis;
    # cheap (40 small JSONs). Kept optional: if missing, return None.
    locked_dir = analysis.get("_locked_dir")
    if not locked_dir or not os.path.isdir(locked_dir):
        return None
    try:
        locked = base.load_locked(locked_dir)
    except SystemExit:
        return None
    by_step = defaultdict(list)
    for seed in range(MAX_SEED + 1):
        res = locked.get(regime, {}).get(ffn, {}).get(seed)
        if not res:
            continue
        for p in res.get("curve", []):
            if p["step"] <= steps:
                by_step[p["step"]].append(p["val_ppl"])
    if not by_step:
        return None
    xs = sorted(by_step)
    ys = [_mean(by_step[x]) for x in xs]
    return xs, ys


def write_tex(analysis, tex_path, fig_dir="analysis/research"):
    """Emit the measured pilot paragraph + table as standalone research notes."""
    iso = analysis["presets"].get("iso_total_724", {})
    cal = analysis["presets"].get("calibrated", {})
    lines = []
    a = lines.append
    if not iso:
        a("% Auto-generated pilot text: no iso_total_724 runs available yet.")
        a("\\paragraph{Pilot study (pending).} The 2{,}000-step pilot has "
          "not completed; no pilot numbers are claimed.")
        with open(tex_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        return
    steps_s = sorted(iso, key=int)[-1]
    steps = int(steps_s)
    g = iso[steps_s]
    cells = g["cells"]
    names = [n for n in ("dense186", "dense_moe23", "kronecker_cal_r6",
                         "lowrank_r6") if n in cells]
    n_min = min(cells[n]["n_seeds"] for n in names)
    n_max = max(cells[n]["n_seeds"] for n in names)
    seed_word = "seed" if n_max == 1 else "seeds"
    seed_note = (f"{n_min}" if n_min == n_max else f"{n_min}--{n_max}")
    a(f"\\paragraph{{Pilot study ({steps:,}-step, {seed_note} {seed_word} "
      f"per configuration).}}")
    a(f"We ran the iso-total regime at $\\approx$724K total parameters for "
      f"{steps:,} optimizer steps (protocol 2, CPU) to test whether "
      f"calibrated asymmetric initialization, matched dense baselines, and "
      f"an iso-storage "
      f"low-rank control change the locked ordering. All numbers below are "
      f"measured from \\texttt{{results/research/}} and are exploratory "
      f"(short horizon, {seed_note} {seed_word}).")
    def cell_bits(name):
        c = cells[name]
        p = c["final_val_ppl"]
        if p["std"] is None:
            return f"${p['mean']:.2f}$ (n={c['n_seeds']}, s.d. n/a)"
        return f"${p['mean']:.2f} \\pm {p['std']:.2f}$ (n={c['n_seeds']})"
    kv = cells.get("kronecker_cal_r6")
    dl = cells.get("dense186")
    dmo = cells.get("dense_moe23")
    lr = cells.get("lowrank_r6")
    bits = []
    if kv:
        bits.append(f"calibrated asymmetric Kronecker at $r=6$ reaches "
                    f"{cell_bits('kronecker_cal_r6')} validation perplexity")
    if dl:
        bits.append(f"dense ($d_{{\\text{{ff}}}}=186$) reaches "
                    f"{cell_bits('dense186')}")
    if dmo:
        bits.append(f"dense-MoE ($d_{{\\text{{ff}}}}=23$) reaches "
                    f"{cell_bits('dense_moe23')}")
    if lr:
        bits.append(f"the iso-storage low-rank MoE control reaches "
                    f"{cell_bits('lowrank_r6')}")
    if bits:
        a("At this measured point, " + "; ".join(bits) + ".")
    if kv:
        for key, lab in [
            ("locked_asymmetric_kron_equal_active",
             "the locked asymmetric-initialization Kronecker $r=6$ run"),
            ("locked_kron_equal_active",
             "the locked asymmetric-initialization Kronecker $r=6$ run"),
        ]:
            ref = kv["locked_refs"].get(key)
            if ref and ref.get("n", 0) > 0:
                a(f"Against {lab} at locked step {steps:,} "
                  f"({_pm_tex(ref['ppl_mean'], ref['ppl_std'])}), "
                  f"the paired difference is "
                  f"{_pm_tex(ref['delta_mean'], ref['delta_std'], sign=True)} "
                  f"perplexity ({ref['wins']}/{ref['n']} seeds favor "
                  f"calibrated init).")
                if steps != 5000:
                    a("That cross-budget reference is not schedule-matched: "
                      "the locked run anneals over 5{,}000 steps while the "
                      "pilot anneals over "
                      f"{steps:,}, so the comparison is indicative only; "
                      "within-pilot comparisons share one schedule.")
                break
        for refkey, label in [
            ("dense186", "dense186"),
            ("dense_moe23", "dense-MoE (d_ff=23)"),
            ("lowrank_r6", "low-rank r=6"),
        ]:
            if refkey in cells and refkey != "kronecker_cal_r6":
                da = cells[refkey]["delta_ppl_vs_anchor"]
                if da:
                    a(f"Relative to the anchor, {label} differs by "
                      f"{_pm_tex(da['mean'], da['std'], sign=True)} perplexity "
                      f"({da['wins']}/{da['n']} seeds better).")
    # Calibrated r=2 mini-pilot if present
    cal_r2 = None
    for s_s in sorted(cal, key=int, reverse=True):
        if "kronecker_cal_r2" in cal[s_s]["cells"]:
            cal_r2 = (s_s, cal[s_s]["cells"]["kronecker_cal_r2"])
            break
    if cal_r2:
        st, c = cal_r2
        ref = c["locked_refs"].get("locked_asymmetric_kron_equal_total")
        p = c["final_val_ppl"]
        txt = (f"In a separate $r=2$ calibration pilot at {int(st):,} steps "
               f"(n={c['n_seeds']}), calibrated asymmetric initialization "
               f"reaches {_pm_tex(p['mean'], p['std'])}")
        if ref and ref.get("n", 0) > 0:
            txt += (f" versus {_pm_tex(ref['ppl_mean'], ref['ppl_std'])} "
                    f"for the locked asymmetric-init $r=2$ "
                    f"reference (paired delta "
                    f"{_pm_tex(ref['delta_mean'], ref['delta_std'], sign=True)}, "
                    f"{ref['wins']}/{ref['n']} seeds favor "
                    f"calibrated init)")
        a(txt + ".")
    a("")
    a("\\begin{table}[t]")
    a("\\centering")
    a(f"\\caption{{Exploratory {n_min}-seed iso-total pilot at "
      f"{steps:,} steps ($\\approx$724K total parameters; protocol 2). "
      "All cells are trained for the same budget; $\\Delta$ vs anchor is the "
      "paired perplexity difference (negative is better) and wins count "
      "seeds beating the anchor. Locked asymmetric-init reference is read at the "
      "same step count. Values are exploratory, not a replacement for the "
      "locked 5{,}000-step sweep.}")
    a("\\label{tab:pilot}")
    a("\\small")
    a("\\setlength{\\tabcolsep}{3.2pt}")
    a("\\resizebox{\\linewidth}{!}{%")
    a("\\begin{tabular}{lrrrrrr}")
    a("\\toprule")
    a("Config & Total params & FFN params & Active MACs & Val ppl & "
      "$\\Delta$ vs anchor & Locked asymmetric-init Kron $\\Delta$ \\\\")
    a("\\midrule")
    for name in names:
        c = cells[name]
        p = c["final_val_ppl"]
        ppl_tex = _pm_tex(p["mean"], p["std"])
        da = c["delta_ppl_vs_anchor"]
        ds = ((_pm_tex(da["mean"], da["std"], sign=True)
               + f" ({da['wins']}/{da['n']})") if da else "---")
        locked_ref = None
        for key in ("locked_asymmetric_kron_equal_active",
                    "locked_kron_equal_active"):
            if key in c["locked_refs"]:
                locked_ref = c["locked_refs"][key]
                break
        if locked_ref and locked_ref.get("n", 0) > 0:
            os_ = (_pm_tex(locked_ref["delta_mean"],
                           locked_ref["delta_std"], sign=True)
                   + f" ({locked_ref['wins']}/{locked_ref['n']})")
        else:
            os_ = "---"
        label = {
            "dense186": "Dense ($d_{\\text{ff}}=186$)",
            "dense_moe23": "Dense-MoE ($d_{\\text{ff}}=23$)",
            "kronecker_cal_r6":
                "Kronecker calibrated asymmetric ($r=6$)",
            "lowrank_r6": "Low-rank MoE ($r=6$)",
        }.get(name, name.replace("_", "\\_"))
        a(f"{label} & {c['total_params']:,} & {c['ffn_params']:,} & "
          f"{c['active_macs_per_token_layer']:,} & "
          f"{ppl_tex} & {ds} & {os_} \\\\")
    a("\\bottomrule")
    a("\\end{tabular}}")
    a("\\end{table}")
    a("")
    if dl and dmo and kv and lr:
        a(f"All four configurations match stored parameters "
          f"($\\approx$724K total) but not active compute: per token per "
          f"layer, dense ($d_{{\\text{{ff}}}}=186$) uses "
          f"{dl['active_macs_per_token_layer']:,} MACs and dense-MoE "
          f"($d_{{\\text{{ff}}}}=23$) {dmo['active_macs_per_token_layer']:,}, "
          f"versus {kv['active_macs_per_token_layer']:,} for calibrated "
          f"asymmetric Kronecker and "
          f"{lr['active_macs_per_token_layer']:,} for the iso-storage "
          f"low-rank control. This pilot therefore compares quality at "
          f"matched stored memory, not matched compute; the locked "
          f"equal-active comparison in Tables~\\ref{{tab:equal_active}} is "
          f"the compute-matched result.")
        a("")
    if "research_pilot" in _present_figures(analysis) and \
            os.path.exists(os.path.join(fig_dir, "research_pilot.png")):
        a("\\begin{figure}[t]")
        a("\\centering")
        a("\\includegraphics[width=0.98\\linewidth]"
          "{figures/research_pilot.png}")
        a(f"\\caption{{Exploratory iso-total $\\approx$724K pilot at "
          f"{steps:,} steps: final validation perplexity (left; bars mean, "
          "error bars s.d., dots individual seeds; dashed line locked "
          "asymmetric-init Kronecker $r=6$ at the same step count) and "
          "validation curves (right). Measured from "
          "\\texttt{results/research/}.}")
        a("\\label{fig:pilot}")
        a("\\end{figure}")
    if cal_r2 and os.path.exists(os.path.join(fig_dir,
                                              "research_init_r2.png")):
        a("\\begin{figure}[t]")
        a("\\centering")
        a("\\includegraphics[width=0.55\\linewidth]"
          "{figures/research_init_r2.png}")
        a(f"\\caption{{Calibrated asymmetric initialization at $r=2$ "
          "versus locked asymmetric-init Kronecker at the same step count.}}")
        a("\\label{fig:pilot_r2}")
        a("\\end{figure}")
    with open(tex_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _present_figures(analysis):
    # Tex/pdf checks correspond to what make_figures would render.
    out = set()
    if analysis["presets"].get("iso_total_724"):
        out.add("research_pilot")
    if analysis["presets"].get("architecture"):
        out.add("research_architecture")
    cal = analysis["presets"].get("calibrated", {})
    if any("kronecker_cal_r2" in g["cells"] for g in cal.values()):
        out.add("research_init_r2")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/research")
    ap.add_argument("--locked-dir", default=LOCKED_DIR_DEFAULT)
    ap.add_argument("--out-dir", default="analysis/research")
    ap.add_argument("--fig-dir", default="analysis/research")
    ap.add_argument("--tex-path", default="analysis/research/pilot_results.tex")
    ap.add_argument("--write-tex", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    analysis = analyze_research(args.results_dir, args.locked_dir)
    analysis["_locked_dir"] = args.locked_dir
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "research_summary.json"), "w") as f:
        json.dump(analysis, f, indent=1, allow_nan=False)
    write_csvs(analysis, args.out_dir)
    write_report(analysis, args.out_dir)
    if not args.no_figures:
        try:
            figs = make_figures(analysis, args.fig_dir)
            if figs:
                print("wrote figures:", ", ".join(figs))
        except ModuleNotFoundError as e:
            print("matplotlib unavailable; skipped figures:", e)
    if args.write_tex:
        write_tex(analysis, args.tex_path, args.fig_dir)
        print("wrote", args.tex_path)
    v = analysis["validation"]
    print(f"Validated {v['checked_files']} research file(s); "
          f"{len(v['errors'])} error(s)")
    for err in v["errors"]:
        print("  ERROR:", err, file=sys.stderr)
    for preset in PRESET_ORDER:
        for steps_s, g in analysis["presets"].get(preset, {}).items():
            print(f"\n[{preset} steps={steps_s} anchor={g['anchor']}]")
            for name, c in g["cells"].items():
                p = c["final_val_ppl"]
                sd = f"{p['std']:.2f}" if p["std"] is not None else "n/a"
                print(f"  {name:20s} ppl={p['mean']:6.2f}±{sd} "
                      f"n={c['n_seeds']} total={c['total_params']:,} "
                      f"ffn={c['ffn_params']:,} "
                      f"macs={c['active_macs_per_token_layer']:,}")
    if v["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    raise SystemExit(main())
