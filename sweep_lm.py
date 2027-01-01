#!/usr/bin/env python3
"""Phase 4 matched-comparison sweep: 5 FFN backends x 2 compute regimes.

The question (ROADMAP Phase 4): at a matched budget, does the Kronecker
factorization buy validation loss for the same memory and/or the same
compute?  We hold the transformer trunk, data, optimizer, lr, batch, seq,
eval cadence and step count fixed and vary only the FFN backend. By default
every configuration is trained at seeds {0, 1, 2, 3}; all backends share the
same batch stream and validation subset for a given seed. Runs are seed-major
(seed -> regime -> backend), so a time-limited session finishes complete
matched seed blocks across both regimes before moving to the next seed.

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
`results/kron_moe_results/lm_<ffn>_<data>_<regime>_s<seed>[_<tag>].json`
immediately on completion, so a Colab disconnect keeps finished runs
(`--resume` skips matching finished files and refuses stale protocol/config
JSONs). A rolled-up `results/kron_moe_results/sweep_<data>[_<tag>].json`
(mean/std/min/max per cell, per-seed records, paired delta vs the regime
anchor) is rebuilt from all valid on-disk run files after every run. A failed run does not abort the
sweep: it is recorded under "failures", the remaining runs continue, and the
process exits non-zero at the end (rerun with --resume to retry failures).

Colab Drive backup: with `--backup-dir auto` (default) and Drive really
mounted at /content/drive, every completed run JSON and the summary are
mirrored to /content/drive/MyDrive/kron_moe_results via atomic copies; with
--resume on a fresh runtime, missing lm_*.json / sweep_*.json results are
restored from there first. A plain local folder is never mistaken for a
mounted Drive (pass --backup-dir <path> on non-Colab machines); use
`--backup-dir none` to disable.

Examples:
    python sweep_lm.py --dry
    python sweep_lm.py --data tinystories --steps 5000            # 40 runs
    python sweep_lm.py --data tinystories --steps 5000 --resume   # continue
    python sweep_lm.py --data tinystories --steps 5000 --seeds 0,1
    python sweep_lm.py --data synthetic --steps 200 --seeds 0,1 --tag smoke \\
        --only kronecker3 --only kronecker-hier                   # local smoke
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

from kronecker.dims import kron_pair, kron_triple, swiglu_shapes
from kronecker.transformer import MiniLM
import train_lm

ROOT = os.path.dirname(os.path.abspath(__file__))
BACKENDS = ["kronecker", "kronecker3", "kronecker-hier", "dense-moe", "dense"]
DEFAULT_SEEDS = [0, 1, 2, 3]
DRIVE_MOUNT_ROOT = "/content/drive/MyDrive"
DEFAULT_BACKUP_SUBDIR = "kron_moe_results"
# Locked Phase-4 artifacts live here (tracked in git); --resume skips them.
RESULTS_REL = "results/kron_moe_results"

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
    if ffn in ("kronecker", "kronecker-cal", "kronecker-monarch",
               "kronecker-scale", "kronecker-hybrid", "kronecker-res"):
        e, r = kw.get("n_experts", 8), kw.get("rank", 2)
        k, rs = kw.get("top_k", 2), kw.get("r_shared", 1)
        macs = (k * r + rs) * _pair_macs_per_rank(d_model, d_ff) + d_model * e
        if ffn == "kronecker-hybrid":
            macs += 3 * d_model * kw.get("dense_shared_ff", 0)
        elif ffn == "kronecker-res":
            macs += k * kw.get("res_rank", 0) * 3 * (d_model + d_ff)
        return macs
    if ffn == "lowrank-moe":
        e, r = kw.get("n_experts", 8), kw.get("rank", 2)
        k, rs = kw.get("top_k", 2), kw.get("r_shared", 1)
        # per rank across gate/up/down: 3 projections x (d_in + d_out)
        return (k * r + rs) * 3 * (d_model + d_ff) + d_model * e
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
    if ffn in ("kronecker", "kronecker3", "kronecker-cal", "kronecker-hybrid",
               "kronecker-res", "kronecker-monarch", "kronecker-scale",
               "lowrank-moe"):
        flags += ["--n-experts", str(kw["n_experts"]),
                  "--rank", str(kw["rank"]),
                  "--r-shared", str(kw["r_shared"]),
                  "--top-k", str(kw["top_k"]),
                  "--jitter", str(kw["jitter"])]
        if ffn == "kronecker-hybrid":
            flags += ["--dense-shared-ff", str(kw.get("dense_shared_ff", 0))]
        elif ffn == "kronecker-res":
            flags += ["--res-rank", str(kw.get("res_rank", 0)),
                      "--res-init-scale", str(kw.get("res_init_scale", 0.1))]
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


def parse_seeds(spec: str) -> list[int]:
    """Parse a comma-separated seed list (order preserved, duplicates dropped)."""
    seeds: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            value = int(part)
        except ValueError:
            raise ValueError(f"invalid seed {part!r} in {spec!r}") from None
        if value < 0:
            raise ValueError(f"seeds must be >= 0, got {value}")
        seeds.append(value)
    if not seeds:
        raise ValueError("--seeds must list at least one non-negative integer")
    return list(dict.fromkeys(seeds))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Phase 4 matched sweep: 5 backends x 2 regimes x seeds")
    ap.add_argument("--data", choices=["synthetic", "tinystories"],
                    default="tinystories")
    ap.add_argument("--steps", type=int, default=5000,
                    help="training steps per run (Phase 4 gate: >= 5000)")
    ap.add_argument("--seeds", type=str, default=None,
                    help="comma-separated seeds to run (default: 0,1,2,3)")
    ap.add_argument("--seed", type=int, default=None,
                    help="shorthand for --seeds <S> (single-seed run)")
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
                    help="skip runs whose result JSON matches config; also "
                         "restores missing result JSONs from --backup-dir")
    ap.add_argument("--backup-dir", type=str, default="auto",
                    help="mirror/restore result JSONs here; 'auto' uses "
                         "/content/drive/MyDrive/kron_moe_results when Colab "
                         "Drive is mounted, 'none' disables")
    ap.add_argument("--dry", action="store_true",
                    help="print the matched config table and exit (no training)")
    return ap


def _resolve_seeds(args: argparse.Namespace) -> list[int]:
    if args.seeds is not None and args.seed is not None:
        raise ValueError("use either --seeds or --seed, not both")
    if args.seeds is not None:
        return parse_seeds(args.seeds)
    if args.seed is not None:
        if args.seed < 0:
            raise ValueError(f"seeds must be >= 0, got {args.seed}")
        return [args.seed]
    return list(DEFAULT_SEEDS)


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


def run_tag(regime: str, seed: int, tag: str = "") -> str:
    base = f"{regime}_s{seed}"
    return f"{base}_{tag}" if tag else base


def run_out_path(args: argparse.Namespace, regime: str, ffn: str,
                 seed: int) -> str:
    """Per-run result path (relative to ROOT), matching train_lm.py's --tag."""
    tag = run_tag(regime, seed, args.tag)
    return f"{RESULTS_REL}/lm_{ffn}_{args.data}_{tag}.json"


def summary_out_path(args: argparse.Namespace) -> str:
    name = f"sweep_{args.data}_{args.tag}.json" if args.tag \
        else f"sweep_{args.data}.json"
    return f"{RESULTS_REL}/{name}"


# ----------------------------------------------------------- Colab Drive backup
def _path_is_under(path: str, root: str) -> bool:
    path = os.path.abspath(path)
    root = os.path.abspath(root)
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:  # different drives on Windows
        return False


def _drive_is_mounted(mount_root: str = DRIVE_MOUNT_ROOT) -> bool:
    """True when Colab Drive is really mounted at/over mount_root.

    isdir() alone is not enough: an earlier `!mkdir -p ...` can leave a plain
    local directory at /content/drive/MyDrive that silently pretends to be
    persistent Drive storage. Colab mounts Drive as a FUSE filesystem on
    /content/drive (the parent of MyDrive), so require a real mount point.
    """
    if not os.path.isdir(mount_root):
        return False
    if os.path.ismount(mount_root):
        return True
    parent = os.path.dirname(os.path.abspath(mount_root))
    if os.path.ismount(parent):
        return True
    real = os.path.realpath(mount_root)
    return real != os.path.abspath(mount_root) and (
        os.path.ismount(real)
        or os.path.ismount(os.path.dirname(real)))


def resolve_backup_dir(spec: str, *,
                       mount_root: str = DRIVE_MOUNT_ROOT,
                       default_subdir: str = DEFAULT_BACKUP_SUBDIR
                       ) -> str | None:
    """Resolve --backup-dir to an absolute directory, or None if disabled.

    'auto' mirrors to <mount_root>/<default_subdir> only when Drive is
    really mounted; otherwise backup is disabled. An explicit path under the
    Drive root is refused when Drive is not mounted, so a stray local folder
    cannot masquerade as persistent Drive storage.
    """
    spec = str(spec or "").strip()
    if spec.lower() in {"", "none", "off", "disabled"}:
        return None
    if spec.lower() == "auto":
        if _drive_is_mounted(mount_root):
            return os.path.join(mount_root, default_subdir)
        return None
    path = os.path.abspath(os.path.expanduser(spec))
    drive_root = os.path.dirname(os.path.abspath(mount_root))
    if _path_is_under(path, drive_root) and not _drive_is_mounted(mount_root):
        raise ValueError(
            f"--backup-dir {path} is under {drive_root}, but "
            f"{mount_root} is not mounted. Mount Colab Drive first "
            "(from google.colab import drive; "
            "drive.mount('/content/drive')) or pass --backup-dir auto / "
            "--backup-dir none.")
    return path


def _atomic_copy(src: str, dst: str) -> None:
    """Copy src -> dst through a temp file in dst's directory + os.replace."""
    if os.path.abspath(src) == os.path.abspath(dst):
        return
    dst_dir = os.path.dirname(os.path.abspath(dst))
    os.makedirs(dst_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=dst_dir)
    try:
        with os.fdopen(fd, "wb") as out, open(src, "rb") as inp:
            shutil.copyfileobj(inp, out)
            out.flush()
            try:
                os.fsync(out.fileno())
            except OSError:
                pass  # some FUSE mounts do not support fsync
        os.replace(tmp, dst)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def restore_missing_from_backup(backup_dir: str | None,
                                results_dir: str | None = None
                                ) -> list[str]:
    """Restore missing lm_*.json / sweep_*.json files from backup_dir.

    Local files always win (never overwritten). Returns restored filenames.
    Backup errors are reported as warnings and never abort the sweep.
    """
    if not backup_dir or not os.path.isdir(backup_dir):
        return []
    if results_dir is None:
        results_dir = os.path.join(ROOT, RESULTS_REL)
    try:
        names = sorted(os.listdir(backup_dir))
        os.makedirs(results_dir, exist_ok=True)
    except OSError as e:
        print(f"[backup] WARNING: cannot read backup dir: {e}", flush=True)
        return []
    restored: list[str] = []
    for name in names:
        if not name.endswith(".json") or not (
                name.startswith("lm_") or name.startswith("sweep_")):
            continue
        src = os.path.join(backup_dir, name)
        if not os.path.isfile(src):
            continue
        dst = os.path.join(results_dir, name)
        if os.path.exists(dst):
            continue
        try:
            _atomic_copy(src, dst)
            restored.append(name)
        except Exception as e:  # noqa: BLE001 - backup must never kill sweep
            print(f"[backup] WARNING: failed to restore {name}: {e}",
                  flush=True)
    return restored


def mirror_file(backup_dir: str | None, path: str) -> bool:
    """Atomically mirror a result/summary JSON into backup_dir; never raises."""
    if not backup_dir:
        return False
    name = os.path.basename(path)
    dst = os.path.join(backup_dir, name)
    try:
        if os.path.abspath(path) == os.path.abspath(dst):
            return True
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        _atomic_copy(path, dst)
        return True
    except Exception as e:  # noqa: BLE001 - backup must never kill sweep
        print(f"[backup] WARNING: failed to mirror {name}: {e}", flush=True)
        return False


def _write_and_mirror_summary(summary_abs: str, summary: dict,
                              backup_dir: str | None) -> None:
    _write_summary(summary_abs, summary)
    if backup_dir and mirror_file(backup_dir, summary_abs):
        print(f"[backup] mirrored {os.path.basename(summary_abs)}", flush=True)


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


# ------------------------------------------------------- discovery / matching
def _load_existing(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _matches(res: dict, args: argparse.Namespace, ffn: str, d_ff: int,
             kw: dict, seed: int) -> bool:
    """True iff a saved result was produced by the exact config we want now."""
    cfg = res.get("config") or {}
    return (
        res.get("protocol") == train_lm.PROTOCOL
        and res.get("ffn") == ffn
        and res.get("data") == args.data
        and res.get("steps") == args.steps
        and res.get("seed") == seed
        and cfg.get("d_ff") == d_ff
        and cfg.get("ffn_kwargs") == kw
        and cfg.get("batch") == args.batch
        and cfg.get("seq") == args.seq
        and cfg.get("lr") == args.lr
        and cfg.get("eval_every") == args.eval_every
        and cfg.get("vocab_cap") == args.vocab
        and cfg.get("d_model") == BASE_MODEL["d_model"]
        and cfg.get("layers") == BASE_MODEL["n_layers"]
        and cfg.get("heads") == BASE_MODEL["n_heads"]
    )


def _summary_record(res: dict, ffn: str, d_ff: int, kw: dict, path: str,
                    seed: int) -> dict:
    curve = res.get("curve") or [{}]
    secs = res.get("secs")
    last = curve[-1]
    return {
        "ffn": ffn,
        "seed": seed,
        "protocol": res.get("protocol"),
        "d_ff": d_ff,
        "ffn_kwargs": kw,
        "total_params": res.get("total_params"),
        "ffn_params": res.get("ffn_params"),
        "active_macs_per_token_layer":
            active_macs_per_token(ffn, BASE_MODEL["d_model"], d_ff, kw),
        "steps": res.get("steps"),
        "device": res.get("device"),
        "secs": secs,
        "steps_per_s": (res.get("steps") / secs) if secs else None,
        "final_val_ce": res.get("final_val_ce", last.get("val_ce")),
        "final_val_ppl": res.get("final_val_ppl", last.get("val_ppl")),
        "result_path": path,
    }


def _discover_records(args: argparse.Namespace) -> dict:
    """Scan result files on disk for every valid (regime, backend, seed).

    The summary is rebuilt from disk, so runs completed in earlier sessions
    (or with a different --seeds / --only selection) are never lost.
    """
    out: dict[str, dict[str, dict[int, dict]]] = {
        regime: {ffn: {} for ffn in BACKENDS} for regime in REGIMES
    }
    for regime, spec in REGIMES.items():
        for ffn, d_ff, kw in spec["runs"]:
            prefix = f"lm_{ffn}_{args.data}_{regime}_s"
            results_abs = os.path.join(ROOT, RESULTS_REL)
            if args.tag:
                pattern = os.path.join(
                    results_abs,
                    f"{prefix}*_{glob.escape(args.tag)}.json")
                rx = re.compile(
                    rf"^{re.escape(prefix)}(\d+)_{re.escape(args.tag)}\.json$")
            else:
                pattern = os.path.join(results_abs, f"{prefix}*.json")
                rx = re.compile(rf"^{re.escape(prefix)}(\d+)\.json$")
            for abs_path in sorted(glob.glob(pattern)):
                m = rx.match(os.path.basename(abs_path))
                if not m:
                    continue
                seed = int(m.group(1))
                res = _load_existing(abs_path)
                if res is None or not _matches(res, args, ffn, d_ff, kw, seed):
                    continue
                rel = os.path.relpath(abs_path, ROOT)
                out[regime][ffn][seed] = _summary_record(
                    res, ffn, d_ff, kw, rel, seed)
    return out


# -------------------------------------------------------------- aggregation
def _mean_std(vals: list) -> dict:
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    n = len(xs)
    if n == 0:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    mean = sum(xs) / n
    std = (math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1))
           if n > 1 else None)
    return {"mean": mean, "std": std, "min": min(xs), "max": max(xs), "n": n}


def _aggregate_cell(seed_records: dict[int, dict],
                    anchor_ppl_by_seed: dict[int, float] | None) -> dict:
    seeds = sorted(seed_records)
    recs = [seed_records[s] for s in seeds]
    deltas = []
    if anchor_ppl_by_seed:
        for s in seeds:
            ppl = seed_records[s].get("final_val_ppl")
            anchor_ppl = anchor_ppl_by_seed.get(s)
            if ppl is not None and anchor_ppl is not None:
                deltas.append(ppl - anchor_ppl)
    first = recs[0]
    return {
        "d_ff": first["d_ff"],
        "ffn_kwargs": first["ffn_kwargs"],
        "total_params": first["total_params"],
        "ffn_params": first["ffn_params"],
        "active_macs_per_token_layer":
            first["active_macs_per_token_layer"],
        "seeds": seeds,
        "n_seeds": len(seeds),
        "devices": sorted({r["device"] for r in recs if r.get("device")}),
        "final_val_ce": _mean_std([r.get("final_val_ce") for r in recs]),
        "final_val_ppl": _mean_std([r.get("final_val_ppl") for r in recs]),
        "steps_per_s": _mean_std([r.get("steps_per_s") for r in recs]),
        "delta_ppl_vs_anchor": (_mean_std(deltas) if deltas else None),
        "per_seed": {str(s): seed_records[s] for s in seeds},
    }


def build_summary(args: argparse.Namespace, seeds: list[int],
                  records: dict, failures: list[dict] | None = None) -> dict:
    regimes_summary = {}
    devices: set[str] = set()
    for regime, spec in REGIMES.items():
        anchor_ffn = spec["anchor"][0]
        anchor_recs = records.get(regime, {}).get(anchor_ffn, {})
        anchor_ppl = {
            s: r["final_val_ppl"] for s, r in anchor_recs.items()
            if r.get("final_val_ppl") is not None
        }
        cells = {}
        for ffn, d_ff, kw in spec["runs"]:
            seed_recs = records.get(regime, {}).get(ffn, {})
            if not seed_recs:
                continue
            for r in seed_recs.values():
                if r.get("device"):
                    devices.add(r["device"])
            cells[ffn] = _aggregate_cell(seed_recs, anchor_ppl)
        regimes_summary[regime] = {
            "goal": spec["goal"],
            "match": spec["match"],
            "anchor": anchor_ffn,
            "cells": cells,
        }
    summary = {
        "protocol": train_lm.PROTOCOL,
        "data": args.data,
        "steps": args.steps,
        "seeds": list(seeds),
        "batch": args.batch,
        "seq": args.seq,
        "lr": args.lr,
        "eval_every": args.eval_every,
        "vocab": args.vocab,
        "devices": sorted(devices),
        "regimes": regimes_summary,
    }
    if failures:
        summary["failures"] = failures
    return summary


def _write_summary(summary_path: str, summary: dict) -> None:
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    tmp = summary_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(summary, f, indent=1, allow_nan=False)
    os.replace(tmp, summary_path)


def _print_summary(summary: dict) -> None:
    print("\n== sweep results ==")
    print(f"data={summary['data']} steps={summary['steps']} "
          f"seeds_requested={summary['seeds']} "
          f"protocol={summary['protocol']} devices={summary['devices']}")
    print(f"{'regime':13s} {'backend':16s} {'total':>9s} {'activeMAC':>10s} "
          f"{'val_ppl':>9s} {'±std':>6s} {'dppl':>8s} {'n':>2s} "
          f"{'steps/s':>8s}  per-seed ppl")
    for regime, rinfo in summary["regimes"].items():
        for ffn, cell in rinfo["cells"].items():
            ppl = cell["final_val_ppl"]
            ppl_s = (f"{ppl['mean']:9.2f}" if ppl["mean"] is not None
                     else f"{'n/a':>9s}")
            std_s = (f"{ppl['std']:6.2f}" if ppl["std"] is not None
                     else f"{'n/a':>6s}")
            delta = cell.get("delta_ppl_vs_anchor")
            d_s = (f"{delta['mean']:+8.2f}"
                   if delta and delta["mean"] is not None else f"{'n/a':>8s}")
            sps = cell["steps_per_s"]["mean"]
            sps_s = f"{sps:8.2f}" if sps else f"{'n/a':>8s}"
            per_seed = " ".join(
                f"s{s}=" + (f"{cell['per_seed'][str(s)]['final_val_ppl']:.2f}"
                            if cell["per_seed"][str(s)].get("final_val_ppl")
                            is not None else "n/a")
                for s in cell["seeds"])
            print(f"{regime:13s} {ffn:16s} {cell['total_params']:9,d} "
                  f"{cell['active_macs_per_token_layer']:10,d} {ppl_s} "
                  f"{std_s} {d_s} {cell['n_seeds']:2d} {sps_s}  {per_seed}")
    mixed = []
    for regime, rinfo in summary["regimes"].items():
        for ffn, cell in rinfo["cells"].items():
            devs = cell.get("devices") or []
            if len(devs) > 1:
                mixed.append(f"{regime}/{ffn} ({'+'.join(devs)})")
    if mixed:
        print("NOTE: cells mixing devices across seeds (CPU+GPU): "
              + ", ".join(mixed))


def main() -> None:
    args = build_parser().parse_args()
    if args.dry:
        dry_report(args)
        return
    try:
        seeds = _resolve_seeds(args)
        backup_dir = resolve_backup_dir(args.backup_dir)
    except ValueError as e:
        raise SystemExit(str(e))

    backup_requested = (args.backup_dir or "").strip().lower() not in {
        "", "none", "off", "disabled"}
    if backup_dir is not None:
        try:
            os.makedirs(backup_dir, exist_ok=True)
        except OSError as e:
            print(f"[backup] WARNING: cannot create {backup_dir}: {e}; "
                  f"backup disabled", flush=True)
            backup_dir = None
            backup_requested = False
    if backup_dir:
        print(f"[backup] -> {backup_dir}", flush=True)
        if args.resume:
            restored = restore_missing_from_backup(backup_dir)
            if restored:
                print(f"[backup] restored {len(restored)} missing file(s) "
                      f"from {backup_dir}", flush=True)
    elif backup_requested:
        print(f"[backup] disabled (no mounted Colab Drive at "
              f"{DRIVE_MOUNT_ROOT})", flush=True)

    summary_rel = summary_out_path(args)
    summary_abs = os.path.join(ROOT, summary_rel)
    failures: list[dict] = []
    records = _discover_records(args)
    _write_and_mirror_summary(
        summary_abs, build_summary(args, seeds, records, failures), backup_dir)

    for seed in seeds:
        for regime in _selected_regimes(args):
            for ffn, d_ff, kw in _selected_runs(args, regime):
                run_path = run_out_path(args, regime, ffn, seed)
                abs_run = os.path.join(ROOT, run_path)
                res = _load_existing(abs_run) if args.resume else None
                if res is not None and _matches(res, args, ffn, d_ff, kw, seed):
                    print(f"[resume] {run_path} matches config, skipping")
                    continue
                if args.resume and os.path.exists(abs_run):
                    print(f"[resume] {run_path} stale/mismatched -> rerunning")
                tag = run_tag(regime, seed, args.tag)
                cmd = [
                    sys.executable, "-u", os.path.join(ROOT, "train_lm.py"),
                    "--ffn", ffn, "--data", args.data,
                    "--steps", str(args.steps), "--seed", str(seed),
                    "--eval-every", str(args.eval_every),
                    "--batch", str(args.batch), "--seq", str(args.seq),
                    "--lr", str(args.lr), "--vocab", str(args.vocab),
                    "--d-ff", str(d_ff), "--tag", tag,
                    "--out-dir", RESULTS_REL,
                ] + backend_flags(ffn, kw)
                print(f"\n>>> [{regime}] {ffn} seed={seed} (d_ff={d_ff})",
                      flush=True)
                print("$ " + shlex.join(cmd), flush=True)
                try:
                    subprocess.run(cmd, cwd=ROOT, check=True)
                except subprocess.CalledProcessError as e:
                    err = f"exit {e.returncode}"
                    print(f"!! FAILED [{regime}] {ffn} seed={seed}: {err}",
                          flush=True)
                    failures.append({"regime": regime, "ffn": ffn,
                                     "seed": seed, "error": err})
                    records = _discover_records(args)
                    _write_and_mirror_summary(
                        summary_abs,
                        build_summary(args, seeds, records, failures),
                        backup_dir)
                    continue
                res = _load_existing(abs_run)
                if res is None or not _matches(res, args, ffn, d_ff, kw, seed):
                    err = f"missing or invalid result JSON: {run_path}"
                    print(f"!! FAILED [{regime}] {ffn} seed={seed}: {err}",
                          flush=True)
                    failures.append({"regime": regime, "ffn": ffn,
                                     "seed": seed, "error": err})
                elif mirror_file(backup_dir, abs_run):
                    print(f"[backup] mirrored {os.path.basename(run_path)}",
                          flush=True)
                records = _discover_records(args)
                _write_and_mirror_summary(
                    summary_abs,
                    build_summary(args, seeds, records, failures), backup_dir)

    records = _discover_records(args)
    summary = build_summary(args, seeds, records, failures)
    _write_and_mirror_summary(summary_abs, summary, backup_dir)
    _print_summary(summary)
    print(f"summary -> {summary_rel}")
    if failures:
        print(f"\n{len(failures)} run(s) failed; "
              f"rerun with --resume to retry them.")
        raise SystemExit(1)


if __name__ == "__main__":
    raise SystemExit(main())
