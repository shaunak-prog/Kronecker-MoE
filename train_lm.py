#!/usr/bin/env python3
"""Mini-LM comparison: Kronecker-MoE vs dense-expert MoE vs dense FFN,
same trunk, same data, same optimizer. This is the first REAL science:
loss-per-parameter and loss-per-active-parameter curves at toy scale.

Corpora:
  --data synthetic   deterministic template stories (default; runs anywhere)
  --data tinystories first ~16 MB of TinyStories-train.txt from the HuggingFace
                     hub (needs network), word-level vocab built from it

Backends (--ffn):
  kronecker        2-factor Kronecker-MoE (CORE)
  kronecker3       flat 3-factor Kronecker-MoE (V1)
  kronecker-hier   hierarchical 3-factor Kronecker-MoE (V2)
  kronecker-cal    2-factor + calibrated asymmetric init (V3)
  kronecker-hybrid Kronecker experts + dense shared SwiGLU branch (V4)
  kronecker-res    Kronecker base + per-expert low-rank residual (V4)
  kronecker-monarch rank-permuted Kronecker / butterfly (V4)
  kronecker-scale  calibrated Kronecker + per-projection output scales (V4)
  lowrank-moe      iso-storage low-rank dense-expert MoE control
  dense-moe        dense-expert MoE baseline (Mixtral-style)
  dense            dense SwiGLU FFN reference

Example (CPU overnight sweep, one backend at a time):
    python train_lm.py --ffn kronecker  --data tinystories --steps 4000
    python train_lm.py --ffn dense-moe  --data tinystories --steps 4000
    python train_lm.py --ffn dense      --data tinystories --steps 4000

Writes results/lm_<ffn>_<data>[_<tag>].json (loss curve + final metrics).
The two-regime matched sweep lives in sweep_lm.py.

Eval protocol (PROTOCOL=2): validation runs in model.eval() with router
jitter off on a FIXED 128-window subset (deterministic, so curves from
different backends/seeds are directly comparable). Curve entries also carry
a routing-telemetry snapshot.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request

import torch

from kronecker import MiniLM, pick_device, setup_cpu_threads

TS_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
TS_BYTES = 16 * 1024 * 1024
SYN_SENTENCES = [
    "the little cat sat on the warm mat near the red door",
    "sam wanted a cookie so he asked his mother politely",
    "the big dog ran across the green field and barked loudly",
    "anna read a book about stars and the dark blue sky",
    "the boy and the girl built a tall tower with wooden blocks",
    "rain fell softly on the tin roof while the kettle sang",
    "the old turtle carried a heavy shell up the sandy hill",
    "maya found a shiny coin under the cushion of her chair",
    "two ducks paddled across the small pond behind the farm",
    "the kind teacher wrote a long story on the white board",
    "night came quickly and the moon rose over the quiet town",
    "the train whistle blew twice before it left the station",
]

FFN_CHOICES = ["kronecker", "kronecker3", "kronecker-hier", "kronecker-cal",
               "kronecker-hybrid", "kronecker-res", "kronecker-monarch",
               "kronecker-scale", "lowrank-moe", "dense-moe", "dense"]

# Bump when the eval protocol or result schema changes incompatibly; sweep_lm
# refuses to resume JSONs with a different protocol version so runs are never
# mixed silently.
PROTOCOL = 2
VAL_EVAL_WINDOWS = 128
VAL_SUBSET_SEED = 12345
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
AUX_ALPHA = 0.01


def synth_corpus(n_tokens: int, seed: int = 0) -> list[str]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n_tokens):
        out.append(SYN_SENTENCES[int(torch.randint(0, len(SYN_SENTENCES), (1,), generator=g))])
    return out


def _download_tinystories_head(path: str) -> None:
    """Download the first TS_BYTES(+1) bytes atomically into ``path``."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".part"
    req = urllib.request.Request(TS_URL, headers={"Range": f"bytes=0-{TS_BYTES}"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            # Cap the read: if a mirror ignores the Range header we must not
            # pull the whole ~2 GB file into memory.
            data = r.read(TS_BYTES + 1)
            if len(data) < TS_BYTES:
                raise IOError(f"short download: {len(data)} < {TS_BYTES} bytes")
            f.write(data)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def load_tinystories(path: str = "data/tinystories_head.txt", retries: int = 3) -> list[str]:
    # A truncated cache from an interrupted download would silently poison every
    # later run, so require the full head and write atomically via a .part file.
    if not (os.path.exists(path) and os.path.getsize(path) >= TS_BYTES):
        print(f"downloading first {TS_BYTES // (1024 * 1024)} MB of TinyStories...")
        last_err: Exception | None = None
        for attempt in range(max(1, retries)):
            try:
                _download_tinystories_head(path)
                last_err = None
                break
            except Exception as e:  # transient Colab/HF network hiccups
                last_err = e
                if attempt + 1 < retries:
                    time.sleep(2 * (attempt + 1))
        if last_err is not None:
            raise RuntimeError(f"failed to download TinyStories head: {last_err}")
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        words = f.read().lower().split()
    return words


def build_vocab(words: list[str], size: int) -> tuple[dict, list]:
    counts: dict[str, int] = {}
    for w in words:
        w = "".join(ch for ch in w if ch.isalpha()) or " "
        if w != " ":
            counts[w] = counts.get(w, 0) + 1
    vocab = ["<pad>", "<unk>"] + [w for w, _ in sorted(
        counts.items(), key=lambda kv: -kv[1])[: size - 2]]
    return {w: i for i, w in enumerate(vocab)}, vocab


def encode(words: list[str], vocab: dict, stride: int, seq: int) -> torch.Tensor:
    ids = [vocab.get("".join(c for c in w if c.isalpha()) or " ", 1) for w in words]
    return torch.tensor(
        [ids[i: i + seq + 1] for i in range(0, len(ids) - seq - 1, stride)],
        dtype=torch.long,
    ).narrow(1, 0, seq + 1)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ffn", choices=FFN_CHOICES, default="kronecker")
    ap.add_argument("--data", choices=["synthetic", "tinystories"], default="synthetic")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--d-ff", type=int, default=352)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--vocab", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    # FFN shape knobs -- consulted only by the backend that uses them, so the
    # defaults reproduce the locked 2-factor / dense-MoE configs exactly.
    ap.add_argument("--n-experts", type=int, default=8)
    ap.add_argument("--rank", type=int, default=2)
    ap.add_argument("--r-shared", type=int, default=1)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--n-domains", type=int, default=4)
    ap.add_argument("--n-specialists", type=int, default=4)
    ap.add_argument("--r-base", type=int, default=1)
    ap.add_argument("--top-k-domains", type=int, default=1)
    ap.add_argument("--top-k-specialists", type=int, default=2)
    ap.add_argument("--jitter", type=float, default=0.1)
    # Step-2 architectural variant knobs (ignored by other backends).
    ap.add_argument("--dense-shared-ff", type=int, default=0,
                    help="hybrid branch hidden width for kronecker-hybrid")
    ap.add_argument("--res-rank", type=int, default=0,
                    help="per-expert low-rank residual rank for kronecker-res")
    ap.add_argument("--res-init-scale", type=float, default=0.1,
                    help="initial residual scale for kronecker-res")
    # Optimizer/schedule knobs for research pilots. Defaults reproduce the
    # locked Phase-4 recipe bit-for-bit (single AdamW group, OneCycle 5%).
    ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    ap.add_argument("--bank-lr-mult", type=float, default=1.0,
                    help="LR multiplier for Kronecker banks / low-rank factors")
    ap.add_argument("--bank-wd", type=float, default=None,
                    help="weight decay for bank factors (default: --weight-decay)")
    ap.add_argument("--warmup-frac", type=float, default=0.05,
                    help="OneCycle pct_start (warmup fraction)")
    ap.add_argument("--out-dir", type=str, default="results",
                    help="directory for the result JSON (default: results)")
    ap.add_argument("--tag", type=str, default="",
                    help="optional suffix for the results file, e.g. a regime name")
    ap.add_argument("--dry", action="store_true",
                    help="build the model, print param counts and exit (no data, no training)")
    return ap


def ffn_kwargs_from_args(args: argparse.Namespace) -> dict:
    """FFN-layer kwargs for the selected backend (shared with sweep_lm.py).

    Defaults reproduce the locked configs bit-for-bit:
      kronecker -> n_experts=8, rank=2, r_shared=1, top_k=2, jitter=0.1
      dense-moe -> n_experts=8, top_k=2, jitter=0.1
      dense     -> {}
    """
    if args.ffn == "kronecker":
        return dict(n_experts=args.n_experts, rank=args.rank,
                    r_shared=args.r_shared, top_k=args.top_k, jitter=args.jitter)
    if args.ffn == "kronecker3":
        return dict(n_experts=args.n_experts, rank=args.rank,
                    r_shared=args.r_shared, top_k=args.top_k, jitter=args.jitter)
    if args.ffn == "kronecker-hier":
        return dict(n_domains=args.n_domains, n_specialists=args.n_specialists,
                    r_base=args.r_base, top_k_domains=args.top_k_domains,
                    top_k_specialists=args.top_k_specialists, jitter=args.jitter)
    if args.ffn == "kronecker-cal":
        return dict(n_experts=args.n_experts, rank=args.rank,
                    r_shared=args.r_shared, top_k=args.top_k, jitter=args.jitter)
    if args.ffn == "kronecker-hybrid":
        return dict(n_experts=args.n_experts, rank=args.rank,
                    r_shared=args.r_shared, top_k=args.top_k,
                    dense_shared_ff=args.dense_shared_ff, jitter=args.jitter)
    if args.ffn == "kronecker-res":
        return dict(n_experts=args.n_experts, rank=args.rank,
                    r_shared=args.r_shared, top_k=args.top_k,
                    res_rank=args.res_rank,
                    res_init_scale=args.res_init_scale, jitter=args.jitter)
    if args.ffn in ("kronecker-monarch", "kronecker-scale"):
        return dict(n_experts=args.n_experts, rank=args.rank,
                    r_shared=args.r_shared, top_k=args.top_k, jitter=args.jitter)
    if args.ffn == "lowrank-moe":
        return dict(n_experts=args.n_experts, top_k=args.top_k,
                    rank=args.rank, r_shared=args.r_shared, jitter=args.jitter)
    if args.ffn == "dense-moe":
        return dict(n_experts=args.n_experts, top_k=args.top_k, jitter=args.jitter)
    if args.ffn == "dense":
        return {}
    raise ValueError(f"unknown ffn backend: {args.ffn}")


def _is_bank_param(name: str) -> bool:
    """Bank/factor params for V3 / low-rank/residual parameter-group pilots."""
    return (".A." in name or ".B." in name or ".C." in name
            or ".res_U." in name or ".res_V." in name
            or name.endswith((".U", ".V")))


def build_model(args: argparse.Namespace, vocab_size: int) -> MiniLM:
    return MiniLM(
        vocab_size=vocab_size, d_model=args.d_model, n_layers=args.layers,
        n_heads=args.heads, d_ff=args.d_ff, ffn=args.ffn,
        ffn_kwargs=ffn_kwargs_from_args(args), aux_alpha=AUX_ALPHA,
    )


def main() -> None:
    args = build_parser().parse_args()
    if args.steps < 1:
        raise SystemExit("--steps must be >= 1")
    if args.eval_every < 1:
        raise SystemExit("--eval-every must be >= 1")
    setup_cpu_threads()
    device = pick_device()
    torch.manual_seed(args.seed)

    if args.dry:
        model = build_model(args, vocab_size=args.vocab)
        total = model.num_params()
        ffn_params = sum(p.numel() for n, p in model.named_parameters()
                         if ".ffn." in n)
        print(f"ffn={args.ffn}: total {total/1e6:.3f}M params "
              f"(FFN {ffn_params/1e6:.3f}M) [dry]")
        return

    if args.data == "tinystories":
        words = load_tinystories()
    else:
        words = synth_corpus(60_000, seed=args.seed)
    vocab_map, vocab_list = build_vocab(words, args.vocab)
    data = encode(words, vocab_map, stride=args.seq, seq=args.seq)
    n_val = max(16, data.shape[0] // 10)
    train_set, val_set = data[n_val:], data[:n_val]
    # Fixed validation subset: same windows for every backend/seed, no RNG
    # consumption during eval, low-noise smooth curves.
    n_eval = min(VAL_EVAL_WINDOWS, val_set.shape[0])
    eval_gen = torch.Generator().manual_seed(VAL_SUBSET_SEED)
    eval_idx = torch.randperm(val_set.shape[0], generator=eval_gen)[:n_eval]
    val_eval = val_set[eval_idx].to(device)
    print(f"{args.data}: {len(vocab_list)} vocab, {train_set.shape[0]} train / "
          f"{val_set.shape[0]} val windows of {args.seq} "
          f"(eval on fixed {n_eval})")

    ffn_kwargs = ffn_kwargs_from_args(args)
    model = build_model(args, vocab_size=len(vocab_list)).to(device)
    total = model.num_params()
    ffn_params = sum(p.numel() for n, p in model.named_parameters()
                     if ".ffn." in n)
    print(f"ffn={args.ffn}: total {total/1e6:.3f}M params "
          f"(FFN {ffn_params/1e6:.3f}M) seed={args.seed} device={device}")

    if args.bank_lr_mult == 1.0 and args.bank_wd is None:
        # Locked Phase-4 path: single parameter group, bit-for-bit identical.
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                weight_decay=args.weight_decay)
        max_lrs = args.lr
    else:
        bank_wd = args.weight_decay if args.bank_wd is None else args.bank_wd
        bank_params, other_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            (bank_params if _is_bank_param(name) else other_params).append(p)
        groups, max_lrs = [], []
        if bank_params:
            groups.append({"params": bank_params,
                           "lr": args.lr * args.bank_lr_mult,
                           "weight_decay": bank_wd})
            max_lrs.append(args.lr * args.bank_lr_mult)
        if other_params:
            groups.append({"params": other_params, "lr": args.lr,
                           "weight_decay": args.weight_decay})
            max_lrs.append(args.lr)
        opt = torch.optim.AdamW(groups, lr=args.lr,
                                weight_decay=args.weight_decay)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=max_lrs, total_steps=args.steps,
        pct_start=args.warmup_frac)
    # Own generator for batch sampling: for a given seed every backend sees the
    # exact same batch sequence, independent of how much RNG its init consumed.
    train_gen = torch.Generator().manual_seed(args.seed)
    curve, t0 = [], time.perf_counter()
    for step in range(args.steps):
        model.train()
        idx = torch.randint(0, train_set.shape[0], (args.batch,), generator=train_gen)
        window = train_set[idx].to(device)
        inputs, targets = window[:, :-1], window[:, 1:]
        _, losses = model(inputs, targets)
        opt.zero_grad(set_to_none=True)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step(); sch.step()
        if step % args.eval_every == 0 or step == args.steps - 1:
            train_ce = float(losses["ce"].detach())
            model.eval()
            with torch.no_grad():
                _, vl = model(val_eval[:, :-1], val_eval[:, 1:])
                val_ce = float(vl["ce"])
                if not (math.isfinite(train_ce) and math.isfinite(val_ce)):
                    raise RuntimeError(
                        f"non-finite loss at step {step}: "
                        f"train_ce={train_ce} val_ce={val_ce}")
                telemetry = {
                    k: (int(v) if isinstance(v, int) else round(float(v), 6))
                    for k, v in model.telemetry().items()
                }
            model.train()
            curve.append({"step": step, "train_ce": train_ce,
                          "val_ce": val_ce, "val_ppl": math.exp(val_ce),
                          "telemetry": telemetry})
            print(f"  step {step:5d}  train {train_ce:.4f}  "
                  f"val {val_ce:.4f}  ppl {math.exp(val_ce):8.2f}", flush=True)

    res = {"protocol": PROTOCOL, "ffn": args.ffn, "data": args.data,
           "total_params": total, "ffn_params": ffn_params, "steps": args.steps,
           "secs": time.perf_counter() - t0, "curve": curve,
           "final_val_ce": curve[-1]["val_ce"],
           "final_val_ppl": curve[-1]["val_ppl"],
           "seed": args.seed, "device": str(device),
           "config": {"d_model": args.d_model, "d_ff": args.d_ff,
                      "layers": args.layers, "heads": args.heads,
                      "batch": args.batch, "seq": args.seq, "lr": args.lr,
                      "eval_every": args.eval_every,
                      "weight_decay": args.weight_decay, "grad_clip": GRAD_CLIP,
                      "bank_lr_mult": args.bank_lr_mult,
                      "bank_wd": args.bank_wd,
                      "warmup_frac": args.warmup_frac,
                      "aux_alpha": AUX_ALPHA, "vocab_cap": args.vocab,
                      "vocab_size": len(vocab_list),
                      "n_train_windows": int(train_set.shape[0]),
                      "n_val_windows": int(val_set.shape[0]),
                      "val_eval_windows": n_eval,
                      "val_subset_seed": VAL_SUBSET_SEED,
                      "eval_jitter": False,
                      "ffn_kwargs": ffn_kwargs}}
    os.makedirs(args.out_dir, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    path = os.path.join(args.out_dir, f"lm_{args.ffn}_{args.data}{suffix}.json")
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(res, f, indent=1, allow_nan=False)
    os.replace(tmp_path, path)  # atomic: an interrupted run never leaves half JSON
    print(f"final val ppl {res['final_val_ppl']:.2f} -> {path}")


if __name__ == "__main__":
    raise SystemExit(main())
