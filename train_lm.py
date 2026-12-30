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
  dense-moe        dense-expert MoE baseline (Mixtral-style)
  dense            dense SwiGLU FFN reference

Example (CPU overnight sweep, one backend at a time):
    python train_lm.py --ffn kronecker  --data tinystories --steps 4000
    python train_lm.py --ffn dense-moe  --data tinystories --steps 4000
    python train_lm.py --ffn dense      --data tinystories --steps 4000

Writes results/lm_<ffn>_<data>[_<tag>].json (loss curve + final metrics).
The two-regime matched sweep lives in sweep_lm.py.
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

FFN_CHOICES = ["kronecker", "kronecker3", "kronecker-hier", "dense-moe", "dense"]


def synth_corpus(n_tokens: int, seed: int = 0) -> list[str]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n_tokens):
        out.append(SYN_SENTENCES[int(torch.randint(0, len(SYN_SENTENCES), (1,), generator=g))])
    return out


def load_tinystories(path: str = "data/tinystories_head.txt") -> list[str]:
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        print(f"downloading first {TS_BYTES // (1024 * 1024)} MB of TinyStories...")
        req = urllib.request.Request(TS_URL, headers={"Range": f"bytes=0-{TS_BYTES}"})
        with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as f:
            f.write(r.read())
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
    # defaults reproduce the original 2-factor / dense-MoE configs exactly.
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
    ap.add_argument("--tag", type=str, default="",
                    help="optional suffix for the results file, e.g. a regime name")
    ap.add_argument("--dry", action="store_true",
                    help="build the model, print param counts and exit (no data, no training)")
    return ap


def ffn_kwargs_from_args(args: argparse.Namespace) -> dict:
    """FFN-layer kwargs for the selected backend (shared with sweep_lm.py).

    Defaults reproduce the original configs bit-for-bit:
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
    if args.ffn == "dense-moe":
        return dict(n_experts=args.n_experts, top_k=args.top_k, jitter=args.jitter)
    if args.ffn == "dense":
        return {}
    raise ValueError(f"unknown ffn backend: {args.ffn}")


def build_model(args: argparse.Namespace, vocab_size: int) -> MiniLM:
    return MiniLM(
        vocab_size=vocab_size, d_model=args.d_model, n_layers=args.layers,
        n_heads=args.heads, d_ff=args.d_ff, ffn=args.ffn,
        ffn_kwargs=ffn_kwargs_from_args(args), aux_alpha=0.01,
    )


def main() -> None:
    args = build_parser().parse_args()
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
    print(f"{args.data}: {len(vocab_list)} vocab, {train_set.shape[0]} train / "
          f"{val_set.shape[0]} val windows of {args.seq}")

    ffn_kwargs = ffn_kwargs_from_args(args)
    model = build_model(args, vocab_size=len(vocab_list)).to(device)
    total = model.num_params()
    ffn_params = sum(p.numel() for n, p in model.named_parameters()
                     if ".ffn." in n)
    print(f"ffn={args.ffn}: total {total/1e6:.3f}M params (FFN {ffn_params/1e6:.3f}M)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    curve, t0 = [], time.perf_counter()
    for step in range(args.steps):
        idx = torch.randint(0, train_set.shape[0], (args.batch,))
        window = train_set[idx].to(device)
        inputs, targets = window[:, :-1], window[:, 1:]
        _, losses = model(inputs, targets)
        opt.zero_grad(set_to_none=True)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()
        if step % args.eval_every == 0 or step == args.steps - 1:
            with torch.no_grad():
                vi = torch.randint(0, val_set.shape[0], (32,))
                vw = val_set[vi].to(device)
                _, vl = model(vw[:, :-1], vw[:, 1:])
                val_ce = float(vl["ce"])
            curve.append({"step": step, "train_ce": float(losses["ce"]),
                          "val_ce": val_ce, "val_ppl": math.exp(val_ce)})
            print(f"  step {step:5d}  train {float(losses['ce']):.4f}  "
                  f"val {val_ce:.4f}  ppl {math.exp(val_ce):8.2f}")

    res = {"ffn": args.ffn, "data": args.data, "total_params": total,
           "ffn_params": ffn_params, "steps": args.steps,
           "secs": time.perf_counter() - t0, "curve": curve,
           "final_val_ppl": curve[-1]["val_ppl"],
           "seed": args.seed, "device": str(device),
           "config": {"d_model": args.d_model, "d_ff": args.d_ff,
                      "layers": args.layers, "heads": args.heads,
                      "batch": args.batch, "seq": args.seq, "lr": args.lr,
                      "vocab_size": len(vocab_list),
                      "ffn_kwargs": ffn_kwargs}}
    os.makedirs("results", exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    path = f"results/lm_{args.ffn}_{args.data}{suffix}.json"
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print(f"final val ppl {res['final_val_ppl']:.2f} -> {path}")


if __name__ == "__main__":
    raise SystemExit(main())
