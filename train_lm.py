#!/usr/bin/env python3
"""Mini-LM comparison: Kronecker-MoE vs dense-expert MoE vs dense FFN,
same trunk, same data, same optimizer. This is the first REAL science:
loss-per-parameter and loss-per-active-parameter curves at toy scale.

Corpora:
  --data synthetic   deterministic template stories (default; runs anywhere)
  --data tinystories first ~16 MB of TinyStories-train.txt from the HuggingFace
                     hub (needs network), word-level vocab built from it

Example (CPU overnight sweep, one backend at a time):
    python train_lm.py --ffn kronecker  --data tinystories --steps 4000
    python train_lm.py --ffn dense-moe  --data tinystories --steps 4000
    python train_lm.py --ffn dense      --data tinystories --steps 4000

Writes results/lm_<ffn>.json (loss curve + final metrics).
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ffn", choices=["kronecker", "dense-moe", "dense"], default="kronecker")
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
    args = ap.parse_args()
    setup_cpu_threads()
    device = pick_device()
    torch.manual_seed(args.seed)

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

    ffn_kwargs = dict(n_experts=8, rank=2, r_shared=1, top_k=2, jitter=0.1) \
        if args.ffn == "kronecker" else \
        dict(n_experts=8, top_k=2, jitter=0.1) if args.ffn == "dense-moe" else {}
    model = MiniLM(
        vocab_size=len(vocab_list), d_model=args.d_model, n_layers=args.layers,
        n_heads=args.heads, d_ff=args.d_ff, ffn=args.ffn, ffn_kwargs=ffn_kwargs,
        aux_alpha=0.01,
    ).to(device)
    total = model.num_params()
    ffn_params = sum(p.numel() for n, p in model.named_parameters() if ".ffn." in n)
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
           "final_val_ppl": curve[-1]["val_ppl"]}
    os.makedirs("results", exist_ok=True)
    path = f"results/lm_{args.ffn}_{args.data}.json"
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print(f"final val ppl {res['final_val_ppl']:.2f} -> {path}")


if __name__ == "__main__":
    raise SystemExit(main())
