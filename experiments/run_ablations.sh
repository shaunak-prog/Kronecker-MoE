#!/usr/bin/env bash
# Ablation grid on the toy gates -> results/ablations.md
# Each line: config -> overfit CE + fact accuracy. ~2-4 min per line on CPU.
set -euo pipefail
mkdir -p results
OUT=results/ablations.md
PY=${PYTHON:-python}
echo "# Kronecker-MoE ablations (toy64 config, CPU)" > "$OUT"
echo "" >> "$OUT"
echo "| variant | overfit CE | fact acc |" >> "$OUT"
echo "|---|---|---|" >> "$OUT"

run() {
  local label="$1"; shift
  ov=$($PY train_toy.py --task overfit --quiet "$@" 2>/dev/null | grep "final CE" | sed 's/.*CE \([0-9.]*\).*/\1/' || echo "fail")
  fa=$($PY train_toy.py --task facts   --quiet "$@" 2>/dev/null | grep "fact accuracy" | awk '{print $3}' || echo "fail")
  echo "| $label | $ov | $fa |" >> "$OUT"
  echo "[$label] CE=$ov acc=$fa"
}

run "baseline (asym, r=2, aux .01, k=2)"
run "symmetric init"            --init symmetric
run "kaiming init"              --init kaiming
run "rank r=1"                  --rank 1
run "rank r=4"                  --rank 4
run "no shared ranks"           --shared-ranks 0
run "top-k=1"                   --top-k 1
run "no aux loss"               --aux-alpha 0
exit 0
