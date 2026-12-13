#!/usr/bin/env bash
# From the repository root with venv active. Single V100, three disjoint out-of-fold predictions.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
root=${1:-private/span}
mkdir -p "$root"
for f in 0 12 34; do
  dir="$root/fold$f"
  if [[ -s "$dir/val_2.csv" && -s "$dir/control_2.csv" ]]; then continue; fi
  case "$f" in
    0)  args=(--fold 0);;
    12) args=(--held-folds 1 2 --seed 43);;
    34) args=(--held-folds 3 4 --seed 44);;
  esac
  python -u span.py --out "$dir" "${args[@]}" > "$root/span$f.log" 2>&1
done
