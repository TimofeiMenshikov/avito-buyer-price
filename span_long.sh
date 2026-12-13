#!/usr/bin/env bash
# Optional longer-context run on up to four local GPUs.
set -euo pipefail
umask 077
root=${1:-private/span_long}
mkdir -p "$root"
function train_span_variant() {
  local gpu="$1" name="$2" seed="$3"
  shift 3
  CUDA_VISIBLE_DEVICES=$gpu python -u span.py --freeze 0 --length 512 --tokens 2600 --lr 1.5e-5 --seed "$seed" --out "$root/$name" "$@" > "$root/$name.log" 2>&1
}
if [[ "${PARALLEL:-0}" == 1 ]]; then
  train_span_variant 1 fold0 52 --fold 0 & p1=$!
  train_span_variant 2 fold12 53 --held-folds 1 2 & p2=$!
  train_span_variant 3 fold34 54 --held-folds 3 4 & p3=$!
  train_span_variant 0 final 52 --final
  wait "$p1"; wait "$p2"; wait "$p3"
else
  train_span_variant 0 fold0 52 --fold 0
  train_span_variant 0 fold12 53 --held-folds 1 2
  train_span_variant 0 fold34 54 --held-folds 3 4
  train_span_variant 0 final 52 --final
fi
