#!/usr/bin/env bash
# Run from the repository root after encoder and span training.
set -euo pipefail
umask 077
if [[ $(uname -s) == Darwin ]]; then
  # The scikit-learn wheel on Apple Silicon bundles the same OpenMP runtime.
  omp=$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("sklearn").origin).parent/".dylibs")')
  if [[ -f "$omp/libomp.dylib" ]]; then export DYLD_LIBRARY_PATH="$omp:${DYLD_LIBRARY_PATH:-}"; fi
fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=1
data=${DATA:-data}
work=${PRIVATE:-private}
cache=${CACHE:-"$work/encoders/artifacts"}
mode=${1:-eval}
span=${2:-span}
case "$span" in
  span) suffix="";;
  span_long) suffix="_long";;
  *) echo 'Expected span or span_long' >&2; exit 1;;
esac
case "$mode" in
  eval) end="";;
  final) end="_final";;
  *) echo 'Expected eval or final' >&2; exit 1;;
esac
if [[ "$span" == span ]]; then
  python split.py --data "$data" --out "$work"
  python bench.py "$mode" --data "$data" --cache "$cache" --out "$work/bench$end"
  python rival.py "$mode" --private "$work" --data "$data"
fi
python fusion.py "$mode" --data "$data" --cache "$cache" --bench "$work/bench$end" \
  --span "$work/$span" --out "$work/fusion$suffix$end" --lock "$work/fusion$suffix/selection.json"
python hybrid.py "$mode" --data "$data" --private "$work" --span-dir "$span" --suffix "$suffix"
if [[ "$mode" == final ]]; then
  python verify.py --test "$data/test.csv" "$work/hybrid${suffix}_final/answer.csv"
fi
