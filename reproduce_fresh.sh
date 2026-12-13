#!/usr/bin/env bash
# Run after the neural training commands in README.md.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export DATA=${DATA:-"$PWD/data"} PRIVATE=${PRIVATE:-"$PWD/private"}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CODE8="$PWD"
if [[ $(uname -s) == Darwin ]]; then
  omp=$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("sklearn").origin).parent/".dylibs")')
  if [[ -f "$omp/libomp.dylib" ]]; then export DYLD_LIBRARY_PATH="$omp:${DYLD_LIBRARY_PATH:-}"; fi
fi
answer=${ANSWER:-answer.csv}
for mode in eval final; do
  for f in "$PRIVATE/round6/new/tf_${mode}_4_ruRoberta-large.npz" "$PRIVATE/round8/qwen_${mode}_s0.npz"; do
    if [[ ! -s "$f" ]]; then echo "Missing file: $f" >&2; exit 1; fi
  done
done
mkdir -p "$PRIVATE/round10"
ANSWER="$PRIVATE/round10/m39.csv" bash reproduce.sh
python round8/finish8.py --out "$PRIVATE/round10/ready" --final
src="$PRIVATE/round10/ready/fresh/answer.csv"
python verify.py --test "$DATA/test.csv" "$src"
if [[ -e "$answer" ]]; then
  cmp "$src" "$answer" || { echo "Choose a new ANSWER path to preserve the existing file." >&2; exit 1; }
else
  cp "$src" "$answer"
fi
