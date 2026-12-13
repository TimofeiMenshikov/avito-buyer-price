#!/usr/bin/env bash
# Run after reproduce_fresh.sh and the two additional neural scorers.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export DATA=${DATA:-"$PWD/data"} PRIVATE=${PRIVATE:-"$PWD/private"}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CODE8="$PWD" CODE9="$PWD"
export INTENT10=${INTENT10:-"$PRIVATE/round10/intentdata"} SLOT10=${SLOT10:-"$PRIVATE/round10/slots"}
if [[ $(uname -s) == Darwin ]]; then
  omp=$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("sklearn").origin).parent/".dylibs")')
  if [[ -f "$omp/libomp.dylib" ]]; then export DYLD_LIBRARY_PATH="$omp:${DYLD_LIBRARY_PATH:-}"; fi
fi
model=${1:-recover_agree}
case "$model" in
  recover_agree) ;;
  *) echo "Choose recover_agree" >&2; exit 1 ;;
esac
out="$PRIVATE/round10/ready/$model"
python round6/expand.py --work "$PRIVATE" --data "$DATA"
python round10/make10.py --method "$model" --out "$out"
python verify.py --test "$DATA/test.csv" "$out/answer.csv"
echo "$out/answer.csv"
