#!/usr/bin/env bash
# End-to-end CPU replay after neural training. See README.md.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export DATA=${DATA:-"$PWD/data"} PRIVATE=${PRIVATE:-"$PWD/private"}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export INTENT10="$PRIVATE/round10/intentdata" SLOT10="$PRIVATE/round10/slots" CODE8="$PWD"
if [[ $(uname -s) == Darwin ]]; then
  omp=$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("sklearn").origin).parent/".dylibs")')
  if [[ -f "$omp/libomp.dylib" ]]; then export DYLD_LIBRARY_PATH="$omp:${DYLD_LIBRARY_PATH:-}"; fi
fi
answer=${ANSWER:-answer.csv}
out="$PRIVATE/vertical"
ANSWER="$PRIVATE/round10/previous.csv" bash reproduce_answer.sh
python round10/vertical11.py --out "$out" --eval
if [[ -e "$answer" ]]; then
  cmp "$out/answer.csv" "$answer" || { echo "Choose a new ANSWER path to preserve the existing file." >&2; exit 1; }
else
  cp "$out/answer.csv" "$answer"
fi
python verify.py --test "$DATA/test.csv" "$answer"
