#!/usr/bin/env bash
# Build the final answer from the original CSVs and neural predictions.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export DATA=${DATA:-"$PWD/data"} PRIVATE=${PRIVATE:-"$PWD/private"}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
if [[ $(uname -s) == Darwin ]]; then
  omp=$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("sklearn").origin).parent/".dylibs")')
  if [[ -f "$omp/libomp.dylib" ]]; then export DYLD_LIBRARY_PATH="$omp:${DYLD_LIBRARY_PATH:-}"; fi
fi
answer=${ANSWER:-answer.csv}
cache="$PRIVATE/encoders/artifacts"
out="$PRIVATE/precision"

PYTHONPATH=src python -m unittest discover -s tests -q
python src/split.py --data "$DATA" --out "$PRIVATE"
for mode in eval final; do
  end=""
  if [[ "$mode" == final ]]; then end="_final"; fi
  python src/bench.py "$mode" --data "$DATA" --cache "$cache" --out "$PRIVATE/bench$end"
  python src/rival.py "$mode" --private "$PRIVATE" --data "$DATA"
  for suffix in "" _long; do
    python src/fusion.py "$mode" --data "$DATA" --cache "$cache" --bench "$PRIVATE/bench$end" \
      --span "$PRIVATE/span$suffix" --out "$PRIVATE/fusion$suffix$end" --lock "$PRIVATE/fusion$suffix/selection.json"
    python src/hybrid.py "$mode" --data "$DATA" --private "$PRIVATE" --span-dir "span$suffix" --suffix "$suffix"
  done
  python src/span_coverage.py "$mode" --data "$DATA" --private "$PRIVATE"
done

python src/prepare.py --data "$DATA" --work "$PRIVATE"
for model in boundary price_words; do
  python "src/$model.py" --work "$PRIVATE/candidates"
  python "src/$model.py" --work "$PRIVATE/candidates" --final
done
python src/forms.py --work "$PRIVATE/candidates"
python src/dialog.py --data "$DATA" --work "$PRIVATE"
python src/expand.py --work "$PRIVATE" --data "$DATA"
python src/rankers.py final
python src/rankers.py eval
OMP_NUM_THREADS=1 python src/precision.py --out "$out" --eval
if [[ -e "$answer" ]]; then
  cmp "$out/answer.csv" "$answer" || { echo "Choose a new ANSWER path to preserve the existing file." >&2; exit 1; }
else
  cp "$out/answer.csv" "$answer"
fi
python src/verify.py --test "$DATA/test.csv" "$answer"
