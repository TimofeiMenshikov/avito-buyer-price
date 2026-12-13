#!/usr/bin/env bash
# Run after the neural scoring stage. All work products remain local.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [[ $(uname -s) == Darwin ]]; then
  omp=$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("sklearn").origin).parent/".dylibs")')
  if [[ -f "$omp/libomp.dylib" ]]; then export DYLD_LIBRARY_PATH="$omp:${DYLD_LIBRARY_PATH:-}"; fi
fi
export DATA=${DATA:-data} PRIVATE=${PRIVATE:-private} OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CACHE=${CACHE:-"$PRIVATE/encoders/artifacts"}
python -m unittest -q test_pipeline
python round2/test_forms.py -q
for mode in eval final; do
  bash pipeline.sh "$mode"
  bash pipeline.sh "$mode" span_long
  python span_coverage.py "$mode" --data "$DATA" --private "$PRIVATE"
done
out="$PRIVATE/round2"
python round2/prepare.py --data "$DATA" --work "$PRIVATE"
for model in h04 h07; do
  python "round2/$model.py" --work "$out"
  python "round2/$model.py" --work "$out" --final
done
python round2/forms.py --work "$out"
python round2/evaluate.py --work "$out" --data "$DATA" --out "$out/main" h04 h07 forms
python verify.py --test "$DATA/test.csv" "$out/forms/test.csv"
python round4/dialog.py --data "$DATA" --work "$PRIVATE"
python round4/m39.py --work "$PRIVATE" --stage val
python round4/finalize.py --method m39 --data "$DATA" --work "$PRIVATE" --file "${ANSWER:-answer.csv}"
