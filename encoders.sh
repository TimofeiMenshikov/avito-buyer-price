#!/usr/bin/env bash
# Run in a new private work directory. All paths below are local.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
data=${DATA:-"$here/data"}
models=${MODELS:-"$here/models"}
work=${WORK:-"$here/private/encoders"}
mkdir -p "$work"
data=$(cd "$data" && pwd)
models=$(cd "$models" && pwd)
work=$(cd "$work" && pwd)
cd "$work"
mkdir -p artifacts
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO
export TF_DEVICES=${TF_DEVICES:-cuda:0}
for m in ruRoberta-large Qwen3-8B-Base; do
  test -s "$models/$m/config.json" || { echo "Missing $models/$m/config.json" >&2; exit 1; }
done
for mode in eval final; do
  TF_MODEL="$models/ruRoberta-large" TF_MAX_LEN=192 TF_LORA=0 TF_LR=1.5e-5 TF_EPOCHS=2 TF_BS=32 TF_PRED_BS=128 \
    python -u "$here/run.py" "$mode" --tf --data "$data" --out "$work/roberta.csv" > "roberta_$mode.log" 2>&1
  TF_MODEL="$models/Qwen3-8B-Base" TF_MAX_LEN=256 TF_LORA=16 TF_LR=1e-4 TF_EPOCHS=1 TF_BS=16 TF_PRED_BS=64 \
    python -u "$here/run.py" "$mode" --tf --tf-extra ruRoberta-large --data "$data" --out "$work/answer.csv" > "both_$mode.log" 2>&1
done
python "$here/verify.py" --test "$data/test.csv" "$work/answer.csv"
