#!/usr/bin/env bash
# Run from a fresh checkout with data/ and models/ populated.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export TF_DEVICES=${TF_DEVICES:-cuda:0}
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
for f in data/{train,val,test}.csv models/{ruRoberta-large,Qwen3-8B-Base,Qwen3.5-9B-Base}/config.json; do
  [[ -s "$f" ]] || { echo "Missing file: $f" >&2; exit 1; }
done
mkdir -p private/dialog/llm private/dialog_extended
for mode in eval final; do
  TF_MODEL="$PWD/models/ruRoberta-large" TF_MAX_LEN=192 TF_LORA=0 TF_LR=1.5e-5 TF_EPOCHS=2 TF_BS=32 TF_PRED_BS=128 \
    python -u src/train_encoders.py "$mode"
  TF_MODEL="$PWD/models/Qwen3-8B-Base" TF_MAX_LEN=256 TF_LORA=16 TF_LR=1e-4 TF_EPOCHS=1 TF_BS=16 TF_PRED_BS=64 \
    python -u src/train_encoders.py "$mode"
done

# Locate the span in both context windows.
train_span() {
  local name="$1" seed="$2"
  shift 2
  python -u src/span.py --out "private/span/$name" --seed "$seed" "$@"
  python -u src/span.py --out "private/span_long/$name" --seed "$((seed + 10))" \
    --freeze 0 --length 512 --tokens 2600 --lr 1.5e-5 "$@"
}
train_span fold0 42 --fold 0
train_span fold12 43 --held-folds 1 2
train_span fold34 44 --held-folds 3 4
train_span final 42 --final

# Compare the candidates in context, with and without the extra spellings.
export DL_MODEL="$PWD/models/Qwen3.5-9B-Base" DL_LORA=16 DL_LR=1e-4 DL_EPOCHS=2 DL_TOKENS=4096
data="$PWD/data"
for mode in eval final; do
  TF_MODEL="$PWD/models/ruRoberta-large" TF_MAX_LEN=192 TF_LORA=0 TF_LR=1.5e-5 TF_EPOCHS=2 TF_BS=32 TF_PRED_BS=128 \
    python -u src/train_encoders.py "$mode" --expanded
  (
    cd private/dialog/llm
    EXPANDED_CANDIDATES=0 python -m price_extractor.dialog_llm "$mode" --data "$data" --folds 4
    cp "artifacts/tf_${mode}_4_dlg_Qwen3.5-9B-Base.npz" .
  )
  (
    cd private/dialog_extended
    EXPANDED_CANDIDATES=1 python -m price_extractor.dialog_llm "$mode" --data "$data" --folds 4
    cp "artifacts/tf_${mode}_4_dlg_Qwen3.5-9B-Base.npz" "qwen_${mode}_s0.npz"
  )
done

jobs=(d1 d2 d3 d4 f0 f1 f2 f3 f4)
python -u src/slots_gpu.py --out private/service/slots "${jobs[@]}"
python -u src/intent_gpu.py --out private/service/intentdata "${jobs[@]}"
