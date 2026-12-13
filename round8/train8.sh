#!/usr/bin/env bash
# Same dialog trainer, with the expanded price lexicon in a separate package.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
project="$PWD"
d=${DATA:-"$PWD/data"}
w=${PRIVATE:-"$PWD/private"}
mkdir -p "$w/round8/training/price_extractor"
work=$(cd "$w/round8" && pwd)
data=$(cd "$d" && pwd)
cp price_extractor/__init__.py price_extractor/dialog_llm.py price_extractor/features.py "$work/training/price_extractor/"
cp round6/expanded.py "$work/training/price_extractor/candidates.py"
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO TOKENIZERS_PARALLELISM=false TF_DEVICES=${TF_DEVICES:-cuda:0}
export DL_MODEL="$project/models/Qwen3.5-9B-Base" DL_LORA=16 DL_LR=1e-4 DL_EPOCHS=2 DL_TOKENS=4096
cd "$work/training"
for mode in eval final; do
  target="$work/qwen_${mode}_s0.npz"
  if [[ -s "$target" ]]; then echo "Cache already exists: $target" >&2; exit 1; fi
  python -m price_extractor.dialog_llm "$mode" --data "$data" --folds 4
  cp "artifacts/tf_${mode}_4_dlg_Qwen3.5-9B-Base.npz" "$target"
done
