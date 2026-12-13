#!/usr/bin/env bash
# Run from the repository root in the GPU environment.
set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO TOKENIZERS_PARALLELISM=false
export DL_MODEL="$PWD/models/Qwen3.5-9B-Base" DL_LORA=16 DL_LR=1e-4 DL_EPOCHS=2 DL_TOKENS=4096
export TF_DEVICES=${TF_DEVICES:-cuda:0}
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
data="$PWD/data"
mkdir -p private/round4/llm
cd private/round4/llm
for mode in eval final; do
  python -m price_extractor.dialog_llm "$mode" --data "$data" --folds 4
  cp "artifacts/tf_${mode}_4_dlg_Qwen3.5-9B-Base.npz" .
done
