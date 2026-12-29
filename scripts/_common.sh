#!/bin/bash
# Dùng chung cho mọi stage: đường dẫn repo, nạp riva_env.sh, kích hoạt conda env chính. Không chạy trực tiếp.
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$SCRIPTS/.." && pwd)"; SRC="$REPO/src"; S="$SRC"
[ -f "$REPO/configs/riva_env.sh" ] || { echo "LỖI: thiếu $REPO/configs/riva_env.sh (cp configs/riva_env.example.sh configs/riva_env.sh rồi sửa đường dẫn)"; exit 1; }
source "$REPO/configs/riva_env.sh"
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "${RIVA_CONDA_ENV:-riva}"
export PYTHONPATH="$SRC:$SRC/stages:$SRC/codetr:$SRC/ablation_study${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
W="$RIVA3_WORK"; mkdir -p "$W" "$RIVA3_OUT" "$REPO/logs"; cd "$REPO"
step() { echo; echo "=== $* $(date +%T)"; }
