#!/bin/bash
# Dùng chung cho mọi stage: đường dẫn repo, nạp riva_env.sh, kích hoạt conda env chính. Không chạy trực tiếp.
BEST="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; S="$(cd "$BEST/.." && pwd)"; REPO="$(cd "$S/../.." && pwd)"
[ -f "$BEST/riva_env.sh" ] || { echo "LỖI: thiếu $BEST/riva_env.sh (cp riva_env.example.sh riva_env.sh rồi sửa đường dẫn)"; exit 1; }
source "$BEST/riva_env.sh"
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "${RIVA_CONDA_ENV:-riva}"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
W="$RIVA3_WORK"; mkdir -p "$W" "$RIVA3_OUT" "$REPO/logs"; cd "$REPO"
step() { echo; echo "=== $* $(date +%T)"; }
