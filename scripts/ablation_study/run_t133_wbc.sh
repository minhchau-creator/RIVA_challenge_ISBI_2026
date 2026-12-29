#!/bin/bash
# T133 · phân cụm nhân NỀN (không phải tế bào GT) bằng UNI2-h trên ảnh RIVA train + val -> gallery để đặt tên cụm + AUC ngữ cảnh INFL. GPU ~20–40 phút.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t133_wbc.sh > logs/t133_wbc.log 2>&1 &
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; source "$REPO/configs/riva_env.sh"; S="$REPO/src"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${RIVA_CONDA_ENV:-riva}"; cd "$REPO"; source "$REPO/configs/riva_env.sh"
python -u $S/ablation_study/t133_wbc_clusters.py --k 20 --crop 64 2>&1 | grep -a --line-buffered -v -i -E "warn|it/s"
echo "=== DONE $(date +%T)"
