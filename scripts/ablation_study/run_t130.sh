#!/bin/bash
# T130 · SAM ViT-H tự khoanh toàn ảnh (không prompt) làm detector trên 131 ảnh val (GPU ~30–60 phút, GPU dùng chung) -> chấm như T129.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t130.sh > logs/t130_sam_amg.log 2>&1 &
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; source "$REPO/configs/riva_env.sh"; S="$REPO/src"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${RIVA_CONDA_ENV:-riva}"; cd "$REPO"; source "$REPO/configs/riva_env.sh"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1; unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
set -e
echo "=== 1/3 SAM ViT-H tự khoanh 131 ảnh val $(date +%T)"
python -u $S/ablation_study/t130_sam_amg.py --splits val --pps 64 --ppb ${PPB:-128} 2>&1 | grep -a --line-buffered -E "\[t130\]|->|Error|Traceback|out of memory"
set +e
echo "=== 2/3 chấm: SAM mask CỠ NHÂN (40–8000 px²) $(date +%T)"
python -u $S/ablation_study/t129_cellpose_union.py --cand sam_amg_nuc 2>&1 | grep -a -v -i warn
echo "=== 3/3 chấm: SAM MỌI mask $(date +%T)"
python -u $S/ablation_study/t129_cellpose_union.py --cand sam_amg 2>&1 | grep -a -E "t129\]|TỔNG QUAN|bo_diem|RT-DETR|một mình|HỢP"
echo "=== DONE T130 $(date +%T)"
