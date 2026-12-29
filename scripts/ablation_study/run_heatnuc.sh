#!/bin/bash
# HN-1 · DETECTOR KIỂU HieraNuc (t127): train trên RIVA train (GPU ~1–1.5 giờ, 30 epoch, chọn checkpoint theo AP không phân lớp trên val) -> predict mọi split
# -> so với RT-DETR trên val (t113; val SẠCH vì detector không thấy val).
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_heatnuc.sh > logs/heatnuc.log 2>&1 &
# Bỏ qua bước train (đã có best.pt):    SKIP_TRAIN=1 nohup bash ... &
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; source "$REPO/configs/riva_env.sh"; S="$REPO/src"; W="$RIVA3_WORK"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${RIVA_CONDA_ENV:-riva}"; cd "$REPO"; source "$REPO/configs/riva_env.sh"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1; unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
set -e
if [ -z "$SKIP_TRAIN" ]; then
  echo "=== 1/3 train HN-1 $(date +%T)"
  python -u $S/ablation_study/t127_heatnuc.py train --name heatnuc_cnb --epochs 30 --eval_every 2 --bs 2 --accum 2 --grad_ckpt 2>&1 | grep -a --line-buffered -E "\[heatnuc\]|->|Error|Traceback|out of memory"
else
  echo "=== 1/3 SKIP_TRAIN -> dùng $W/heatnuc_runs/heatnuc_cnb/best.pt"
fi
[ -f $W/heatnuc_runs/heatnuc_cnb/best.pt ] || { echo "LỖI: không có best.pt -> dừng"; exit 1; }
echo "=== 2/3 predict (best: mọi split; last: val) $(date +%T)"
python -u $S/ablation_study/t127_heatnuc.py predict --name heatnuc_cnb --ckpt best --splits train val test final 2>&1 | grep -a --line-buffered -E "\[heatnuc\]|điểm|Error|Traceback"
python -u $S/ablation_study/t127_heatnuc.py predict --name heatnuc_cnb --ckpt last --splits val --out heatnuc_cnb_last_val 2>&1 | grep -a --line-buffered -E "điểm|Error|Traceback"
set +e
echo "=== 3/3 so với RT-DETR (val sạch) và Co-DETR (val bị thổi phồng) $(date +%T)"
python -u $S/ablation_study/t113_det_compare.py --raws rtdetr_x_nbs16 heatnuc_cnb heatnuc_cnb_last_val codetr_val 2>&1 | grep -a -v -i -E "warn|pytree"
echo "=== DONE HN-1 $(date +%T)"
