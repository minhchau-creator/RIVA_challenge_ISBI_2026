#!/bin/bash
# HN-2 · PWOOD (bán giám sát thầy EMA – trò, nhãn giả) trên detector HN-1 (t127 semi), viết lại trong môi trường hiện có (chạy được RTX 5090).
# Cần HN-1 xong (heatnuc_runs/heatnuc_cnb/best.pt). GPU ~2–3 giờ (6000 bước). Kết quả: raw_heatnuc_pw.csv + t113 so với HN-1 / RT-DETR trên val SẠCH.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_heatnuc_semi.sh > logs/heatnuc_semi.log 2>&1 &
# Biến thể: UNL="train" (nhãn giả trên chính ảnh train), PL_THR=0.5, NAME=heatnuc_pw_tr
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; source "$REPO/configs/riva_env.sh"; S="$REPO/src"; W="$RIVA3_WORK"
NAME=${NAME:-heatnuc_pw}; UNL=${UNL:-"test final"}; PL_THR=${PL_THR:-0.4}; INIT=${INIT:-heatnuc_cnb}; BB=${BB:-convnext_base.fb_in22k_ft_in1k}   # INIT = run HN khởi động thầy/trò, BB = backbone của run đó
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${RIVA_CONDA_ENV:-riva}"; cd "$REPO"; source "$REPO/configs/riva_env.sh"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1; unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
[ -f $W/heatnuc_runs/$INIT/best.pt ] || { echo "LỖI: chưa có $INIT/best.pt"; exit 1; }
set -e
echo "=== 1/3 semi ($NAME: ảnh không nhãn = $UNL, ngưỡng $PL_THR) $(date +%T)"
python -u $S/ablation_study/t127_heatnuc.py semi --name $NAME --backbone $BB --init $INIT/best --unl $UNL --pl_thr $PL_THR --iters 6000 --eval_every 250 --bs 2 --bs_u 1 --accum 2 --grad_ckpt 2>&1 | grep -a --line-buffered -E "\[heatnuc\]|->|Error|Traceback|out of memory"
echo "=== 2/3 predict (best: mọi split; last: val) $(date +%T)"
python -u $S/ablation_study/t127_heatnuc.py predict --name $NAME --backbone $BB --ckpt best --splits train val test final 2>&1 | grep -a --line-buffered -E "điểm|Error|Traceback"
python -u $S/ablation_study/t127_heatnuc.py predict --name $NAME --backbone $BB --ckpt last --splits val --out ${NAME}_last_val 2>&1 | grep -a --line-buffered -E "điểm|Error|Traceback"
set +e
echo "=== 3/3 t113: PWOOD vs HN-1 vs RT-DETR (val sạch) $(date +%T)"
python -u $S/ablation_study/t113_det_compare.py --raws rtdetr_x_nbs16 $INIT $NAME ${NAME}_last_val 2>&1 | grep -a -v -i -E "warn|pytree"
echo "=== DONE HN-2 $(date +%T)"
