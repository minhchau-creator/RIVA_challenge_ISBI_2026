#!/bin/bash
# T131 · TÁCH LỚP INFL (và NILM) THÀNH CÁC LỚP CON TỰ ĐỘNG trong head cây v6 (k-means trên PCA z của tế bào train, làm lại trong TỪNG fold),
# dự đoán xong cộng xác suất lớp con về lớp gốc. Nền RT-DETR (val SẠCH). CPU ~20–40 phút.
# Cổng: CV tăng so với v6 (flat_allR, CV +.0128, 4/5) ở >= 4/5 fold VÀ t51 val > v6 .2203.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t131_split.sh > logs/t131_split.log 2>&1 &
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; source "$REPO/configs/riva_env.sh"; S="$REPO/src"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${RIVA_CONDA_ENV:-riva}"; cd "$REPO"; source "$REPO/configs/riva_env.sh"
T90="python -u $S/ablation_study/t90_group_tree.py --cfg flat_allR --write"
echo "=== mốc v6 (t51, hậu xử lý v6) $(date +%T)"
python -u $S/t51_submit.py --preds MS_bg_t90_flat_allR_cw0 --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out t51_t131_v6 2>&1 | grep -a -E "mAP [0-9]"
for v in "sI2:--split_k 2 --split_cls INFL" "sI3:--split_k 3 --split_cls INFL" "sI4:--split_k 4 --split_cls INFL" "sNI3:--split_k 3 --split_cls NILM INFL"; do
  TAG=${v%%:*}; ARGS=${v#*:}
  echo "=== t90 $TAG ($ARGS) $(date +%T)"
  $T90 $ARGS --suffix _cw0_$TAG 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a --line-buffered -E "tách|^==|^v5:|Error|Traceback"
  echo "=== t51 $TAG (hậu xử lý v6) $(date +%T)"
  python -u $S/t51_submit.py --preds MS_bg_t90_flat_allR_cw0_$TAG --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out t51_t131_$TAG 2>&1 | grep -a -E "mAP [0-9]"
done
echo "=== AP từng lớp: v6 vs các bản tách $(date +%T)"
python -u $S/ablation_study/t92_class_ap.py t51_t131_v6 t51_t131_sI2 t51_t131_sI3 t51_t131_sI4 t51_t131_sNI3 2>&1 | grep -v -i -E "warn|pytree"
echo "=== DONE T131 $(date +%T)"
