#!/bin/bash
# v7 ý tưởng #1: độ đậm nhân tương đối (D) + probe 'UNI2-h đã thấy độ đậm chưa'. Chỉ CPU, ~15 phút.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t90_dark.sh > logs/t90dark.log 2>&1 &
S=src
T51="python -u $S/t51_submit.py --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"

echo "=== bước 1/3: t90 flat_allR (mốc) + flat_allRD, tính độ đậm nhân + probe $(date +%T)"
python -u $S/ablation_study/t90_group_tree.py --cfg flat_allR flat_allRD --probe --suffix _cw0 --write 2>&1 | tr '\r' '\n' | grep -a --line-buffered -E "^==|^v5:|probe|độ đậm|Error|LỖI"

echo "=== bước 2/3: t51 τ=1 $(date +%T)"
for c in flat_allR flat_allRD; do
  r=$($T51 --preds MS_bg_t90_${c}_cw0 --out t51_t90_${c}_cw0_tau1 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "$c tau 1: $r"
done

echo "=== bước 3/3: AP từng lớp $(date +%T)"
python -u $S/ablation_study/t92_class_ap.py t51_v5_tau1 t51_t90_flat_allR_cw0_tau1 t51_t90_flat_allRD_cw0_tau1 2>&1 | grep -v -i warn
echo "=== DONE $(date +%T)"
