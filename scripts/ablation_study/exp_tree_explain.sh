#!/bin/bash
# (1) Mức quan trọng hoán vị theo nhóm (v5 / z / A / B / R) của head v6 cho ASCUS / ASCH (+ lưu OOF v6)  (2) hồ sơ xác suất v5 / v6 + cây tầng 2.
# CPU ~10-15 phút, không cần GPU. Chạy từ gốc repo:  bash scripts/ablation_study/exp_tree_explain.sh
source "$(dirname "$0")/../_common.sh"; set -e
step "1/3 t90 flat_allR (HGB như v6) + hoán vị nhóm + lưu OOF"
python -u "$SRC/ablation_study/t90_group_tree.py" --save ms_bgC --oof MS_bg_oofall --base MS_bgC --base_fold "MS_bgC_f{f}" --cfg flat_allR --suffix _an --perm --save_oof 2>&1 | grep --line-buffered -a -v -i warn
step "2/3 hồ sơ xác suất + cây tầng 2"
python -u "$SRC/ablation_study/an_prob_profile.py" 2>&1 | grep --line-buffered -a -v -i warn
step "3/3 t51 (hậu xử lý v6) cho cây tầng 2 -> mAP val (det Co-DETR như nhau -> so tương đối được) + file nộp"
for v in casc cascbal; do
  python -u "$SRC/t51_submit.py" --preds MS_bgC_t90_flat_allR_cw0_$v --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out $v 2>&1 | grep --line-buffered -a "mAP" | sed "s/^/[$v] /"
  cp "$RIVA3_OUT/$v/results_final.csv" "/kaggle/working/submission_$v.csv"
done
step "DONE (mốc v6 val .2606)"
