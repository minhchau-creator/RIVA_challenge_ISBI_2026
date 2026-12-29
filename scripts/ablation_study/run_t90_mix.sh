#!/bin/bash
# v7 #3 chuẩn hoá theo VÙNG (L, bán kính 400 px) + #8 chọn nguồn xác suất theo lớp bằng CV. Chỉ CPU, ~20 phút.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t90_mix.sh > logs/t90mix.log 2>&1 &
S=src
T51="python -u $S/t51_submit.py --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"
CFGS="flat_allR flat_allRC flat_allRI flat_allL flat_allRL"

echo "=== bước 1/3: t90 $CFGS + chọn nguồn theo lớp $(date +%T)"
python -u $S/ablation_study/t90_group_tree.py --cfg $CFGS --mix --mix_base flat_allR --reg_r 400 --suffix _cw0 --write 2>&1 | tr '\r' '\n' | grep -a -v -i -E "warn|pytree|^   flat|CV fold"

echo "=== bước 2/3: t51 τ=1 $(date +%T)"
for c in flat_allR flat_allL flat_allRL mix; do
  r=$($T51 --preds MS_bg_t90_${c}_cw0 --out t51_t90_${c}_cw0_tau1 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "$c tau 1: $r"
done

echo "=== bước 3/3: AP từng lớp $(date +%T)"
python -u $S/ablation_study/t92_class_ap.py t51_v5_tau1 $(for c in flat_allR flat_allL flat_allRL mix; do echo -n "t51_t90_${c}_cw0_tau1 "; done) 2>&1 | grep -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
