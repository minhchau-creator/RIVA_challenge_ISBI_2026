#!/bin/bash
# R1a: giới hạn tanh hậu kỳ cho v6 (kiểu HieraNuc). CPU, ~10 phút.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t106.sh > logs/t106.log 2>&1 &
# Mốc: v5 t51 τ=1 (t51_v5_tau1) | v6 .2203 | cổng .2253
S=src; V6=MS_bg_t90_flat_allR_cw0; C="0.5 1 2 3"
T51="python -u $S/t51_submit.py --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"

echo "=== bước 1/3: tạo bản giới hạn $(date +%T)"
python -u $S/ablation_study/t106_bounded.py --v6 $V6 --c $C 2>&1 | grep -a --line-buffered -E "^\[t106\]|Error|Traceback|assert"
echo "=== bước 2/3: t51 τ=1 $(date +%T)"
for c in $C; do
  r=$($T51 --preds ${V6}_b$c --out t51_t106_b$c 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "c=$c τ=1: $r   (v6 .2203, cổng .2253)"
done
echo "=== bước 3/3: AP từng lớp $(date +%T)"
python -u $S/ablation_study/t92_class_ap.py t51_v5_tau1 t51_t90_flat_allR_cw0_tau1 $(for c in $C; do echo -n "t51_t106_b$c "; done) 2>&1 | grep -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
