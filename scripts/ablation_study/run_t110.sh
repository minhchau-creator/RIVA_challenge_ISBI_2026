#!/bin/bash
# PX-1: cây chuyên gia theo cặp (chọn đặc trưng cho từng cặp bằng CV, dự phòng về v6, giới hạn ±2). CPU, ~30–40 phút.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t110.sh > logs/t110.log 2>&1 &
# Mốc: v6 t51 τ=1 .2203 | cổng .2253
S=src
echo "=== bước 1/3: chuyên gia theo cặp $(date +%T)"
python -u $S/ablation_study/t110_pair_experts.py --c 2 --min_gain 0.02 --write 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a -v -i -E "warn|pytree|it/s\]|s/it\]"
echo "=== bước 2/3: t51 τ=1 $(date +%T)"
r=$(python -u $S/t51_submit.py --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --preds MS_bg_t90_px1 --out t51_t110_px1 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "px1 τ=1: $r   (v6 .2203, cổng .2253)"
echo "=== bước 3/3: AP từng lớp $(date +%T)"
python -u $S/ablation_study/t92_class_ap.py t51_t90_flat_allR_cw0_tau1 t51_t110_px1 2>&1 | grep -v -i -E "warn|pytree"
echo "   file nộp (nếu qua cổng): outputs/pipeline_3/t51_t110_px1/results_final.csv"
echo "=== DONE $(date +%T)"
