#!/bin/bash
# M5–M7: chuyên gia theo lớp đích (ENDO, HSIL, ASCH, LSIL, ASCUS), có / không học rác, chọn bằng mAP CV. CPU, ~40–60 phút. Mốc v6 t51 .2203 (gộp 20: .2215) | cổng .2253
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t119.sh > logs/t119.log 2>&1 &
S=src
echo "=== bước 1/2: chuyên gia theo lớp $(date +%T)"
python -u $S/ablation_study/t119_class_experts.py --tag px2 --write 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a -v -i -E "warn|pytree|it/s\]|s/it\]"
echo "=== bước 2/2: t51 τ=1 (gộp 16 và 20) + AP từng lớp $(date +%T)"
if [ -f "$RIVA3_WORK"/stage4/pred_MS_bg_t90_px2.csv ]; then
  for m in 16 20; do
    r=$(python -u $S/t51_submit.py --preds MS_bg_t90_px2 --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px $m --gamma 1 --la_tau 1 --out t51_t119_px2_m$m 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "px2 gộp $m τ=1: $r   (v6 gộp 16 .2203 / gộp 20 .2215)"
  done
  python -u $S/ablation_study/t92_class_ap.py t51_t90_flat_allR_cw0_tau1 t51_t119_px2_m16 2>&1 | grep -v -i -E "warn|pytree"
else
  echo "không lớp nào qua cổng CV -> không có file pred"
fi
echo "=== DONE $(date +%T)"
