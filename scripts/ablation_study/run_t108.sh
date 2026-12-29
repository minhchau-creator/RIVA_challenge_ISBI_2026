#!/bin/bash
# R1d: giới hạn tanh ±2 (như R1b-c2) cho các biến thể TỪNG TỤT trên final -> giới hạn có chặn được tụt không?
#   CONCH  flat_allRKKr : val .2218 -> final 0.16810 (v6 0.17553)
#   F + E  (mix, E cho ENDO): val .2231 -> final 0.17087
# CPU, ~5 phút. Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t108.sh > logs/t108.log 2>&1 &
S=src; ST="$RIVA3_WORK/stage4"
T51="python -u $S/t51_submit.py --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"
echo "=== file pred có sẵn (kiểm tra tên):"; ls $ST | grep -E "RKKr|mix" | grep -v "_b[0-9]"
V="MS_bg_t90_flat_allRKKr_cw0 $(ls $ST | grep -E '^pred_MS_bg_t90_mix_ENDO.*\.csv$' | grep -v '_b[0-9]' | sed 's/^pred_//; s/\.csv$//' | head -1)"
echo "=== sẽ giới hạn: $V $(date +%T)"
for p in $V; do
  python -u $S/ablation_study/t106_bounded.py --v6 $p --c 2 2>&1 | grep -a -E "^\[t106\]|Error|Traceback|assert"
  r=$($T51 --preds ${p}_b2 --out t51_t108_${p}_b2 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "$p + giới hạn ±2 τ=1: $r"
  echo "   file nộp: outputs/pipeline_3/t51_t108_${p}_b2/results_final.csv"
done
echo "=== DONE $(date +%T)"
